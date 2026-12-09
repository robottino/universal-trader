"""SimulatedBroker for realistic backtesting and walk-forward execution."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime

from universal_trader.core.config import FeeModelConfig
from universal_trader.core.logging import get_logger
from universal_trader.core.models import (
    ApprovedOrder,
    Candle,
    FillResult,
    Instrument,
    OrderSide,
    OrderStatus,
    PortfolioState,
    Position,
    Quote,
    ensure_utc,
)
from universal_trader.core.registry import register_broker

logger = get_logger(__name__)


@register_broker("simulated")
class SimulatedBroker:
    """In-memory execution simulator with spread, slippage, fixed+pct fees, and next_open fills."""

    name = "simulated"

    def __init__(
        self,
        *,
        initial_cash: float = 10000.0,
        quote_currency: str = "USD",
        fee_model: FeeModelConfig | None = None,
        slippage_bps: float = 5.0,
        spread_bps: float = 2.0,
        execution_price: str = "next_open",
        max_drawdown_pct: float = 0.15,
    ) -> None:
        self.initial_cash = float(initial_cash)
        self.quote_currency = quote_currency
        self.fee_model = fee_model or FeeModelConfig()
        self.slippage_bps = float(slippage_bps)
        self.spread_bps = float(spread_bps)
        self.execution_price = execution_price  # "next_open" | "close"
        self.max_drawdown_pct = float(max_drawdown_pct)

        self.cash: float = float(initial_cash)
        self.positions: dict[str, dict[str, float]] = {}
        self.high_water_mark: float = float(initial_cash)
        self.halted: bool = False
        self._current_bar: Candle | None = None
        self._current_bars: dict[str, Candle] = {}
        self._pending_orders: list[tuple[ApprovedOrder, Instrument]] = []
        self.fills: list[FillResult] = []
        self._order_seq: int = 0

    def _compute_fee(self, notional: float) -> float:
        if notional <= 0:
            return 0.0
        return max(notional * self.fee_model.pct, self.fee_model.fixed_min)

    def _quote_from_price(self, instrument: Instrument, price: float, ts: datetime) -> Quote:
        half_spread = price * (self.spread_bps / 20_000.0)
        return Quote(
            instrument_id=instrument.id,
            timestamp=ts,
            bid=max(1e-9, price - half_spread),
            ask=price + half_spread,
            last=price,
        )

    def on_new_bar(self, bar: Candle, instrument: Instrument) -> list[FillResult]:
        """Advance simulation clock to `bar` and execute any queued next_open orders at `bar.open`."""
        self._current_bar = bar
        self._current_bars[instrument.id] = bar
        executed: list[FillResult] = []
        if self._pending_orders:
            queue = list(self._pending_orders)
            self._pending_orders.clear()
            for pending_order, inst in queue:
                fill = self._execute_at_price(
                    order=pending_order,
                    instrument=inst,
                    base_price=bar.open,
                    fill_ts=bar.timestamp,
                )
                executed.append(fill)
        # Update mark-to-market HWM using bar close
        pf = self.get_portfolio(instrument)
        if pf.equity > self.high_water_mark:
            self.high_water_mark = pf.equity
        if pf.drawdown >= self.max_drawdown_pct:
            self.halted = True
        return executed

    def on_new_bars(
        self,
        bars: dict[str, Candle],
        instruments: Sequence[Instrument],
    ) -> list[FillResult]:
        """Advance multi-asset simulation clock and execute queued next_open orders (SELLs before BUYs).

        If an instrument disappears (delisting / prolonged suspension), any open position is
        force-liquidated at its last valid known close and its stale bar is evicted so no
        phantom quotes or zombie positions persist.
        """
        valid_bars = {
            inst_id: bar
            for inst_id, bar in bars.items()
            if math.isfinite(bar.open)
            and bar.open > 0.0
            and math.isfinite(bar.close)
            and bar.close > 0.0
        }
        prev_bars = dict(self._current_bars)
        self._current_bars.update(valid_bars)
        if valid_bars:
            self._current_bar = next(iter(valid_bars.values()))
        executed: list[FillResult] = []
        if self._pending_orders:
            queue = list(self._pending_orders)
            self._pending_orders.clear()
            # Execute SELL orders before BUY orders so freed cash is immediately available for rotation
            sells = [(o, inst) for o, inst in queue if o.side == OrderSide.SELL]
            buys = [(o, inst) for o, inst in queue if o.side != OrderSide.SELL]
            for pending_order, inst in [*sells, *buys]:
                inst_bar = valid_bars.get(inst.id)
                if inst_bar is None:
                    # Asset is unlisted/delisted on this bar: never execute a BUY; any open position is liquidated below
                    continue
                fill = self._execute_at_price(
                    order=pending_order,
                    instrument=inst,
                    base_price=inst_bar.open,
                    fill_ts=inst_bar.timestamp,
                )
                executed.append(fill)

        # Handle delisted / suspended instruments absent from valid_bars:
        # force-liquidate any open holding at last known valid close and evict stale bar.
        step_ts = (
            max(b.timestamp for b in valid_bars.values())
            if valid_bars
            else (self._current_bar.timestamp if self._current_bar is not None else datetime.now(UTC))
        )
        for inst in instruments:
            if inst.id in valid_bars:
                continue
            prev_bar = prev_bars.get(inst.id)
            pdata = self.positions.get(inst.id)
            open_qty = pdata["quantity"] if pdata is not None else 0.0
            if open_qty > 0.0:
                liq_px = (
                    prev_bar.close
                    if (prev_bar is not None and math.isfinite(prev_bar.close) and prev_bar.close > 0.0)
                    else (pdata["avg_entry_price"] if pdata is not None else 0.0)
                )
                if math.isfinite(liq_px) and liq_px > 0.0:
                    logger.warning(
                        "Force-liquidating %.8g %s at last known price %.4f due to delisting/suspension @ %s",
                        open_qty,
                        inst.id,
                        liq_px,
                        step_ts.isoformat(),
                    )
                    liq_order = ApprovedOrder(
                        instrument_id=inst.id,
                        timestamp=step_ts,
                        side=OrderSide.SELL,
                        quantity=open_qty,
                        estimated_price=liq_px,
                        estimated_notional=open_qty * liq_px,
                        estimated_fee=self._compute_fee(open_qty * liq_px),
                        estimated_slippage=open_qty * liq_px * (self.slippage_bps / 10_000.0),
                        reason="DELISTING_LIQUIDATION",
                    )
                    fill = self._execute_at_price(
                        order=liq_order,
                        instrument=inst,
                        base_price=liq_px,
                        fill_ts=step_ts,
                    )
                    fill = fill.model_copy(
                        update={"raw_response": {**fill.raw_response, "delisting_liquidation": True}}
                    )
                    # Replace last appended fill with annotated copy
                    if self.fills and self.fills[-1].order_id == fill.order_id:
                        self.fills[-1] = fill
                    executed.append(fill)
            self._current_bars.pop(inst.id, None)

        pf = self.get_multi_portfolio(instruments)
        if pf.equity > self.high_water_mark:
            self.high_water_mark = pf.equity
        if pf.drawdown >= self.max_drawdown_pct:
            self.halted = True
        return executed

    def set_current_bar(self, bar: Candle, instrument_id: str | None = None) -> None:
        self._current_bar = bar
        if instrument_id is not None:
            self._current_bars[instrument_id] = bar

    def get_quote(self, instrument: Instrument) -> Quote:
        if self._current_bars:
            bar = self._current_bars.get(instrument.id)
        else:
            bar = self._current_bar
        if bar is None or not (math.isfinite(bar.close) and bar.close > 0.0):
            raise RuntimeError(
                f"SimulatedBroker has no active bar for '{instrument.id}'; "
                "instrument may not be listed yet or call on_new_bar/on_new_bars first"
            )
        return self._quote_from_price(instrument, bar.close, bar.timestamp)

    def get_quotes(self, instruments: Sequence[Instrument]) -> dict[str, Quote]:
        """Return quotes only for instruments that currently have a valid active market bar."""
        quotes: dict[str, Quote] = {}
        for inst in instruments:
            bar = self._current_bars.get(inst.id)
            if bar is None and not self._current_bars and len(instruments) == 1:
                bar = self._current_bar
            if bar is not None and math.isfinite(bar.close) and bar.close > 0.0:
                quotes[inst.id] = self._quote_from_price(inst, bar.close, bar.timestamp)
        return quotes

    def get_portfolio(self, instrument: Instrument, quote: Quote | None = None) -> PortfolioState:
        quotes = {instrument.id: quote} if quote is not None else None
        return self.get_multi_portfolio([instrument], quotes=quotes)

    def get_multi_portfolio(
        self,
        instruments: Sequence[Instrument],
        quotes: dict[str, Quote] | None = None,
    ) -> PortfolioState:
        quote_map = quotes or {}
        ts: datetime | None = None
        if quote_map:
            ts = max(ensure_utc(q.timestamp) for q in quote_map.values())
        elif self._current_bars:
            ts = max(b.timestamp for b in self._current_bars.values())
        elif self._current_bar is not None:
            ts = self._current_bar.timestamp
        else:
            ts = datetime.now(UTC)

        pos_models: dict[str, Position] = {}
        pos_value = 0.0
        for inst_id, pdata in self.positions.items():
            qty = pdata["quantity"]
            if qty <= 0:
                continue
            q_inst = quote_map.get(inst_id)
            bar_inst = self._current_bars.get(inst_id)
            if q_inst is not None and q_inst.last > 0:
                mkt_px = q_inst.last
            elif bar_inst is not None and bar_inst.close > 0:
                mkt_px = bar_inst.close
            elif (
                len(instruments) == 1
                and inst_id == instruments[0].id
                and self._current_bar is not None
                and self._current_bar.close > 0
            ):
                mkt_px = self._current_bar.close
            else:
                mkt_px = pdata["avg_entry_price"]
            pos_models[inst_id] = Position(
                instrument_id=inst_id,
                quantity=qty,
                avg_entry_price=pdata["avg_entry_price"],
                market_price=mkt_px,
            )
            pos_value += qty * mkt_px

        equity = max(0.0, self.cash + pos_value)
        hwm = max(self.high_water_mark, equity)
        self.high_water_mark = hwm
        return PortfolioState(
            timestamp=ts,
            quote_currency=self.quote_currency,
            cash=max(0.0, self.cash),
            positions=pos_models,
            equity=equity,
            high_water_mark=hwm,
            halted=self.halted,
        )

    def submit_order(self, order: ApprovedOrder, instrument: Instrument) -> FillResult:
        if self.execution_price == "next_open":
            self._order_seq += 1
            self._pending_orders.append((order, instrument))
            return FillResult(
                order_id=f"sim-pending-{self._order_seq}",
                instrument_id=instrument.id,
                timestamp=order.timestamp,
                side=order.side,
                quantity=order.quantity,
                fill_price=order.estimated_price,
                notional=order.estimated_notional,
                fee=0.0,
                slippage=0.0,
                status=OrderStatus.PENDING,
                raw_response={"execution_price": "next_open", "queued": True},
            )
        bar = self._current_bars.get(instrument.id) or self._current_bar
        base_price = bar.close if bar is not None else order.estimated_price
        fill_ts = bar.timestamp if bar is not None else order.timestamp
        return self._execute_at_price(order, instrument, base_price=base_price, fill_ts=fill_ts)

    def _execute_at_price(
        self,
        order: ApprovedOrder,
        instrument: Instrument,
        base_price: float,
        fill_ts: datetime,
    ) -> FillResult:
        if not (math.isfinite(base_price) and base_price > 0.0):
            raise ValueError(f"SimulatedBroker cannot execute '{instrument.id}' at invalid price {base_price!r}")
        self._order_seq += 1
        order_id = f"sim-{self._order_seq}"
        half_spread = self.spread_bps / 20_000.0
        slip_rate = self.slippage_bps / 10_000.0

        if order.side == OrderSide.BUY:
            fill_price = base_price * (1.0 + half_spread + slip_rate)
            slip_cost_per_unit = max(0.0, fill_price - base_price)
            qty = instrument.round_qty(order.quantity)

            # Re-verify cash affordability at actual next_open price (gap-up protection!)
            notional = qty * fill_price
            fee = self._compute_fee(notional)
            if notional + fee > self.cash:
                max_notional_pct = self.cash / (1.0 + self.fee_model.pct)
                max_notional_fixed = max(0.0, self.cash - self.fee_model.fixed_min)
                affordable = min(max_notional_pct, max_notional_fixed)
                qty = instrument.round_qty(affordable / fill_price)
                notional = qty * fill_price
                fee = self._compute_fee(notional)

            if qty < instrument.min_qty or notional < instrument.min_notional or (notional + fee) > self.cash + 1e-9:
                return FillResult(
                    order_id=order_id,
                    instrument_id=instrument.id,
                    timestamp=fill_ts,
                    side=order.side,
                    quantity=0.0,
                    fill_price=fill_price,
                    notional=0.0,
                    fee=0.0,
                    slippage=0.0,
                    status=OrderStatus.REJECTED,
                    raw_response={"reason": "Insufficient cash or below min constraint at execution price"},
                )

            self.cash -= notional + fee
            prev = self.positions.get(instrument.id, {"quantity": 0.0, "avg_entry_price": 0.0})
            new_qty = prev["quantity"] + qty
            new_avg = (
                (prev["quantity"] * prev["avg_entry_price"] + qty * fill_price) / new_qty
                if new_qty > 0
                else fill_price
            )
            self.positions[instrument.id] = {"quantity": new_qty, "avg_entry_price": new_avg}
            fill = FillResult(
                order_id=order_id,
                instrument_id=instrument.id,
                timestamp=fill_ts,
                side=order.side,
                quantity=qty,
                fill_price=fill_price,
                notional=notional,
                fee=fee,
                slippage=slip_cost_per_unit * qty,
                status=OrderStatus.FILLED,
                raw_response={"base_price": base_price, "execution_mode": self.execution_price},
            )
            self.fills.append(fill)
            return fill

        # SELL
        fill_price = max(1e-9, base_price * (1.0 - half_spread - slip_rate))
        slip_cost_per_unit = max(0.0, base_price - fill_price)
        prev = self.positions.get(instrument.id, {"quantity": 0.0, "avg_entry_price": 0.0})
        avail_qty = prev["quantity"]
        qty = min(avail_qty, order.quantity)
        if not instrument.fractional:
            qty = min(avail_qty, instrument.round_qty(qty))

        if qty < instrument.min_qty or avail_qty <= 0:
            return FillResult(
                order_id=order_id,
                instrument_id=instrument.id,
                timestamp=fill_ts,
                side=order.side,
                quantity=0.0,
                fill_price=fill_price,
                notional=0.0,
                fee=0.0,
                slippage=0.0,
                status=OrderStatus.REJECTED,
                raw_response={"reason": "Insufficient position at execution"},
            )

        notional = qty * fill_price
        fee = self._compute_fee(notional)
        self.cash += max(0.0, notional - fee)
        rem_qty = max(0.0, avail_qty - qty)
        if rem_qty < 1e-12:
            self.positions.pop(instrument.id, None)
        else:
            self.positions[instrument.id] = {
                "quantity": rem_qty,
                "avg_entry_price": prev["avg_entry_price"],
            }

        fill = FillResult(
            order_id=order_id,
            instrument_id=instrument.id,
            timestamp=fill_ts,
            side=order.side,
            quantity=qty,
            fill_price=fill_price,
            notional=notional,
            fee=fee,
            slippage=slip_cost_per_unit * qty,
            status=OrderStatus.FILLED,
            raw_response={"base_price": base_price, "execution_mode": self.execution_price},
        )
        self.fills.append(fill)
        return fill
