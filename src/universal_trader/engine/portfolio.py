"""Multi-asset PortfolioAllocator, PortfolioStepRunner, and PortfolioBacktestRunner.

Shares the exact same causal trend + inverse-volatility allocation and risk-guarded
SELL-first / BUY-second execution pipeline across backtest, dry-run, paper, and live modes.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from universal_trader.brokers.local_paper import LocalPaperBroker
from universal_trader.brokers.simulated import SimulatedBroker
from universal_trader.core.calendar import MarketCalendar, parse_timeframe
from universal_trader.core.config import AppConfig
from universal_trader.core.logging import get_logger
from universal_trader.core.models import (
    AssetClass,
    Candle,
    FillResult,
    ForecastResult,
    Instrument,
    MarketSnapshot,
    OrderIntent,
    OrderSide,
    OrderStatus,
    PortfolioState,
    PortfolioStepOutcome,
    Quote,
    RejectedOrder,
    SignalMetrics,
    StepOutcome,
    ensure_utc,
)
from universal_trader.core.protocols import Broker, Notifier
from universal_trader.data.derivatives import DerivativesSignalProvider
from universal_trader.engine.metrics import compute_performance_metrics
from universal_trader.engine.universe import (
    UniverseScreener,
    UniverseSnapshot,
    period_key_for_timestamp,
)
from universal_trader.risk.manager import RiskManager
from universal_trader.storage.sqlite_store import SQLiteStateStore

logger = get_logger(__name__)

ProgressCallback = Callable[[str, int, int], None]


@dataclass(frozen=True)
class AllocationDecision:
    """Strictly causal multi-asset signals, realized volatilities, and target weights."""

    active_signals: dict[str, bool]
    realized_vols: dict[str, float]
    target_weights: dict[str, float]
    current_weights: dict[str, float]
    rebalance_triggered: bool
    reasons: dict[str, str]


class _AssetSignalTracker:
    """Strictly causal EMA trend + macro regime + Chandelier stop + realized vol & XSMOM tracker.

    Maintains bit-for-bit identical output between cold-start single-step evaluation (live/paper)
    and O(1) incremental sequential stepping (long historical backtests).
    """

    def __init__(
        self,
        *,
        fast_window: int,
        slow_window: int,
        trend_hysteresis_pct: float,
        macro_ema_window: int | None,
        macro_hysteresis_pct: float,
        vol_lookback_bars: int,
        vol_min_bars: int,
        bars_per_year: float,
        warmup_bars: int,
        vol_floor: float = 0.10,
        xsmom_lookback_bars: int | None = None,
        chandelier_atr_mult: float | None = None,
        chandelier_overext_pct: float = 0.25,
        chandelier_window_bars: int = 336,
        chandelier_tr_bars: int = 24,
        overheat_chandelier_mult: float | None = None,
        overheat_chandelier_overext_pct: float = 0.10,
    ) -> None:
        self.fast_window = int(fast_window)
        self.slow_window = max(self.fast_window + 1, int(slow_window))
        self.trend_hysteresis_pct = float(trend_hysteresis_pct)
        self.macro_ema_window = int(macro_ema_window) if macro_ema_window is not None else None
        self.macro_hysteresis_pct = float(macro_hysteresis_pct)
        self.vol_lookback_bars = int(vol_lookback_bars)
        self.vol_min_bars = int(vol_min_bars)
        self.vol_floor = float(vol_floor)
        self.xsmom_lookback_bars = (
            int(xsmom_lookback_bars) if xsmom_lookback_bars is not None else self.vol_lookback_bars
        )
        self.chandelier_atr_mult = (
            float(chandelier_atr_mult) if chandelier_atr_mult is not None else None
        )
        self.chandelier_overext_pct = float(chandelier_overext_pct)
        self.chandelier_window_bars = max(24, int(chandelier_window_bars))
        self.chandelier_tr_bars = max(1, int(chandelier_tr_bars))
        self.overheat_chandelier_mult = (
            float(overheat_chandelier_mult) if overheat_chandelier_mult is not None else None
        )
        self.overheat_chandelier_overext_pct = float(overheat_chandelier_overext_pct)
        self.annualize_sqrt = math.sqrt(max(1.0, float(bars_per_year)))
        self.warmup_bars = max(self.slow_window, int(warmup_bars))

        self._alpha_fast = 2.0 / (self.fast_window + 1.0)
        self._alpha_slow = 2.0 / (self.slow_window + 1.0)
        self._alpha_macro = (
            2.0 / (self.macro_ema_window + 1.0) if self.macro_ema_window is not None else 0.0
        )

        self._reset_state()

    def _reset_state(self) -> None:
        self._initialized: bool = False
        self._raw_len: int = 0
        self._valid_count: int = 0
        self._last_ts: object | None = None
        self._last_price: float = 0.0
        self._ef: float = 0.0
        self._es: float = 0.0
        self._em: float = 0.0
        self._bull: bool = False
        self._macro_bull: bool = True
        self._active: bool = False
        self._latched_stop: bool = False
        self._peak_since_entry: float = 0.0
        self._lr_buf: np.ndarray = np.empty(0, dtype=np.float64)
        self._xsmom_c_buf: deque[float] = deque(maxlen=self.xsmom_lookback_bars + 1)
        self._h_tr_buf: deque[float] = deque(maxlen=self.chandelier_tr_bars)
        self._l_tr_buf: deque[float] = deque(maxlen=self.chandelier_tr_bars)
        self._c_tr_buf: deque[float] = deque(maxlen=self.chandelier_tr_bars + 1)
        self._tr_win_buf: deque[float] = deque(maxlen=self.chandelier_window_bars)
        self._hh_win_buf: deque[float] = deque(maxlen=self.chandelier_window_bars)

    def _compute_vol_from_buf(self) -> float:
        if len(self._lr_buf) < self.vol_min_bars:
            return 0.5
        std_val = float(np.std(self._lr_buf, ddof=0))
        rv = std_val * self.annualize_sqrt
        return rv if math.isfinite(rv) else 0.5

    def _compute_xsmom_score(self, rv: float) -> float:
        if len(self._xsmom_c_buf) == self.xsmom_lookback_bars + 1 and self._xsmom_c_buf[0] > 0.0:
            ret_x = math.log(self._xsmom_c_buf[-1] / self._xsmom_c_buf[0])
        else:
            ret_x = 0.0
        return max(0.05, ret_x / max(rv, self.vol_floor)) if ret_x > 0.0 else 0.05

    def _format_reason(self, active: bool, rv: float) -> str:
        macro_txt = ""
        if self.macro_ema_window is not None:
            macro_txt = f" | macroEMA({self.macro_ema_window})={'BULL' if self._macro_bull else 'BEAR'}"
        stop_txt = " | CHANDELIER_STOP" if self._latched_stop else ""
        state_txt = "ACTIVE" if active else "FLAT"
        return (
            f"{state_txt} | EMA({self.fast_window}/{self.slow_window})="
            f"{self._ef:.2f}/{self._es:.2f}{macro_txt}{stop_txt} | vol={rv:.1%}"
        )

    def _advance_valid_bar(
        self,
        p: float,
        o_v: float,
        h_v: float,
        l_v: float,
        *,
        update_lr_buf: bool,
        overheated: bool = False,
    ) -> None:
        j = self._valid_count
        has_macro = self.macro_ema_window is not None

        if j == 0:
            self._ef = p
            self._es = p
            self._em = p
            new_lr = 0.0
        else:
            self._ef = self._alpha_fast * p + (1.0 - self._alpha_fast) * self._ef
            self._es = self._alpha_slow * p + (1.0 - self._alpha_slow) * self._es
            if has_macro:
                self._em = self._alpha_macro * p + (1.0 - self._alpha_macro) * self._em
            if j >= self.slow_window:
                if has_macro:
                    if not self._macro_bull:
                        if p > self._em * (1.0 + self.macro_hysteresis_pct):
                            self._macro_bull = True
                    elif p < self._em * (1.0 - self.macro_hysteresis_pct):
                        self._macro_bull = False
                if not self._bull:
                    if p0_gt := (p > self._es * (1.0 + self.trend_hysteresis_pct) and self._ef > self._es):
                        self._bull = bool(p0_gt)
                elif p < self._es * (1.0 - self.trend_hysteresis_pct) and self._ef < self._es:
                    self._bull = False
            new_lr = math.log(p / self._last_price) if self._last_price > 0.0 else 0.0

        if update_lr_buf:
            if len(self._lr_buf) < self.vol_lookback_bars:
                self._lr_buf = np.append(self._lr_buf, new_lr)
            else:
                self._lr_buf[:-1] = self._lr_buf[1:]
                self._lr_buf[-1] = new_lr

        self._xsmom_c_buf.append(p)

        base_act = (
            (j >= self.warmup_bars)
            and self._bull
            and (self._macro_bull if has_macro else True)
        )

        if self.chandelier_atr_mult is not None:
            self._h_tr_buf.append(h_v)
            self._l_tr_buf.append(l_v)
            self._c_tr_buf.append(p)
            h24 = max(self._h_tr_buf)
            l24 = min(self._l_tr_buf)
            if j < self.chandelier_tr_bars:
                tr24 = h24 - l24
            else:
                pc24 = self._c_tr_buf[0]
                tr24 = max(h24 - l24, abs(h24 - pc24), abs(l24 - pc24))
            self._tr_win_buf.append(tr24)
            atr_cur = (sum(self._tr_win_buf) / len(self._tr_win_buf)) if len(self._tr_win_buf) >= 24 else 0.0

            hh_prev = max(self._hh_win_buf) if len(self._hh_win_buf) >= 24 else math.nan
            self._hh_win_buf.append(h_v)
            hh_cur = max(self._hh_win_buf) if len(self._hh_win_buf) >= 24 else h_v

            if not base_act:
                self._latched_stop = False
                self._peak_since_entry = 0.0
                self._active = False
            elif self._latched_stop:
                if math.isfinite(hh_prev) and p > hh_prev:
                    self._latched_stop = False
                    self._peak_since_entry = h_v
                    self._active = True
                else:
                    self._active = False
            else:
                self._peak_since_entry = max(self._peak_since_entry, h_v)
                ref_high = max(self._peak_since_entry, hh_cur)
                if overheated and self.overheat_chandelier_mult is not None:
                    k_use = self.overheat_chandelier_mult
                    ov_use = self.overheat_chandelier_overext_pct
                else:
                    k_use = self.chandelier_atr_mult
                    ov_use = self.chandelier_overext_pct
                was_parabolic = (ref_high >= self._es * (1.0 + ov_use)) if ov_use > 0.0 else True
                if atr_cur > 0.0 and was_parabolic and p < (ref_high - k_use * atr_cur):
                    self._latched_stop = True
                    self._active = False
                else:
                    self._active = True
        else:
            self._latched_stop = False
            self._peak_since_entry = 0.0
            self._active = base_act

        self._valid_count = j + 1
        self._last_price = p

    def evaluate(
        self,
        prices: np.ndarray,
        last_ts: object,
        raw_len: int,
        *,
        opens: np.ndarray | None = None,
        highs: np.ndarray | None = None,
        lows: np.ndarray | None = None,
        overheat_flags: np.ndarray | None = None,
        overheat_last: bool = False,
    ) -> tuple[bool, float, float, str]:
        """Return (is_active_bull, annualized_realized_vol, xsmom_score, diagnostic_reason)."""
        if (
            self._initialized
            and raw_len == self._raw_len + 1
            and last_ts != self._last_ts
            and len(prices) > 0
        ):
            p0 = float(prices[-1])
            ov_last = (
                bool(overheat_flags[-1])
                if (overheat_flags is not None and len(overheat_flags) > 0)
                else overheat_last
            )
            if math.isfinite(p0) and p0 > 0.0:
                o0 = float(opens[-1]) if (opens is not None and math.isfinite(opens[-1]) and opens[-1] > 0.0) else p0
                h0 = float(highs[-1]) if (highs is not None and math.isfinite(highs[-1]) and highs[-1] > 0.0) else max(o0, p0)
                l0 = float(lows[-1]) if (lows is not None and math.isfinite(lows[-1]) and lows[-1] > 0.0) else min(o0, p0)
                h0 = max(h0, o0, p0)
                l0 = min(l0, o0, p0)
                return self._step_one(
                    p0, o0, h0, l0, last_ts=last_ts, raw_len=raw_len, overheated=ov_last
                )
            # Asset is currently unlisted, delisted, or suspended past max_inactive_hours:
            # reset signal/EMA/vol state so a future relisting restarts warmup cleanly from scratch.
            self._reset_state()
            self._initialized = True
            self._raw_len = raw_len
            self._last_ts = last_ts
            return False, 0.5, 0.05, "Inactive / delisted"

        # Cold-start full strictly-causal pass over the CURRENT contiguous active episode
        # (any NaN/non-positive bar separates a previous delisted/suspended episode from a relisting).
        self._reset_state()
        if len(prices) == 0 or not (math.isfinite(float(prices[-1])) and float(prices[-1]) > 0.0):
            self._initialized = True
            self._raw_len = raw_len
            self._last_ts = last_ts
            return False, 0.5, 0.05, "No valid price bars"

        finite_mask = np.isfinite(prices) & (prices > 0.0)
        invalid_positions = np.flatnonzero(~finite_mask)
        ep_start = int(invalid_positions[-1]) + 1 if len(invalid_positions) > 0 else 0
        valid_c = prices[ep_start:]
        n = len(valid_c)
        if n == 0:
            self._initialized = True
            self._raw_len = raw_len
            self._last_ts = last_ts
            return False, 0.5, 0.05, "No valid price bars"

        valid_o = opens[ep_start:] if opens is not None and len(opens) == len(prices) else None
        valid_h = highs[ep_start:] if highs is not None and len(highs) == len(prices) else None
        valid_l = lows[ep_start:] if lows is not None and len(lows) == len(prices) else None
        valid_ov = (
            overheat_flags[ep_start:]
            if overheat_flags is not None and len(overheat_flags) == len(prices)
            else None
        )

        for k in range(n):
            p = float(valid_c[k])
            o_v = float(valid_o[k]) if (valid_o is not None and math.isfinite(valid_o[k]) and valid_o[k] > 0.0) else p
            h_v = float(valid_h[k]) if (valid_h is not None and math.isfinite(valid_h[k]) and valid_h[k] > 0.0) else max(o_v, p)
            l_v = float(valid_l[k]) if (valid_l is not None and math.isfinite(valid_l[k]) and valid_l[k] > 0.0) else min(o_v, p)
            h_v = max(h_v, o_v, p)
            l_v = min(l_v, o_v, p)
            ov_k = bool(valid_ov[k]) if valid_ov is not None else False
            self._advance_valid_bar(p, o_v, h_v, l_v, update_lr_buf=False, overheated=ov_k)

        lr = np.zeros(n, dtype=np.float64)
        if n > 1:
            lr[1:] = np.log(valid_c[1:] / valid_c[:-1])
        tail_lr = lr[-self.vol_lookback_bars :] if n > self.vol_lookback_bars else lr
        self._lr_buf = tail_lr.copy()

        self._initialized = True
        self._raw_len = raw_len
        self._last_ts = last_ts

        rv = self._compute_vol_from_buf()
        xs = self._compute_xsmom_score(rv)
        return self._active, rv, xs, self._format_reason(self._active, rv)

    def _step_one(
        self,
        p0: float,
        o0: float,
        h0: float,
        l0: float,
        *,
        last_ts: object,
        raw_len: int,
        overheated: bool = False,
    ) -> tuple[bool, float, float, str]:
        self._advance_valid_bar(p0, o0, h0, l0, update_lr_buf=True, overheated=overheated)
        self._raw_len = raw_len
        self._last_ts = last_ts
        rv = self._compute_vol_from_buf()
        xs = self._compute_xsmom_score(rv)
        return self._active, rv, xs, self._format_reason(self._active, rv)


class PortfolioAllocator:
    """Active multi-asset trend-filtered Inverse-Volatility Risk Parity allocator."""

    def __init__(
        self,
        config: AppConfig,
        calendar: MarketCalendar,
        *,
        deriv_provider: DerivativesSignalProvider | None = None,
    ) -> None:
        self.config = config
        self.calendar = calendar
        bars_per_year = calendar.bars_per_year(config.data.timeframe)
        warmup = (
            config.portfolio.warmup_bars
            if config.portfolio.warmup_bars is not None
            else config.strategy.trend_slow_window
        )
        ov_cfg = config.portfolio.derivatives_overlay
        self._deriv_provider: DerivativesSignalProvider | None = (
            deriv_provider
            if deriv_provider is not None
            else (DerivativesSignalProvider(ov_cfg, config.instruments) if ov_cfg.enabled else None)
        )
        self._trackers: dict[str, _AssetSignalTracker] = {
            inst.id: _AssetSignalTracker(
                fast_window=config.strategy.trend_fast_window,
                slow_window=config.strategy.trend_slow_window,
                trend_hysteresis_pct=config.strategy.trend_hysteresis_pct,
                macro_ema_window=config.strategy.macro_ema_window,
                macro_hysteresis_pct=config.strategy.macro_hysteresis_pct,
                vol_lookback_bars=config.portfolio.vol_lookback_bars,
                vol_min_bars=config.portfolio.vol_min_bars,
                bars_per_year=bars_per_year,
                warmup_bars=warmup,
                vol_floor=config.portfolio.vol_floor,
                xsmom_lookback_bars=config.portfolio.xsmom_lookback_bars,
                chandelier_atr_mult=config.strategy.chandelier_atr_mult,
                chandelier_overext_pct=config.strategy.chandelier_overext_pct,
                chandelier_window_bars=config.strategy.chandelier_window_bars,
                chandelier_tr_bars=config.strategy.chandelier_tr_bars,
                overheat_chandelier_mult=(ov_cfg.overheat_chandelier_mult if ov_cfg.enabled else None),
                overheat_chandelier_overext_pct=ov_cfg.overheat_chandelier_overext_pct,
            )
            for inst in config.instruments
        }

    def _price_series_array(self, inst: Instrument, candles: pd.DataFrame) -> np.ndarray:
        use_adj = (
            inst.asset_class in {AssetClass.EQUITY, AssetClass.ETF}
            and "adj_close" in candles.columns
            and self.config.data.price_column == "adj_close"
        )
        col = "adj_close" if use_adj else (
            self.config.data.price_column if self.config.data.price_column in candles.columns else "close"
        )
        return np.asarray(candles[col].to_numpy(dtype=np.float64), dtype=np.float64)

    @staticmethod
    def _opt_col_array(candles: pd.DataFrame, col: str) -> np.ndarray | None:
        if col not in candles.columns:
            return None
        return np.asarray(candles[col].to_numpy(dtype=np.float64), dtype=np.float64)

    def evaluate(
        self,
        candles_by_id: dict[str, pd.DataFrame],
        portfolio: PortfolioState,
        quotes: dict[str, Quote],
        *,
        eligible_ids: set[str] | None = None,
        exit_policy: str = "close_only",
    ) -> AllocationDecision:
        """Compute active signals, realized volatilities, target weights, and rebalance flag."""
        pf_cfg = self.config.portfolio
        max_cap = min(pf_cfg.max_weight_per_asset, self.config.risk.max_exposure_pct)
        max_total = min(pf_cfg.max_total_exposure, self.config.risk.max_exposure_pct)
        use_ohl = self.config.strategy.chandelier_atr_mult is not None

        active_signals: dict[str, bool] = {}
        realized_vols: dict[str, float] = {}
        xsmom_scores: dict[str, float] = {}
        lev_mults: dict[str, float] = {}
        reasons: dict[str, str] = {}
        current_weights: dict[str, float] = {}
        close_only_held: set[str] = set()

        equity = portfolio.equity
        for inst in self.config.instruments:
            df = candles_by_id.get(inst.id)
            if df is None or df.empty:
                self._trackers[inst.id]._reset_state()
                active_signals[inst.id] = False
                realized_vols[inst.id] = 0.5
                xsmom_scores[inst.id] = 0.05
                lev_mults[inst.id] = 1.0
                reasons[inst.id] = "UNLISTED / DELISTED"
                qty = portfolio.position_qty(inst.id)
                q_inst = quotes.get(inst.id)
                px = q_inst.last if (q_inst is not None and math.isfinite(q_inst.last) and q_inst.last > 0.0) else 0.0
                current_weights[inst.id] = (qty * px / equity) if equity > 0 else 0.0
                continue
            prices = self._price_series_array(inst, df)
            opens = self._opt_col_array(df, "open") if use_ohl else None
            highs = self._opt_col_array(df, "high") if use_ohl else None
            lows = self._opt_col_array(df, "low") if use_ohl else None
            last_ts = df.index[-1] if len(df) > 0 else None
            tracker = self._trackers[inst.id]

            ov_flags: np.ndarray | None = None
            ov_last = False
            w_mult = 1.0
            lev_tag = ""
            if self._deriv_provider is not None and len(df) > 0:
                is_fast_inc = (
                    tracker._initialized
                    and len(df) == tracker._raw_len + 1
                    and last_ts != tracker._last_ts
                )
                if is_fast_inc:
                    sig = self._deriv_provider.evaluate_bar(inst, last_ts)
                    ov_last = sig.overheat
                    w_mult = sig.weight_mult
                    fb = sig.fallback_neutral
                else:
                    ov_flags, wm_arr, fb = self._deriv_provider.evaluate_index(
                        inst, pd.DatetimeIndex(df.index)
                    )
                    ov_last = bool(ov_flags[-1]) if len(ov_flags) > 0 else False
                    w_mult = float(wm_arr[-1]) if len(wm_arr) > 0 else 1.0
                if fb and not self._deriv_provider.is_excluded(inst):
                    lev_tag = " | LEV_FALLBACK"
                elif ov_last:
                    lev_tag = f" | LEV_OVERHEAT({w_mult:.2f}x)"
                elif w_mult > 1.0:
                    lev_tag = f" | NEG_FUND_BOOST({w_mult:.2f}x)"

            is_active, rv, xs, reason = tracker.evaluate(
                prices=prices,
                last_ts=last_ts,
                raw_len=len(df),
                opens=opens,
                highs=highs,
                lows=lows,
                overheat_flags=ov_flags,
                overheat_last=ov_last,
            )
            q_inst = quotes.get(inst.id)
            has_valid_quote = q_inst is not None and math.isfinite(q_inst.last) and q_inst.last > 0.0
            if not has_valid_quote:
                is_active = False
                reason = "UNLISTED / NO_QUOTE"
            active_signals[inst.id] = is_active
            realized_vols[inst.id] = rv
            xsmom_scores[inst.id] = xs
            lev_mults[inst.id] = w_mult
            base_reason = (
                f"{reason} | xsmom={xs:.2f}"
                if (has_valid_quote and pf_cfg.xsmom_power > 0.0)
                else reason
            )
            reasons[inst.id] = f"{base_reason}{lev_tag}" if has_valid_quote else base_reason

            qty = portfolio.position_qty(inst.id)
            px = q_inst.last if has_valid_quote and q_inst is not None else 0.0
            current_weights[inst.id] = (qty * px / equity) if equity > 0 else 0.0

            if eligible_ids is not None and inst.id not in eligible_ids:
                if exit_policy == "liquidate":
                    active_signals[inst.id] = False
                    reasons[inst.id] = f"{reasons[inst.id]} | UNIVERSE_EXIT(LIQUIDATE)"
                elif current_weights[inst.id] <= pf_cfg.exit_weight_threshold:
                    active_signals[inst.id] = False
                    reasons[inst.id] = f"{reasons[inst.id]} | OUT_OF_UNIVERSE"
                else:
                    close_only_held.add(inst.id)
                    reasons[inst.id] = f"{reasons[inst.id]} | UNIVERSE_EXIT(CLOSE_ONLY)"

        active_ids = [inst.id for inst in self.config.instruments if active_signals[inst.id]]
        if pf_cfg.top_k_active is not None and len(active_ids) > pf_cfg.top_k_active:
            held_ids = {
                iid for iid in active_ids if current_weights[iid] > pf_cfg.exit_weight_threshold
            }
            active_ids = sorted(
                active_ids,
                key=lambda iid: xsmom_scores[iid]
                * (pf_cfg.top_k_rank_hysteresis if iid in held_ids else 1.0),
                reverse=True,
            )[: pf_cfg.top_k_active]
            selected_set = set(active_ids)
            for inst in self.config.instruments:
                if active_signals[inst.id] and inst.id not in selected_set:
                    active_signals[inst.id] = False
                    reasons[inst.id] = f"{reasons[inst.id]} | OUT_OF_TOP_{pf_cfg.top_k_active}"
        target_weights: dict[str, float] = {inst.id: 0.0 for inst in self.config.instruments}

        if active_ids:
            # Freeze close-only held positions at their current weight (never buy more) and allocate
            # the remaining exposure budget cleanly across in-universe active instruments.
            in_univ_active = [iid for iid in active_ids if iid not in close_only_held]
            held_close_only_active = [iid for iid in active_ids if iid in close_only_held]
            close_only_total = 0.0
            for iid in held_close_only_active:
                w_co = min(max_cap, max(0.0, current_weights[iid]))
                target_weights[iid] = w_co
                close_only_total += w_co
            rem_total = max(0.0, max_total - close_only_total)

            if in_univ_active and rem_total > 0.0:
                if len(self.config.instruments) == 1:
                    target_weights[in_univ_active[0]] = min(max_cap, rem_total)
                elif pf_cfg.allocation_method == "equal_weight":
                    w_eq = min(max_cap, rem_total / len(in_univ_active))
                    for inst_id in in_univ_active:
                        target_weights[inst_id] = w_eq
                else:
                    inv: dict[str, float] = {}
                    for inst_id in in_univ_active:
                        rv = realized_vols[inst_id]
                        if math.isfinite(rv):
                            w_raw = 1.0 / max(rv, pf_cfg.vol_floor)
                            if pf_cfg.xsmom_power > 0.0:
                                w_raw *= xsmom_scores[inst_id] ** pf_cfg.xsmom_power
                            w_raw *= lev_mults[inst_id]
                            inv[inst_id] = w_raw
                    inv_sum = sum(inv.values())
                    if inv_sum > 0:
                        for inst_id, inv_v in inv.items():
                            target_weights[inst_id] = min(max_cap, rem_total * inv_v / inv_sum)

            # Enforce total portfolio exposure ceiling defensively
            tot_w = sum(target_weights.values())
            if tot_w > max_total and tot_w > 0:
                scale = max_total / tot_w
                target_weights = {k: v * scale for k, v in target_weights.items()}

        rebalance_triggered = any(
            (target_weights[inst.id] <= 1e-6 and current_weights[inst.id] > pf_cfg.exit_weight_threshold)
            or (
                current_weights[inst.id] <= pf_cfg.exit_weight_threshold
                and target_weights[inst.id] > pf_cfg.entry_min_weight
            )
            or abs(target_weights[inst.id] - current_weights[inst.id]) >= pf_cfg.rebalance_band
            for inst in self.config.instruments
        )

        return AllocationDecision(
            active_signals=active_signals,
            realized_vols=realized_vols,
            target_weights=target_weights,
            current_weights=current_weights,
            rebalance_triggered=rebalance_triggered,
            reasons=reasons,
        )


def _dummy_forecast(inst: Instrument, ts: datetime, spot: float) -> ForecastResult:
    flat = np.array([spot], dtype=np.float64)
    return ForecastResult(
        instrument_id=inst.id,
        model_id="portfolio/ema_inv_vol",
        timestamp=ts,
        horizon=1,
        quantiles={0.05: flat, 0.10: flat, 0.50: flat, 0.90: flat, 0.95: flat},
        metadata={"portfolio_rule": True},
    )


def _dummy_signal(spot: float) -> SignalMetrics:
    return SignalMetrics(
        signal_mode="portfolio_ema_inv_vol",
        signal_value=0.0,
        expected_return=0.0,
        prob_positive=0.5,
        quantile_asymmetry=1.0,
        uncertainty_spread=0.0,
        downside_tail_return=0.0,
        current_price=spot,
        target_price_median=spot,
    )


class PortfolioStepRunner:
    """Executes one atomic multi-asset rebalance cycle identically in backtest, paper, dry-run, and live."""

    def __init__(
        self,
        *,
        config: AppConfig,
        allocator: PortfolioAllocator,
        risk_manager: RiskManager,
        broker: Broker,
        store: SQLiteStateStore | None = None,
        notifier: Notifier | None = None,
    ) -> None:
        self.config = config
        self.allocator = allocator
        self.risk_manager = risk_manager
        self.broker = broker
        self.store = store
        self.notifier = notifier

    def _latest_valid_price(self, candles: pd.DataFrame) -> float | None:
        if candles.empty:
            return None
        col = self.config.data.price_column if self.config.data.price_column in candles.columns else "close"
        px = float(candles[col].iloc[-1])
        return px if (math.isfinite(px) and px > 0.0) else None

    def _quote_from_candles(self, inst: Instrument, candles: pd.DataFrame) -> Quote | None:
        px = self._latest_valid_price(candles)
        if px is None:
            return None
        ts = ensure_utc(candles.index[-1])
        half_spread = px * (self.config.risk.spread_bps / 20_000.0)
        return Quote(
            instrument_id=inst.id,
            timestamp=ts,
            bid=max(1e-9, px - half_spread),
            ask=px + half_spread,
            last=px,
        )

    def _get_quotes(self, candles_by_id: dict[str, pd.DataFrame]) -> dict[str, Quote]:
        inner_broker = getattr(self.broker, "_inner", self.broker)
        if isinstance(inner_broker, LocalPaperBroker):
            seeded: dict[str, Quote] = {}
            for inst in self.config.instruments:
                df_i = candles_by_id.get(inst.id)
                if df_i is None or df_i.empty:
                    continue
                q_seed = self._quote_from_candles(inst, df_i)
                if q_seed is not None:
                    seeded[inst.id] = q_seed
            if seeded:
                inner_broker.set_quotes(seeded)

        # Use batch ticker query if broker exposes get_quotes (e.g., BitfinexBroker, SimulatedBroker)
        batch_fn = getattr(inner_broker, "get_quotes", None)
        if callable(batch_fn):
            quotes_map: dict[str, Quote] = batch_fn(self.config.instruments)
            return {
                inst_id: q
                for inst_id, q in quotes_map.items()
                if math.isfinite(q.last) and q.last > 0.0
            }

        quotes: dict[str, Quote] = {}
        for inst in self.config.instruments:
            df_i = candles_by_id.get(inst.id)
            if df_i is None or self._latest_valid_price(df_i) is None:
                continue
            q = self.broker.get_quote(inst)
            if math.isfinite(q.last) and q.last > 0.0:
                quotes[inst.id] = q
        return quotes

    def _get_multi_portfolio(self, quotes: dict[str, Quote]) -> PortfolioState:
        fn = getattr(self.broker, "get_multi_portfolio", None)
        if callable(fn):
            pf: PortfolioState = fn(self.config.instruments, quotes=quotes)
            return pf
        first = self.config.instruments[0]
        return self.broker.get_portfolio(first, quote=quotes.get(first.id))

    def _merge_persisted_risk_state(self, portfolio: PortfolioState) -> PortfolioState:
        if self.store is None:
            return portfolio
        persisted_hwm = self.store.get_high_water_mark(
            self.config.name,
            default=portfolio.high_water_mark,
        )
        persisted_halted = self.store.is_halted(self.config.name)
        hwm = max(portfolio.high_water_mark, persisted_hwm, portfolio.equity)
        halted = portfolio.halted or persisted_halted
        if hwm == portfolio.high_water_mark and halted == portfolio.halted:
            return portfolio
        return portfolio.model_copy(update={"high_water_mark": hwm, "halted": halted})

    def _weights_from_portfolio(self, pf: PortfolioState, quotes: dict[str, Quote]) -> dict[str, float]:
        if pf.equity <= 0:
            return {inst.id: 0.0 for inst in self.config.instruments}
        out: dict[str, float] = {}
        for inst in self.config.instruments:
            pos = pf.positions.get(inst.id)
            val = (
                pos.quantity * quotes[inst.id].last
                if (pos is not None and inst.id in quotes)
                else (pos.market_value if pos is not None else 0.0)
            )
            out[inst.id] = val / pf.equity
        return out

    def run_step(
        self,
        candles_by_id: dict[str, pd.DataFrame],
        *,
        now: datetime | None = None,
        check_staleness: bool = True,
        enforce_idempotency: bool = True,
        force: bool = False,
        persist: bool = True,
        notify: bool = True,
        eligible_ids: set[str] | None = None,
        exit_policy: str = "close_only",
    ) -> PortfolioStepOutcome:
        """Run one atomic multi-asset cycle: signals -> Inv-Vol weights -> risk -> SELLs -> BUYs -> audit."""
        # Collect latest valid bar timestamp per active instrument (unlisted/delisted assets never freeze candle_ts)
        price_col = self.config.data.price_column
        valid_latest_ts: dict[str, datetime] = {}
        for inst in self.config.instruments:
            df = candles_by_id.get(inst.id)
            if df is None or df.empty:
                continue
            col = price_col if price_col in df.columns else "close"
            s = pd.to_numeric(df[col], errors="coerce")
            valid_mask = np.isfinite(s.to_numpy(dtype=np.float64)) & (s.to_numpy(dtype=np.float64) > 0.0)
            if np.any(valid_mask):
                last_valid_pos = int(np.flatnonzero(valid_mask)[-1])
                valid_latest_ts[inst.id] = ensure_utc(df.index[last_valid_pos])

        if not valid_latest_ts:
            raise ValueError("PortfolioStepRunner received no valid candles for any instrument in the basket")

        freshest_ts = max(valid_latest_ts.values())
        inactive_cutoff = freshest_ts - timedelta(hours=self.config.portfolio.max_inactive_hours)
        active_ts_list = [ts for ts in valid_latest_ts.values() if ts >= inactive_cutoff]
        # Canonical step timestamp is the oldest latest-bar timestamp among active/non-delisted assets (no lookahead)
        candle_ts = min(active_ts_list) if active_ts_list else freshest_ts
        eval_now = ensure_utc(now) if now is not None else datetime.now(UTC)

        # 1. Atomic portfolio idempotency guard
        if (
            enforce_idempotency
            and not force
            and self.store is not None
            and self.store.has_processed_portfolio(
                self.config.name,
                self.config.data.timeframe,
                candle_ts,
            )
        ):
            logger.info(
                "Idempotent portfolio skip: %s (%s @ %s) already processed.",
                self.config.name,
                self.config.data.timeframe,
                candle_ts.isoformat(),
            )
            return PortfolioStepOutcome(
                config_name=self.config.name,
                timeframe=self.config.data.timeframe,
                candle_timestamp=candle_ts,
                skipped_idempotent=True,
            )

        # 2. Fetch live/simulated quotes and full multi-asset portfolio valuation
        quotes = self._get_quotes(candles_by_id)
        portfolio_before = self._merge_persisted_risk_state(self._get_multi_portfolio(quotes))

        # 3. Evaluate causal trend signals + Inverse-Volatility Risk Parity target weights
        decision = self.allocator.evaluate(
            candles_by_id=candles_by_id,
            portfolio=portfolio_before,
            quotes=quotes,
            eligible_ids=eligible_ids,
            exit_policy=exit_policy,
        )

        # Evaluate drawdown circuit breaker early
        hwm_now = max(portfolio_before.high_water_mark, portfolio_before.equity)
        dd_now = max(0.0, 1.0 - (portfolio_before.equity / hwm_now)) if hwm_now > 0 else 0.0
        is_halted = portfolio_before.halted or (dd_now >= self.config.risk.max_drawdown_pct)

        per_asset_outcomes: dict[str, StepOutcome] = {}
        executed_fills: list[FillResult] = []
        rejected_orders: list[RejectedOrder] = []
        min_notional_rebal = self.config.portfolio.min_trade_notional

        if decision.rebalance_triggered:
            working_pf = portfolio_before.model_copy(update={"high_water_mark": hwm_now, "halted": is_halted})
            projected_cash = working_pf.cash

            # Phase 1: Execute all SELL / reduction legs FIRST to free quote cash cleanly
            for inst in self.config.instruments:
                df = candles_by_id.get(inst.id)
                q = quotes.get(inst.id)
                if q is None:
                    continue
                if df is None or df.empty:
                    df = pd.DataFrame(
                        {"open": [q.last], "high": [q.last], "low": [q.last], "close": [q.last], "volume": [0.0]},
                        index=pd.DatetimeIndex([candle_ts]),
                    )
                cur_qty = working_pf.position_qty(inst.id)
                cur_val = cur_qty * q.last
                tgt_w = decision.target_weights[inst.id]
                tgt_val = tgt_w * working_pf.equity

                if cur_qty <= 0 or not (tgt_w <= 1e-6 or tgt_val < cur_val - min_notional_rebal):
                    continue

                sig = _dummy_signal(q.last)
                fc = _dummy_forecast(inst, candle_ts, q.last)
                snap = MarketSnapshot(instrument=inst, timestamp=candle_ts, candles=df, quote=q)
                intent = OrderIntent(
                    instrument_id=inst.id,
                    timestamp=candle_ts,
                    side=OrderSide.SELL,
                    target_weight=tgt_w,
                    target_fraction=1.0 if tgt_w <= 1e-6 else max(0.0, min(1.0, (cur_val - tgt_val) / max(cur_val, 1e-9))),
                    signal=sig,
                    reason=f"Portfolio SELL -> {tgt_w:.1%} ({decision.reasons[inst.id]})",
                )
                approved, rejected, leg_halted = self.risk_manager.evaluate(
                    instrument=inst,
                    snapshot=snap,
                    portfolio=working_pf,
                    forecast=fc,
                    intent=intent,
                    now=eval_now,
                    check_staleness=check_staleness,
                )
                is_halted = is_halted or leg_halted
                fill: FillResult | None = None
                if approved is not None:
                    fill = self.broker.submit_order(approved, inst)
                    executed_fills.append(fill)
                    if fill.status == OrderStatus.FILLED:
                        working_pf = self._merge_persisted_risk_state(self._get_multi_portfolio(quotes))
                        working_pf = working_pf.model_copy(update={"halted": working_pf.halted or is_halted})
                        projected_cash = working_pf.cash
                    elif fill.status in {OrderStatus.PENDING, OrderStatus.DRY_RUN}:
                        projected_cash += max(0.0, approved.estimated_notional - approved.estimated_fee)
                elif rejected is not None:
                    rejected_orders.append(rejected)

                per_asset_outcomes[inst.id] = StepOutcome(
                    config_name=self.config.name,
                    instrument_id=inst.id,
                    timeframe=self.config.data.timeframe,
                    candle_timestamp=candle_ts,
                    intent=intent,
                    approved_order=approved,
                    rejected_order=rejected,
                    fill=fill,
                )

            # Phase 2: Execute all BUY / increase legs using available/projected cash
            remaining_cash = projected_cash
            for inst in self.config.instruments:
                if inst.id in per_asset_outcomes:
                    continue
                df = candles_by_id[inst.id]
                q = quotes.get(inst.id)
                if q is None:
                    continue
                cur_qty = working_pf.position_qty(inst.id)
                cur_val = cur_qty * q.last
                tgt_w = decision.target_weights[inst.id]
                tgt_val = tgt_w * working_pf.equity

                if tgt_val <= cur_val + min_notional_rebal:
                    continue

                sig = _dummy_signal(q.last)
                fc = _dummy_forecast(inst, candle_ts, q.last)
                snap = MarketSnapshot(instrument=inst, timestamp=candle_ts, candles=df, quote=q)
                intent = OrderIntent(
                    instrument_id=inst.id,
                    timestamp=candle_ts,
                    side=OrderSide.BUY,
                    target_weight=tgt_w,
                    target_fraction=tgt_w,
                    signal=sig,
                    reason=f"Portfolio BUY -> {tgt_w:.1%} ({decision.reasons[inst.id]})",
                )
                buy_pf = working_pf.model_copy(
                    update={"cash": max(0.0, remaining_cash), "halted": is_halted}
                )
                approved, rejected, leg_halted = self.risk_manager.evaluate(
                    instrument=inst,
                    snapshot=snap,
                    portfolio=buy_pf,
                    forecast=fc,
                    intent=intent,
                    now=eval_now,
                    check_staleness=check_staleness,
                )
                is_halted = is_halted or leg_halted
                fill = None
                if approved is not None:
                    fill = self.broker.submit_order(approved, inst)
                    executed_fills.append(fill)
                    if fill.status == OrderStatus.FILLED:
                        working_pf = self._merge_persisted_risk_state(self._get_multi_portfolio(quotes))
                        working_pf = working_pf.model_copy(update={"halted": working_pf.halted or is_halted})
                        remaining_cash = working_pf.cash
                    elif fill.status in {OrderStatus.PENDING, OrderStatus.DRY_RUN}:
                        remaining_cash = max(
                            0.0,
                            remaining_cash - (approved.estimated_notional + approved.estimated_fee),
                        )
                elif rejected is not None:
                    rejected_orders.append(rejected)

                per_asset_outcomes[inst.id] = StepOutcome(
                    config_name=self.config.name,
                    instrument_id=inst.id,
                    timeframe=self.config.data.timeframe,
                    candle_timestamp=candle_ts,
                    intent=intent,
                    approved_order=approved,
                    rejected_order=rejected,
                    fill=fill,
                )

        # Record HOLD intents for assets without orders so audit trail is complete
        for inst in self.config.instruments:
            if inst.id not in per_asset_outcomes:
                q = quotes.get(inst.id)
                spot_px = q.last if q is not None else 0.0
                hold_prefix = (
                    f"HOLD @ {decision.current_weights[inst.id]:.1%}"
                    if q is not None
                    else "HOLD / UNLISTED"
                )
                hold_intent = OrderIntent(
                    instrument_id=inst.id,
                    timestamp=candle_ts,
                    side=OrderSide.HOLD,
                    target_weight=decision.target_weights[inst.id],
                    target_fraction=0.0,
                    signal=_dummy_signal(spot_px),
                    reason=f"{hold_prefix} ({decision.reasons[inst.id]})",
                )
                per_asset_outcomes[inst.id] = StepOutcome(
                    config_name=self.config.name,
                    instrument_id=inst.id,
                    timeframe=self.config.data.timeframe,
                    candle_timestamp=candle_ts,
                    intent=hold_intent,
                )

        # 4. Refresh post-step portfolio snapshot and update HWM / halted state
        portfolio_after = self._get_multi_portfolio(quotes)
        new_hwm = max(portfolio_before.high_water_mark, portfolio_after.high_water_mark, portfolio_after.equity)
        portfolio_after = portfolio_after.model_copy(
            update={
                "high_water_mark": new_hwm,
                "halted": portfolio_after.halted or is_halted,
            }
        )
        weights_after = self._weights_from_portfolio(portfolio_after, quotes)

        outcome = PortfolioStepOutcome(
            config_name=self.config.name,
            timeframe=self.config.data.timeframe,
            candle_timestamp=candle_ts,
            skipped_idempotent=False,
            active_signals=decision.active_signals,
            realized_vols=decision.realized_vols,
            target_weights=decision.target_weights,
            current_weights_before=decision.current_weights,
            current_weights_after=weights_after,
            rebalance_triggered=decision.rebalance_triggered,
            outcomes=per_asset_outcomes,
            fills=executed_fills,
            rejected_orders=rejected_orders,
            portfolio_before=portfolio_before,
            portfolio_after=portfolio_after,
        )

        # 5. SQLite persistence
        if persist and self.store is not None:
            self.store.record_portfolio_step(outcome)

        # 6. Operational notifications
        if notify and self.notifier is not None:
            notify_pf_fn = getattr(self.notifier, "notify_portfolio_step", None)
            if callable(notify_pf_fn):
                daily_stats = (
                    self.store.get_daily_summary_stats(self.config.name, as_of=candle_ts)
                    if self.store is not None
                    else None
                )
                notify_pf_fn(outcome, self.config.instruments, daily_stats=daily_stats)
            if is_halted and not portfolio_before.halted:
                self.notifier.notify_alert(
                    title="PORTFOLIO DRAWDOWN CIRCUIT BREAKER HALTED",
                    message=(
                        f"Portfolio drawdown reached {portfolio_after.drawdown:.2%} "
                        f"(limit {self.config.risk.max_drawdown_pct:.2%}). "
                        f"Equity: {portfolio_after.equity:,.2f} {portfolio_after.quote_currency}."
                    ),
                    instrument=None,
                )
            for inst in self.config.instruments:
                if inst.id not in quotes and portfolio_after.position_qty(inst.id) > 0:
                    self.notifier.notify_alert(
                        title=f"DELISTED / UNQUOTED ASSET HELD: {inst.id}",
                        message=(
                            f"Open balance {portfolio_after.position_qty(inst.id):.8g} {inst.base} "
                            f"has no active quote on broker (possible delisting or suspension)."
                        ),
                        instrument=inst,
                    )

        return outcome


@dataclass
class PortfolioBacktestResult:
    """Complete multi-asset backtest outputs: equity, per-asset B&H, weights, fills, and metrics."""

    config_name: str
    instruments: list[Instrument]
    benchmark_id: str
    timeframe: str
    equity_df: pd.DataFrame
    fills: list[FillResult]
    metrics: dict[str, Any]
    asset_bh_rois: dict[str, float]
    yearly_returns: dict[int, float]
    universe_history: list[UniverseSnapshot] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.universe_history is None:
            self.universe_history = []


def compute_max_ffill_bars(max_inactive_hours: float, timeframe: str) -> int:
    """Convert max_inactive_hours into a strictly positive bar count for causal forward-fill."""
    bar_seconds = max(1.0, parse_timeframe(timeframe).total_seconds())
    return max(1, int(round((max_inactive_hours * 3600.0) / bar_seconds)))


def align_multi_asset_candles(
    candles_by_id: dict[str, pd.DataFrame],
    instruments: list[Instrument],
    benchmark_id: str,
    *,
    max_ffill_bars: int | None = 96,
) -> dict[str, pd.DataFrame]:
    """Align multi-asset OHLCV DataFrames onto a unified UTC timeline strictly causally.

    - Leading bars before an asset's listing stay NaN (never backfilled).
    - Short gaps (<= max_ffill_bars, e.g. weekend zero-volume hours) are forward-filled.
    - Trailing/interior gaps > max_ffill_bars (delisting or prolonged suspension) remain NaN
      so delisted assets cleanly leave the basket and relisted assets restart warmup fresh.
    - If the benchmark itself is empty or delisted early, falls back to the sorted union index
      of all non-empty instruments.
    """
    non_empty_indices: list[pd.DatetimeIndex] = []
    for inst in instruments:
        df_i = candles_by_id.get(inst.id)
        if df_i is not None and not df_i.empty:
            non_empty_indices.append(pd.DatetimeIndex(df_i.index))
    if not non_empty_indices:
        raise ValueError("Cannot align multi-asset candles: all instrument DataFrames are empty")

    bench_df = candles_by_id.get(benchmark_id)
    base_idx: pd.DatetimeIndex
    if bench_df is not None and not bench_df.empty:
        base_idx = pd.DatetimeIndex(bench_df.index)
        global_min = min(idx.min() for idx in non_empty_indices)
        global_max = max(idx.max() for idx in non_empty_indices)
        # If benchmark starts much later or ends earlier than other active assets (e.g. benchmark delisted),
        # expand to the sorted union of all available timestamps.
        if base_idx.max() < global_max or base_idx.min() > global_min:
            union_idx = base_idx
            for idx in non_empty_indices:
                union_idx = union_idx.union(idx)
            base_idx = union_idx.sort_values()
    else:
        union_idx = non_empty_indices[0]
        for idx in non_empty_indices[1:]:
            union_idx = union_idx.union(idx)
        base_idx = union_idx.sort_values()

    empty_cols = ["open", "high", "low", "close", "volume", "adj_close"]
    aligned: dict[str, pd.DataFrame] = {}
    for inst in instruments:
        raw_df = candles_by_id.get(inst.id)
        if raw_df is None or raw_df.empty:
            aligned[inst.id] = pd.DataFrame(np.nan, index=base_idx, columns=empty_cols)
            continue
        reindexed = raw_df.reindex(base_idx)
        aligned[inst.id] = (
            reindexed.ffill(limit=max_ffill_bars)
            if (max_ffill_bars is not None and max_ffill_bars > 0)
            else reindexed
        )
    return aligned


class PortfolioBacktestRunner:
    """Historical multi-asset backtest harness using the EXACT shared PortfolioStepRunner."""

    def __init__(
        self,
        *,
        config: AppConfig,
        calendar: MarketCalendar,
    ) -> None:
        self.config = config
        self.calendar = calendar

    def run(
        self,
        candles_by_id: dict[str, pd.DataFrame],
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        initial_cash: float | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> PortfolioBacktestResult:
        """Simulate bar-by-bar over [start, end] using SimulatedBroker + PortfolioStepRunner."""
        instruments = self.config.instruments
        benchmark = self.config.benchmark_instrument
        max_ffill_bars = compute_max_ffill_bars(
            self.config.portfolio.max_inactive_hours,
            self.config.data.timeframe,
        )
        aligned = align_multi_asset_candles(
            candles_by_id,
            instruments,
            benchmark.id,
            max_ffill_bars=max_ffill_bars,
        )
        common_idx = aligned[benchmark.id].index

        if len(common_idx) == 0:
            raise ValueError("Cannot run portfolio backtest on empty candles")

        start_ts = pd.Timestamp(ensure_utc(start)) if start is not None else common_idx[0]
        end_ts = pd.Timestamp(ensure_utc(end)) if end is not None else common_idx[-1]
        eval_indices = [i for i, ts in enumerate(common_idx) if start_ts <= ts <= end_ts]
        if not eval_indices:
            raise ValueError(
                f"No evaluable bars in [{start_ts}, {end_ts}] "
                f"(available: {common_idx.min()} .. {common_idx.max()}, rows={len(common_idx)})"
            )

        cash0 = float(initial_cash if initial_cash is not None else self.config.broker.initial_cash)
        broker = SimulatedBroker(
            initial_cash=cash0,
            quote_currency=benchmark.quote_currency,
            fee_model=self.config.risk.fee_model,
            slippage_bps=self.config.risk.slippage_bps,
            spread_bps=self.config.risk.spread_bps,
            execution_price=self.config.broker.execution_price,
            max_drawdown_pct=self.config.risk.max_drawdown_pct,
        )
        allocator = PortfolioAllocator(self.config, self.calendar)
        risk_manager = RiskManager(config=self.config.risk, calendar=self.calendar)
        step_runner = PortfolioStepRunner(
            config=self.config,
            allocator=allocator,
            risk_manager=risk_manager,
            broker=broker,
            store=None,
            notifier=None,
        )

        # Pre-extract numpy arrays for fast bar construction (still slicing causal DataFrames for step_runner)
        price_col = self.config.data.price_column
        col_map: dict[str, dict[str, np.ndarray]] = {}
        bh_start: dict[str, float] = {}
        eval_idx_arr = np.asarray(eval_indices, dtype=np.int64)
        for inst in instruments:
            df = aligned[inst.id]
            pcol = price_col if price_col in df.columns else "close"
            c_arr = df[pcol].to_numpy(dtype=np.float64)
            col_map[inst.id] = {
                "open": df["open"].to_numpy(dtype=np.float64),
                "high": df["high"].to_numpy(dtype=np.float64),
                "low": df["low"].to_numpy(dtype=np.float64),
                "close": c_arr,
                "volume": df["volume"].to_numpy(dtype=np.float64),
            }
            # Anchor Buy & Hold to the FIRST real finite positive price in the backtest window (never fabricate 1.0)
            eval_c = c_arr[eval_idx_arr]
            valid_c = eval_c[np.isfinite(eval_c) & (eval_c > 0.0)]
            bh_start[inst.id] = float(valid_c[0]) if len(valid_c) > 0 else math.nan

        total_bars = len(eval_indices)
        if progress_callback is not None:
            progress_callback("simulate", 0, total_bars)

        use_dynamic_universe = self.config.universe.enabled
        screener = (
            UniverseScreener(self.config.name, self.config.universe)
            if use_dynamic_universe
            else None
        )
        last_period_key: str | None = None
        current_eligible_ids: set[str] | None = None
        universe_history: list[UniverseSnapshot] = []

        records: list[dict[str, Any]] = []
        for step_num, idx in enumerate(eval_indices, start=1):
            ts = ensure_utc(common_idx[idx])
            bars_now: dict[str, Candle] = {}
            slices_now: dict[str, pd.DataFrame] = {}
            for inst in instruments:
                arrs = col_map[inst.id]
                c_val = float(arrs["close"][idx])
                o_val = float(arrs["open"][idx])
                h_val = float(arrs["high"][idx])
                l_val = float(arrs["low"][idx])
                v_val = float(arrs["volume"][idx])
                slices_now[inst.id] = aligned[inst.id].iloc[: idx + 1]
                # Never fabricate a synthetic Candle before an instrument is listed / has a valid price
                if not (math.isfinite(c_val) and c_val > 0.0):
                    continue
                if not (math.isfinite(o_val) and o_val > 0.0):
                    o_val = c_val
                bars_now[inst.id] = Candle(
                    timestamp=ts,
                    open=o_val,
                    high=h_val if (math.isfinite(h_val) and h_val > 0.0) else max(o_val, c_val),
                    low=l_val if (math.isfinite(l_val) and l_val > 0.0) else min(o_val, c_val),
                    close=c_val,
                    volume=max(0.0, v_val) if math.isfinite(v_val) else 0.0,
                    adj_close=c_val,
                )

            # Strictly causal point-in-time dynamic universe refresh at each period boundary
            if screener is not None:
                pkey = period_key_for_timestamp(ts, self.config.universe.rebalance_cadence)
                if pkey != last_period_key:
                    snap = screener.select_point_in_time(
                        pool_instruments=instruments,
                        candles_by_id=slices_now,
                        as_of=ts,
                        previous_ids=current_eligible_ids,
                    )
                    current_eligible_ids = snap.instrument_id_set
                    last_period_key = pkey
                    universe_history.append(snap)

            # Execute pending next_open orders (SELLs before BUYs) at open[t]
            broker.on_new_bars(bars_now, instruments)

            # Run the EXACT shared PortfolioStepRunner on causal slices [:idx+1]
            outcome = step_runner.run_step(
                candles_by_id=slices_now,
                now=ts,
                check_staleness=False,
                enforce_idempotency=False,
                persist=False,
                notify=False,
                eligible_ids=current_eligible_ids,
                exit_policy=self.config.universe.exit_policy,
            )

            pf = outcome.portfolio_after or broker.get_multi_portfolio(instruments)
            rec: dict[str, Any] = {
                "timestamp": ts,
                "equity": pf.equity,
                "cash": pf.cash,
                "high_water_mark": pf.high_water_mark,
                "drawdown": pf.drawdown,
                "w_cash": (pf.cash / pf.equity) if pf.equity > 0 else 1.0,
                "halted": pf.halted,
                "universe_size": len(current_eligible_ids) if current_eligible_ids is not None else len(instruments),
                "active_positions": sum(1 for inst in instruments if pf.position_qty(inst.id) > 0),
            }
            for inst in instruments:
                bar_i = bars_now.get(inst.id)
                qty = pf.position_qty(inst.id)
                if bar_i is not None:
                    px = bar_i.close
                    b0 = bh_start[inst.id]
                    bh_eq = cash0 * (px / b0) if (math.isfinite(b0) and b0 > 0.0) else math.nan
                    rec[f"price_{inst.id}"] = px
                    rec[f"qty_{inst.id}"] = qty
                    rec[f"w_{inst.id}"] = (qty * px / pf.equity) if pf.equity > 0 else 0.0
                    rec[f"bh_{inst.id}"] = bh_eq
                else:
                    rec[f"price_{inst.id}"] = math.nan
                    rec[f"qty_{inst.id}"] = qty
                    rec[f"w_{inst.id}"] = 0.0
                    rec[f"bh_{inst.id}"] = math.nan
            rec["buy_and_hold_equity"] = rec[f"bh_{benchmark.id}"]
            records.append(rec)

            if progress_callback is not None and (step_num % 100 == 0 or step_num == total_bars):
                progress_callback("simulate", step_num, total_bars)

        equity_df = pd.DataFrame(records).set_index("timestamp")
        equity_df.index = pd.to_datetime(equity_df.index, utc=True)

        metrics = compute_performance_metrics(
            equity_df=equity_df,
            fills=broker.fills,
            calendar=self.calendar,
            timeframe=self.config.data.timeframe,
        )

        # Per-asset Buy & Hold ROI over each asset's actual listed period (ignoring pre-listing NaNs)
        asset_bh_rois: dict[str, float] = {}
        for inst in instruments:
            col = f"bh_{inst.id}"
            s_arr = equity_df[col].to_numpy(dtype=np.float64)
            valid_s = s_arr[np.isfinite(s_arr) & (s_arr > 0.0)]
            asset_bh_rois[inst.id] = float(valid_s[-1] / valid_s[0] - 1.0) if len(valid_s) >= 2 else 0.0

        # Yearly compounded returns breakdown
        yearly_returns: dict[int, float] = {}
        eq_series = equity_df["equity"]
        for yr, grp in eq_series.groupby(eq_series.index.year):
            if len(grp) >= 2 and float(grp.iloc[0]) > 0:
                yearly_returns[int(yr)] = float(grp.iloc[-1] / grp.iloc[0] - 1.0)

        return PortfolioBacktestResult(
            config_name=self.config.name,
            instruments=list(instruments),
            benchmark_id=benchmark.id,
            timeframe=self.config.data.timeframe,
            equity_df=equity_df,
            fills=list(broker.fills),
            metrics=metrics,
            asset_bh_rois=asset_bh_rois,
            yearly_returns=yearly_returns,
            universe_history=universe_history,
        )
