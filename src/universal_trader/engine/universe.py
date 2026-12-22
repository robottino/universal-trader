"""Dynamic investable-universe screener ('tribuna -> panchina') shared by live & backtest.

Implements strictly causal liquidity-based universe screening with entry/exit hysteresis:
- Ranking criterion: trailing 30-day MEDIAN daily USD dollar volume (close * volume) on Bitfinex.
- Entry (AND): clean USD spot pair, >= min_history_days, ADV >= min_adv_usd_enter,
  spread <= max_spread_bps_enter (when available), and rank <= top_m_enter (or in core_ids).
- Exit (OR): delisted/blacklisted, ADV < min_adv_usd_exit, spread > max_spread_bps_exit,
  or rank > top_m_exit (core_ids stay in the bench unless delisted/blacklisted).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import numpy as np
import pandas as pd

from universal_trader.core.config import UniverseConfig
from universal_trader.core.logging import get_logger
from universal_trader.core.models import AssetClass, Instrument, ensure_utc
from universal_trader.data.utils import DataProviderError

logger = get_logger(__name__)

_SURVIVORSHIP_WARNING = (
    "Point-in-time historical backtest uses currently-listed Bitfinex pairs as the candidate pool "
    "(delisted/failed historical coins are unavailable via Bitfinex public API). "
    "Treat multi-year results as an upper bound and apply conservative altcoin slippage/spread."
)


@dataclass(frozen=True)
class BitfinexPairInfo:
    """Metadata for a single Bitfinex spot pair discovered from public v2 API."""

    symbol: str  # e.g. tBTCUSD, tXAUT:USD
    base: str  # e.g. BTC, XAUT
    quote: str  # e.g. USD
    instrument_id: str  # e.g. BTC/USD, XAUT/USD
    last_price: float
    volume_24h_usd: float
    spread_bps: float | None
    min_qty: float
    qty_step: float = 0.0001
    min_notional: float = 10.0

    def to_instrument(self) -> Instrument:
        """Convert discovered Bitfinex pair into a validated Instrument."""
        return Instrument(
            id=self.instrument_id,
            asset_class=AssetClass.CRYPTO,
            base=self.base,
            quote_currency=self.quote,
            calendar="24/7",
            fractional=True,
            min_qty=max(1e-8, float(self.min_qty)),
            qty_step=max(1e-8, float(self.qty_step)),
            min_notional=max(1.0, float(self.min_notional)),
            provider_symbols={"bitfinex": self.symbol},
        )


@dataclass(frozen=True)
class UniverseAssetMetric:
    """Audit record for a single candidate evaluated during a universe screening cycle."""

    instrument_id: str
    symbol: str
    base: str
    median_adv_usd: float
    spread_bps: float | None
    history_days: float
    rank: int | None
    status: str  # core | entered | retained | exited | excluded | insufficient_history | illiquid | out_of_rank
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "symbol": self.symbol,
            "base": self.base,
            "median_adv_usd": round(self.median_adv_usd, 2) if math.isfinite(self.median_adv_usd) else 0.0,
            "spread_bps": round(self.spread_bps, 2) if (self.spread_bps is not None and math.isfinite(self.spread_bps)) else None,
            "history_days": round(self.history_days, 1) if math.isfinite(self.history_days) else 0.0,
            "rank": self.rank,
            "status": self.status,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UniverseAssetMetric:
        return cls(
            instrument_id=str(data["instrument_id"]),
            symbol=str(data.get("symbol", "")),
            base=str(data.get("base", "")),
            median_adv_usd=float(data.get("median_adv_usd", 0.0)),
            spread_bps=float(data["spread_bps"]) if data.get("spread_bps") is not None else None,
            history_days=float(data.get("history_days", 0.0)),
            rank=int(data["rank"]) if data.get("rank") is not None else None,
            status=str(data.get("status", "")),
            reason=str(data.get("reason", "")),
        )


@dataclass(frozen=True)
class UniverseSnapshot:
    """Immutable snapshot of the investable universe ('panchina') for a given period."""

    config_name: str
    period_key: str  # e.g. "2026-12" (monthly) or "2026-W51" (weekly)
    effective_at: datetime
    instruments: list[Instrument]
    metrics: list[UniverseAssetMetric] = field(default_factory=list)
    source: str = "live_bitfinex"  # live_bitfinex | point_in_time_backtest | static
    survivorship_note: str = ""

    @property
    def instrument_ids(self) -> list[str]:
        return [inst.id for inst in self.instruments]

    @property
    def instrument_id_set(self) -> set[str]:
        return {inst.id for inst in self.instruments}


def period_key_for_timestamp(ts: datetime | pd.Timestamp, cadence: str = "monthly") -> str:
    """Return canonical UTC period key for universe refresh scheduling."""
    dt = ensure_utc(ts)
    if cadence == "weekly":
        iso_year, iso_week, _ = dt.isocalendar()
        return f"{iso_year:04d}-W{iso_week:02d}"
    if cadence == "quarterly":
        q = (dt.month - 1) // 3 + 1
        return f"{dt.year:04d}-Q{q}"
    if cadence == "semi_annual":
        h = 1 if dt.month <= 6 else 2
        return f"{dt.year:04d}-H{h}"
    if cadence == "annual":
        return f"{dt.year:04d}"
    return f"{dt.year:04d}-{dt.month:02d}"


def _parse_bitfinex_spot_symbol(symbol: str, quote_currency: str = "USD") -> tuple[str, str] | None:
    """Parse a Bitfinex spot symbol like 'tBTCUSD' or 'tXAUT:USD' into (base, quote)."""
    if not symbol.startswith("t"):
        return None
    body = symbol[1:]
    if "TEST" in body.upper() or "F0" in body.upper():
        return None
    q = quote_currency.upper()
    if ":" in body:
        parts = body.split(":", 1)
        if len(parts) != 2:
            return None
        base, quote = parts[0].upper(), parts[1].upper()
        if quote != q or not base:
            return None
        return base, quote
    if body.upper().endswith(q) and len(body) > len(q):
        base = body[: -len(q)].upper()
        if not base:
            return None
        return base, q
    return None


def _qty_step_from_min_qty(min_qty: float) -> float:
    """Infer a sensible fractional order quantity step from Bitfinex's min_order_size."""
    if min_qty <= 0 or not math.isfinite(min_qty):
        return 0.0001
    exp = math.floor(math.log10(min_qty)) - 1
    step = 10.0 ** max(-8, min(0, exp))
    return float(step)


def fetch_bitfinex_usd_catalog(
    *,
    quote_currency: str = "USD",
    pub_url: str = "https://api-pub.bitfinex.com",
    timeout_seconds: float = 20.0,
) -> list[BitfinexPairInfo]:
    """Fetch all active Bitfinex spot pairs for quote_currency with live 24h volume, spread, and min_qty."""
    base_url = pub_url.rstrip("/")
    with httpx.Client(timeout=timeout_seconds) as client:
        r_tick = client.get(f"{base_url}/v2/tickers", params={"symbols": "ALL"})
        r_tick.raise_for_status()
        raw_tickers = r_tick.json()
        if not isinstance(raw_tickers, list):
            raise DataProviderError(f"Unexpected Bitfinex tickers response: {type(raw_tickers)}")

        min_qty_by_pair: dict[str, float] = {}
        try:
            r_info = client.get(f"{base_url}/v2/conf/pub:info:pair")
            if r_info.status_code == 200:
                payload = r_info.json()
                if isinstance(payload, list) and payload and isinstance(payload[0], list):
                    for item in payload[0]:
                        if isinstance(item, list) and len(item) >= 2 and isinstance(item[1], list) and len(item[1]) >= 4:
                            pair_key = str(item[0]).upper()
                            try:
                                min_qty_by_pair[pair_key] = float(item[1][3])
                            except (TypeError, ValueError):
                                continue
        except httpx.HTTPError as exc:
            logger.warning("Could not fetch Bitfinex pub:info:pair metadata (%s); using default min_qty.", exc)

    pairs: list[BitfinexPairInfo] = []
    for row in raw_tickers:
        if not isinstance(row, list) or len(row) < 9:
            continue
        sym = str(row[0])
        parsed = _parse_bitfinex_spot_symbol(sym, quote_currency=quote_currency)
        if parsed is None:
            continue
        base, quote = parsed
        try:
            bid = float(row[1])
            ask = float(row[3])
            last = float(row[7])
            vol = float(row[8])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(last) and last > 0.0):
            continue
        vol_usd = max(0.0, last * vol) if math.isfinite(vol) else 0.0
        spread_bps: float | None = None
        if math.isfinite(bid) and math.isfinite(ask) and bid > 0.0 and ask >= bid:
            mid = 0.5 * (bid + ask)
            if mid > 0.0:
                spread_bps = ((ask - bid) / mid) * 10_000.0
        pair_key = sym[1:].upper()
        min_qty = min_qty_by_pair.get(pair_key, 0.001)
        pairs.append(
            BitfinexPairInfo(
                symbol=sym,
                base=base,
                quote=quote,
                instrument_id=f"{base}/{quote}",
                last_price=last,
                volume_24h_usd=vol_usd,
                spread_bps=spread_bps,
                min_qty=min_qty,
                qty_step=_qty_step_from_min_qty(min_qty),
                min_notional=10.0,
            )
        )

    pairs.sort(key=lambda p: (-p.volume_24h_usd, p.instrument_id))
    return pairs


def compute_median_daily_dollar_volume(
    df: pd.DataFrame,
    *,
    window_days: int = 30,
    as_of: datetime | pd.Timestamp | None = None,
) -> tuple[float, float]:
    """Strictly causal trailing median daily USD dollar volume and listing history length (days).

    Only inspects rows with timestamp <= as_of (when provided).
    Returns (median_adv_usd, history_days).
    """
    if df is None or df.empty:
        return 0.0, 0.0

    sub = df
    if as_of is not None:
        cutoff = pd.Timestamp(ensure_utc(as_of))
        sub = df.loc[df.index <= cutoff]
        if sub.empty:
            return 0.0, 0.0

    close = pd.to_numeric(sub["close"], errors="coerce").to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(close) & (close > 0.0)
    if not np.any(valid_mask):
        return 0.0, 0.0

    valid_idx = sub.index[valid_mask]
    first_ts = valid_idx[0]
    last_ts = valid_idx[-1]
    history_days = max(0.0, float((last_ts - first_ts).total_seconds()) / 86_400.0)

    vol = pd.to_numeric(sub["volume"], errors="coerce").to_numpy(dtype=np.float64)
    dv = np.where(valid_mask & np.isfinite(vol) & (vol >= 0.0), close * vol, 0.0)

    # Restrict strictly to trailing window_days ending at last_ts (or as_of)
    ref_end = pd.Timestamp(ensure_utc(as_of)) if as_of is not None else last_ts
    win_start = ref_end - pd.Timedelta(days=int(window_days))
    in_win = (sub.index > win_start) & (sub.index <= ref_end) & valid_mask
    if not np.any(in_win):
        return 0.0, history_days

    win_dates = sub.index[in_win].floor("D")
    win_dv = pd.Series(dv[in_win], index=win_dates)
    daily_dv = win_dv.groupby(level=0).sum()
    min_days = max(3, int(window_days) // 3)
    if len(daily_dv) < min_days:
        return 0.0, history_days

    median_adv = float(np.median(daily_dv.to_numpy(dtype=np.float64)))
    return (median_adv if math.isfinite(median_adv) else 0.0), history_days


class UniverseScreener:
    """Shared universe selector ('tribuna -> panchina') for both live/paper and point-in-time backtest."""

    def __init__(self, config_name: str, universe_cfg: UniverseConfig) -> None:
        self.config_name = config_name
        self.cfg = universe_cfg
        self._excluded_bases = {b.upper() for b in universe_cfg.excluded_bases}
        self._core_ids = {cid.upper() for cid in universe_cfg.core_ids}

    def is_clean_instrument(self, inst: Instrument) -> bool:
        """Return True if instrument matches quote currency and is not in excluded_bases."""
        if inst.quote_currency.upper() != self.cfg.quote_currency.upper():
            return False
        return inst.base.upper() not in self._excluded_bases

    def select_universe(
        self,
        *,
        candidates: list[Instrument],
        adv_by_id: dict[str, float],
        history_days_by_id: dict[str, float],
        spread_bps_by_id: dict[str, float | None] | None = None,
        previous_ids: set[str] | None = None,
        as_of: datetime,
        source: str = "live_bitfinex",
        survivorship_note: str = "",
    ) -> UniverseSnapshot:
        """Apply exact AND/OR entry/exit hysteresis rules to produce a UniverseSnapshot."""
        prev = {iid.upper() for iid in (previous_ids or set())}
        spreads = spread_bps_by_id or {}
        as_of_utc = ensure_utc(as_of)
        pkey = period_key_for_timestamp(as_of_utc, self.cfg.rebalance_cadence)

        # 1. Partition clean mature candidates for ranking
        rankable: list[Instrument] = []
        clean_map: dict[str, bool] = {}
        for inst in candidates:
            clean = self.is_clean_instrument(inst)
            clean_map[inst.id] = clean
            if not clean:
                continue
            h_days = float(history_days_by_id.get(inst.id, 0.0))
            if h_days >= float(self.cfg.min_history_days):
                rankable.append(inst)

        # Deterministic ranking: descending by 30d median ADV USD, tie-break by instrument_id
        rankable.sort(key=lambda i: (-float(adv_by_id.get(i.id, 0.0)), i.id))
        rank_by_id: dict[str, int] = {inst.id: idx for idx, inst in enumerate(rankable, start=1)}

        selected: list[Instrument] = []
        metrics: list[UniverseAssetMetric] = []

        for inst in candidates:
            sym = inst.provider_symbols.get("bitfinex", inst.id)
            adv = float(adv_by_id.get(inst.id, 0.0))
            h_days = float(history_days_by_id.get(inst.id, 0.0))
            sp = spreads.get(inst.id)
            rank = rank_by_id.get(inst.id)
            iid_u = inst.id.upper()
            is_core = iid_u in self._core_ids
            was_in = iid_u in prev

            if not clean_map[inst.id]:
                metrics.append(
                    UniverseAssetMetric(
                        instrument_id=inst.id,
                        symbol=sym,
                        base=inst.base,
                        median_adv_usd=adv,
                        spread_bps=sp,
                        history_days=h_days,
                        rank=None,
                        status="excluded",
                        reason="Excluded base or quote currency",
                    )
                )
                continue

            if is_core:
                if h_days > 0.0:
                    selected.append(inst)
                    metrics.append(
                        UniverseAssetMetric(
                            instrument_id=inst.id,
                            symbol=sym,
                            base=inst.base,
                            median_adv_usd=adv,
                            spread_bps=sp,
                            history_days=h_days,
                            rank=rank,
                            status="core",
                            reason="Core fixed bench asset",
                        )
                    )
                else:
                    metrics.append(
                        UniverseAssetMetric(
                            instrument_id=inst.id,
                            symbol=sym,
                            base=inst.base,
                            median_adv_usd=adv,
                            spread_bps=sp,
                            history_days=h_days,
                            rank=None,
                            status="insufficient_history",
                            reason="Core asset unlisted at timestamp",
                        )
                    )
                continue

            if h_days < float(self.cfg.min_history_days):
                status = "exited" if was_in else "insufficient_history"
                metrics.append(
                    UniverseAssetMetric(
                        instrument_id=inst.id,
                        symbol=sym,
                        base=inst.base,
                        median_adv_usd=adv,
                        spread_bps=sp,
                        history_days=h_days,
                        rank=None,
                        status=status,
                        reason=f"History {h_days:.0f}d < {self.cfg.min_history_days}d",
                    )
                )
                continue

            assert rank is not None
            if was_in:
                # EXIT rules (OR)
                exit_reasons: list[str] = []
                if adv < self.cfg.min_adv_usd_exit:
                    exit_reasons.append(f"ADV ${adv:,.0f} < ${self.cfg.min_adv_usd_exit:,.0f}")
                if sp is not None and sp > self.cfg.max_spread_bps_exit:
                    exit_reasons.append(f"spread {sp:.1f}bps > {self.cfg.max_spread_bps_exit:.0f}bps")
                if rank > self.cfg.top_m_exit:
                    exit_reasons.append(f"rank #{rank} > #{self.cfg.top_m_exit}")
                if exit_reasons:
                    metrics.append(
                        UniverseAssetMetric(
                            instrument_id=inst.id,
                            symbol=sym,
                            base=inst.base,
                            median_adv_usd=adv,
                            spread_bps=sp,
                            history_days=h_days,
                            rank=rank,
                            status="exited",
                            reason="; ".join(exit_reasons),
                        )
                    )
                else:
                    selected.append(inst)
                    metrics.append(
                        UniverseAssetMetric(
                            instrument_id=inst.id,
                            symbol=sym,
                            base=inst.base,
                            median_adv_usd=adv,
                            spread_bps=sp,
                            history_days=h_days,
                            rank=rank,
                            status="retained",
                            reason=f"Retained (rank #{rank} <= #{self.cfg.top_m_exit})",
                        )
                    )
            else:
                # ENTRY rules (AND)
                if adv < self.cfg.min_adv_usd_enter:
                    metrics.append(
                        UniverseAssetMetric(
                            instrument_id=inst.id,
                            symbol=sym,
                            base=inst.base,
                            median_adv_usd=adv,
                            spread_bps=sp,
                            history_days=h_days,
                            rank=rank,
                            status="illiquid",
                            reason=f"ADV ${adv:,.0f} < ${self.cfg.min_adv_usd_enter:,.0f}",
                        )
                    )
                elif sp is not None and sp > self.cfg.max_spread_bps_enter:
                    metrics.append(
                        UniverseAssetMetric(
                            instrument_id=inst.id,
                            symbol=sym,
                            base=inst.base,
                            median_adv_usd=adv,
                            spread_bps=sp,
                            history_days=h_days,
                            rank=rank,
                            status="illiquid",
                            reason=f"spread {sp:.1f}bps > {self.cfg.max_spread_bps_enter:.0f}bps",
                        )
                    )
                elif rank > self.cfg.top_m_enter:
                    metrics.append(
                        UniverseAssetMetric(
                            instrument_id=inst.id,
                            symbol=sym,
                            base=inst.base,
                            median_adv_usd=adv,
                            spread_bps=sp,
                            history_days=h_days,
                            rank=rank,
                            status="out_of_rank",
                            reason=f"rank #{rank} > #{self.cfg.top_m_enter}",
                        )
                    )
                else:
                    selected.append(inst)
                    metrics.append(
                        UniverseAssetMetric(
                            instrument_id=inst.id,
                            symbol=sym,
                            base=inst.base,
                            median_adv_usd=adv,
                            spread_bps=sp,
                            history_days=h_days,
                            rank=rank,
                            status="entered",
                            reason=f"Entered (rank #{rank} <= #{self.cfg.top_m_enter})",
                        )
                    )

        # Sort selected deterministically: core first (preserving core_ids order), then by rank
        core_order = {cid.upper(): idx for idx, cid in enumerate(self.cfg.core_ids)}
        selected.sort(
            key=lambda i: (
                0 if i.id.upper() in core_order else 1,
                core_order.get(i.id.upper(), 999),
                rank_by_id.get(i.id, 999_999),
                i.id,
            )
        )
        metrics.sort(
            key=lambda m: (
                0 if m.status in {"core", "entered", "retained"} else 1,
                m.rank if m.rank is not None else 999_999,
                -m.median_adv_usd,
                m.instrument_id,
            )
        )
        return UniverseSnapshot(
            config_name=self.config_name,
            period_key=pkey,
            effective_at=as_of_utc,
            instruments=selected,
            metrics=metrics,
            source=source,
            survivorship_note=survivorship_note,
        )

    def select_point_in_time(
        self,
        *,
        pool_instruments: list[Instrument],
        candles_by_id: dict[str, pd.DataFrame],
        as_of: datetime | pd.Timestamp,
        previous_ids: set[str] | None = None,
    ) -> UniverseSnapshot:
        """Strictly causal historical selection at timestamp as_of using only candles <= as_of."""
        as_of_utc = ensure_utc(as_of)
        adv_by_id: dict[str, float] = {}
        hist_by_id: dict[str, float] = {}
        for inst in pool_instruments:
            df = candles_by_id.get(inst.id)
            if df is None or df.empty:
                adv_by_id[inst.id] = 0.0
                hist_by_id[inst.id] = 0.0
                continue
            adv, h_days = compute_median_daily_dollar_volume(
                df,
                window_days=self.cfg.adv_window_days,
                as_of=as_of_utc,
            )
            adv_by_id[inst.id] = adv
            hist_by_id[inst.id] = h_days

        return self.select_universe(
            candidates=pool_instruments,
            adv_by_id=adv_by_id,
            history_days_by_id=hist_by_id,
            spread_bps_by_id=None,
            previous_ids=previous_ids,
            as_of=as_of_utc,
            source="point_in_time_backtest",
            survivorship_note=_SURVIVORSHIP_WARNING,
        )

    def refresh_live(
        self,
        *,
        provider: Any,
        seed_instruments: list[Instrument] | None = None,
        previous_snapshot: UniverseSnapshot | None = None,
        now: datetime | None = None,
        pub_url: str = "https://api-pub.bitfinex.com",
    ) -> UniverseSnapshot:
        """Refresh the live investable universe from Bitfinex public v2 endpoints + 1D history."""
        as_of = ensure_utc(now or datetime.now(UTC))
        catalog = fetch_bitfinex_usd_catalog(
            quote_currency=self.cfg.quote_currency,
            pub_url=pub_url,
        )
        seed_by_id = {inst.id: inst for inst in (seed_instruments or [])}
        prev_ids = previous_snapshot.instrument_id_set if previous_snapshot is not None else set()

        # Pre-select clean pairs to inspect 1D candles (core + previous + active candidates
        # above a conservative 24h volume pre-filter) so we stay well below Bitfinex rate limits.
        inspect_limit = max(self.cfg.top_m_exit + 5, 25)
        pre_min_24h_vol = max(1_000.0, 0.25 * self.cfg.min_adv_usd_exit)
        clean_pairs = [
            p for p in catalog if p.base.upper() not in self._excluded_bases
        ]
        to_inspect_ids: set[str] = set()
        for p in clean_pairs[:inspect_limit]:
            if p.volume_24h_usd >= pre_min_24h_vol and (
                p.spread_bps is None or p.spread_bps <= self.cfg.max_spread_bps_exit * 1.5
            ):
                to_inspect_ids.add(p.instrument_id)
        for iid in self._core_ids | {x.upper() for x in prev_ids}:
            to_inspect_ids.add(iid)

        candidates: list[Instrument] = []
        adv_by_id: dict[str, float] = {}
        hist_by_id: dict[str, float] = {}
        spread_by_id: dict[str, float | None] = {}

        lookback_days = max(self.cfg.min_history_days + 20, self.cfg.adv_window_days + 10)
        start_dt = as_of - timedelta(days=lookback_days)

        fetched_count = 0
        for pair in catalog:
            # Prefer seed instrument config (e.g. bitfinex_paper symbol mapping) if present
            inst = seed_by_id.get(pair.instrument_id) or pair.to_instrument()
            if inst.id in seed_by_id and "bitfinex" not in inst.provider_symbols:
                ps = dict(inst.provider_symbols)
                ps["bitfinex"] = pair.symbol
                inst = inst.model_copy(update={"provider_symbols": ps})
            candidates.append(inst)
            spread_by_id[inst.id] = pair.spread_bps

            if pair.base.upper() in self._excluded_bases or pair.instrument_id.upper() not in {
                x.upper() for x in to_inspect_ids
            }:
                adv_by_id[inst.id] = pair.volume_24h_usd
                hist_by_id[inst.id] = 0.0
                continue

            if fetched_count > 0:
                time.sleep(0.5)
            fetched_count += 1
            try:
                df_1d = provider.fetch_ohlcv(
                    instrument=inst,
                    timeframe="1d",
                    start=start_dt,
                    end=as_of,
                )
                adv, h_days = compute_median_daily_dollar_volume(
                    df_1d,
                    window_days=self.cfg.adv_window_days,
                    as_of=as_of,
                )
                adv_by_id[inst.id] = adv
                hist_by_id[inst.id] = h_days
            except Exception as exc:
                logger.warning("Universe refresh failed 1D history fetch for %s: %s", inst.id, exc)
                adv_by_id[inst.id] = 0.0
                hist_by_id[inst.id] = 0.0

        return self.select_universe(
            candidates=candidates,
            adv_by_id=adv_by_id,
            history_days_by_id=hist_by_id,
            spread_bps_by_id=spread_by_id,
            previous_ids=prev_ids,
            as_of=as_of,
            source="live_bitfinex",
        )


def build_backtest_candidate_pool(
    *,
    seed_instruments: list[Instrument],
    universe_cfg: UniverseConfig,
    pub_url: str = "https://api-pub.bitfinex.com",
) -> list[Instrument]:
    """Build the historical candidate pool for point-in-time backtesting.

    Merges explicit seed_instruments with the top clean USD pairs from Bitfinex's live catalog
    (up to universe_cfg.backtest_pool_size). Falls back to seed_instruments if offline.
    """
    excluded = {b.upper() for b in universe_cfg.excluded_bases}
    by_id: dict[str, Instrument] = {inst.id: inst for inst in seed_instruments}

    try:
        catalog = fetch_bitfinex_usd_catalog(
            quote_currency=universe_cfg.quote_currency,
            pub_url=pub_url,
        )
        added = 0
        for pair in catalog:
            if pair.base.upper() in excluded:
                continue
            if pair.instrument_id not in by_id:
                by_id[pair.instrument_id] = pair.to_instrument()
                added += 1
            if len(by_id) >= universe_cfg.backtest_pool_size:
                break
        logger.info(
            "Built backtest candidate pool: %d instruments (%d seed + %d discovered from Bitfinex)",
            len(by_id),
            len(seed_instruments),
            added,
        )
    except Exception as exc:
        logger.warning(
            "Could not fetch Bitfinex live catalog for backtest pool (%s); using %d seed instruments.",
            exc,
            len(by_id),
        )

    return list(by_id.values())
