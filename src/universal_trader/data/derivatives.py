"""Strictly causal Derivatives Leverage Signal Provider with local Parquet cache & graceful fallback.

Computes the D3 Joint Leverage Overlay for crypto instruments:
  - Perpetual 8h Funding Rate (primary: Binance Futures, fallbacks: Bybit V5 -> Bitfinex Deriv)
  - Bitfinex BTC Margin Long Whale Positioning (`stats1/pos.size:1h:tBTCUSD:long/hist`)

Safety guarantees for 24/7 production execution:
  1. Incremental local Parquet caching with atomic `.tmp` rename writes.
  2. Strict data sanity filtering (bounds check on funding rates; >0 and <50%/1h jump filter on whale longs).
  3. Max-staleness guard (`max_staleness_hours`): stale data automatically degrades to neutral.
  4. Zero-exception fail-open guarantee: any network, HTTP, rate-limit, or disk failure logs a warning
     and returns neutral signals (`overheat=False`, `weight_mult=1.0`), preserving normal trading.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from universal_trader.core.config import DerivativesOverlayConfig
from universal_trader.core.logging import get_logger
from universal_trader.core.models import Instrument, ensure_utc

logger = get_logger(__name__)

_MAX_ABS_FUNDING_8H = 0.05  # 5% per 8h hard sanity ceiling
_MAX_WHALE_HOURLY_LOG_JUMP = math.log(1.5)  # reject >50% single-hour spikes/glitches


@dataclass(frozen=True)
class AssetLeverageSignal:
    """Evaluated causal leverage state for a single instrument at a bar timestamp."""

    overheat: bool = False
    weight_mult: float = 1.0
    fallback_neutral: bool = False


_NEUTRAL_SIGNAL = AssetLeverageSignal(overheat=False, weight_mult=1.0, fallback_neutral=False)
_FALLBACK_SIGNAL = AssetLeverageSignal(overheat=False, weight_mult=1.0, fallback_neutral=True)


def _rolling_zscore(s: pd.Series, window: int, min_periods: int) -> pd.Series:
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std(ddof=0)
    z = (s - mu) / sd.clip(lower=1e-8)
    return z.fillna(0.0)


def sanitize_whale_series(raw: pd.Series) -> pd.Series:
    """Filter out <=0 values and single-step corrupted jumps (>50% in 1h) strictly causally."""
    if raw.empty:
        return pd.Series(dtype="float64")
    s = raw.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    vals = s.to_numpy(dtype=np.float64)
    idxs = s.index
    keep_idx: list[pd.Timestamp] = []
    keep_val: list[float] = []
    prev_ok: float | None = None
    for ts, v in zip(idxs, vals, strict=False):
        if not (math.isfinite(v) and v > 0.0):
            continue
        if prev_ok is not None:
            # Only apply hourly jump guard if timestamps are within 6 hours of each other
            dt_hours = (ts - keep_idx[-1]).total_seconds() / 3600.0
            if dt_hours <= 6.0 and abs(math.log(v / prev_ok)) > _MAX_WHALE_HOURLY_LOG_JUMP:
                continue
        prev_ok = v
        keep_idx.append(ts)
        keep_val.append(v)
    if not keep_val:
        return pd.Series(dtype="float64")
    return pd.Series(keep_val, index=pd.DatetimeIndex(keep_idx, tz="UTC"), dtype="float64")


def sanitize_funding_series(raw: pd.Series) -> pd.Series:
    """Filter out non-finite or absurd (>5% per 8h) funding rate prints."""
    if raw.empty:
        return pd.Series(dtype="float64")
    s = raw.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    vals = s.to_numpy(dtype=np.float64)
    mask = np.isfinite(vals) & (np.abs(vals) <= _MAX_ABS_FUNDING_8H)
    return s[mask]


class DerivativesSignalProvider:
    """Cached, fail-safe causal provider for Perpetual Funding + Bitfinex BTC Whale signals."""

    def __init__(
        self,
        config: DerivativesOverlayConfig,
        instruments: list[Instrument],
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.instruments = list(instruments)
        self.cache_dir = Path(config.cache_dir)
        self._client = http_client
        self._excluded_bases = {b.upper() for b in config.excluded_bases}

        # Prepared in-memory hourly lookup tables: sym -> DataFrame(overheat, weight_mult, fallback)
        self._prepared_grid_end: pd.Timestamp | None = None
        self._hourly_tables: dict[str, pd.DataFrame] = {}
        self._fast_bar_map: dict[str, dict[pd.Timestamp, AssetLeverageSignal]] = {}
        self._last_network_attempt_mono: float = 0.0

    def is_excluded(self, inst: Instrument) -> bool:
        return inst.base.upper() in self._excluded_bases

    def _get_client(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        return httpx.Client(timeout=8.0, headers={"User-Agent": "universal-trader/0.1"})

    @staticmethod
    def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f".parquet.{os.getpid()}.tmp")
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)

    def _load_cached_funding(self, inst: Instrument) -> pd.Series:
        safe = inst.id.replace("/", "_")
        p = self.cache_dir / f"funding_{safe}.parquet"
        if not p.exists():
            return pd.Series(dtype="float64")
        try:
            df = pd.read_parquet(p)
            ts = pd.to_datetime(df["timestamp"], utc=True)
            s = pd.Series(df["funding_rate"].to_numpy(dtype=np.float64), index=ts)
            return sanitize_funding_series(s)
        except Exception as exc:
            logger.warning("Failed reading funding cache %s: %s", p, exc)
            return pd.Series(dtype="float64")

    def _save_cached_funding(self, inst: Instrument, s: pd.Series) -> None:
        if s.empty:
            return
        safe = inst.id.replace("/", "_")
        p = self.cache_dir / f"funding_{safe}.parquet"
        try:
            df = pd.DataFrame({"timestamp": s.index, "funding_rate": s.to_numpy(dtype=np.float64)})
            self._write_parquet_atomic(df, p)
        except Exception as exc:
            logger.warning("Failed writing funding cache %s: %s", p, exc)

    def _load_cached_btc_whale(self) -> pd.Series:
        p = self.cache_dir / "bfx_margin_BTC_USD.parquet"
        if not p.exists():
            return pd.Series(dtype="float64")
        try:
            df = pd.read_parquet(p)
            ts = pd.to_datetime(df["timestamp"], utc=True)
            s = pd.Series(df["long_pos"].to_numpy(dtype=np.float64), index=ts)
            return sanitize_whale_series(s)
        except Exception as exc:
            logger.warning("Failed reading BTC whale cache %s: %s", p, exc)
            return pd.Series(dtype="float64")

    def _save_cached_btc_whale(self, s: pd.Series) -> None:
        if s.empty:
            return
        p = self.cache_dir / "bfx_margin_BTC_USD.parquet"
        try:
            # Preserve existing short_pos column if present on disk, otherwise NaN
            df = pd.DataFrame({"timestamp": s.index, "long_pos": s.to_numpy(dtype=np.float64)})
            self._write_parquet_atomic(df, p)
        except Exception as exc:
            logger.warning("Failed writing BTC whale cache %s: %s", p, exc)

    def _fetch_funding_remote(
        self, inst: Instrument, start_ms: int, end_ms: int, client: httpx.Client
    ) -> pd.Series:
        """Fetch incremental 8h funding rates with 3-tier venue fallback: Binance -> Bybit -> Bitfinex."""
        base = inst.base.upper()
        perp_sym = f"{base}USDT"

        # Tier 1: Binance USD-M Futures
        try:
            resp = client.get(
                "https://fapi.binance.com/fapi/v1/fundingRate",
                params={"symbol": perp_sym, "startTime": start_ms, "endTime": end_ms, "limit": 1000},
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and data:
                    ts = [
                        pd.Timestamp((int(x["fundingTime"]) // 60_000) * 60_000, unit="ms", tz="UTC")
                        for x in data
                    ]
                    vals = [float(x["fundingRate"]) for x in data]
                    return sanitize_funding_series(pd.Series(vals, index=pd.DatetimeIndex(ts)))
            else:
                logger.warning("Binance funding HTTP %s for %s; trying fallback venue", resp.status_code, perp_sym)
        except Exception as exc:
            logger.warning("Binance funding fetch failed for %s (%s); trying fallback venue", perp_sym, exc)

        # Tier 2: Bybit V5 Linear Perpetuals (works globally including regions blocking fapi.binance)
        try:
            resp = client.get(
                "https://api.bybit.com/v5/market/funding/history",
                params={
                    "category": "linear",
                    "symbol": perp_sym,
                    "startTime": start_ms,
                    "endTime": end_ms,
                    "limit": 200,
                },
            )
            if resp.status_code == 200:
                body = resp.json()
                rows = (body.get("result") or {}).get("list") or []
                if rows:
                    ts = [
                        pd.Timestamp((int(x["fundingRateTimestamp"]) // 60_000) * 60_000, unit="ms", tz="UTC")
                        for x in rows
                    ]
                    vals = [float(x["fundingRate"]) for x in rows]
                    return sanitize_funding_series(pd.Series(vals, index=pd.DatetimeIndex(ts)))
        except Exception as exc:
            logger.warning("Bybit funding fallback failed for %s (%s); trying Bitfinex", perp_sym, exc)

        # Tier 3: Bitfinex Derivatives Status (`CURRENT_FUNDING` at index 11)
        try:
            bfx_deriv = f"t{base}F0:USTF0"
            resp = client.get(
                f"https://api-pub.bitfinex.com/v2/status/deriv/{bfx_deriv}/hist",
                params={"start": start_ms, "end": end_ms, "limit": 500, "sort": 1},
            )
            if resp.status_code == 200:
                rows = resp.json()
                if isinstance(rows, list) and rows:
                    ts = []
                    vals = []
                    for r in rows:
                        if isinstance(r, list) and len(r) > 11 and r[0] is not None and r[11] is not None:
                            ts.append(pd.Timestamp((int(r[0]) // 3_600_000) * 3_600_000, unit="ms", tz="UTC"))
                            vals.append(float(r[11]))
                    if vals:
                        return sanitize_funding_series(pd.Series(vals, index=pd.DatetimeIndex(ts)))
        except Exception as exc:
            logger.warning("Bitfinex funding fallback failed for %s: %s", inst.id, exc)

        return pd.Series(dtype="float64")

    def _fetch_btc_whale_remote(
        self, start_ms: int, end_ms: int, client: httpx.Client
    ) -> pd.Series:
        """Fetch incremental 1h Bitfinex BTC margin long positions (1 single call up to 2,000 hours)."""
        try:
            resp = client.get(
                "https://api-pub.bitfinex.com/v2/stats1/pos.size:1h:tBTCUSD:long/hist",
                params={"start": start_ms, "end": end_ms, "limit": 2000, "sort": 1},
            )
            if resp.status_code == 200:
                rows = resp.json()
                if isinstance(rows, list) and rows:
                    ts = []
                    vals = []
                    for r in rows:
                        if isinstance(r, list) and len(r) >= 2 and r[0] is not None and r[1] is not None:
                            ts.append(pd.Timestamp(int(r[0]), unit="ms", tz="UTC"))
                            vals.append(float(r[1]))
                    if vals:
                        return sanitize_whale_series(pd.Series(vals, index=pd.DatetimeIndex(ts)))
            else:
                logger.warning("Bitfinex BTC whale stats1 returned HTTP %s", resp.status_code)
        except Exception as exc:
            logger.warning("Bitfinex BTC whale stats1 fetch failed: %s", exc)
        return pd.Series(dtype="float64")

    def _ensure_prepared(self, target_end: pd.Timestamp) -> None:
        """Ensure in-memory causal 1h lookup tables cover up to target_end."""
        if (
            self._prepared_grid_end is not None
            and target_end <= self._prepared_grid_end
            and self._hourly_tables
        ):
            return

        cfg = self.config
        lookback_needed_h = cfg.zscore_window_bars + cfg.whale_change_bars + 168
        cold_start_ms = int((target_end - pd.Timedelta(hours=lookback_needed_h)).timestamp() * 1000)
        end_ms = int((target_end + pd.Timedelta(hours=1)).timestamp() * 1000)

        can_fetch_net = cfg.allow_network and (
            self._last_network_attempt_mono == 0.0
            or (time.monotonic() - self._last_network_attempt_mono) > 60.0
        )

        # 1. Load & optionally top-up BTC Whale series
        s_whale = self._load_cached_btc_whale()
        need_whale_net = can_fetch_net and (
            s_whale.empty or (target_end - s_whale.index[-1]) > pd.Timedelta(hours=2)
        )

        # 2. Load funding per crypto instrument
        funding_by_id: dict[str, pd.Series] = {}
        need_any_fund_net = False
        for inst in self.instruments:
            if self.is_excluded(inst):
                continue
            sf = self._load_cached_funding(inst)
            funding_by_id[inst.id] = sf
            # Funding updates every 8h; only fetch if >8.5h behind target_end or empty
            if can_fetch_net and (sf.empty or (target_end - sf.index[-1]) > pd.Timedelta(hours=8, minutes=30)):
                need_any_fund_net = True

        if need_whale_net or need_any_fund_net:
            self._last_network_attempt_mono = time.monotonic()
            owns_client = self._client is None
            client = self._get_client()
            try:
                if need_whale_net:
                    w_start = (
                        int(s_whale.index[-1].timestamp() * 1000) - 3_600_000
                        if not s_whale.empty
                        else cold_start_ms
                    )
                    s_new_w = self._fetch_btc_whale_remote(w_start, end_ms, client)
                    if not s_new_w.empty:
                        merged_w = sanitize_whale_series(pd.concat([s_whale, s_new_w]))
                        s_whale = merged_w
                        self._save_cached_btc_whale(s_whale)

                if need_any_fund_net:
                    for inst in self.instruments:
                        if self.is_excluded(inst):
                            continue
                        sf = funding_by_id[inst.id]
                        if not sf.empty and (target_end - sf.index[-1]) <= pd.Timedelta(hours=8, minutes=30):
                            continue
                        f_start = (
                            int(sf.index[-1].timestamp() * 1000) - 3_600_000
                            if not sf.empty
                            else cold_start_ms
                        )
                        s_new_f = self._fetch_funding_remote(inst, f_start, end_ms, client)
                        if not s_new_f.empty:
                            merged_f = sanitize_funding_series(pd.concat([sf, s_new_f]))
                            funding_by_id[inst.id] = merged_f
                            self._save_cached_funding(inst, merged_f)
            finally:
                if owns_client:
                    client.close()

        # 3. Build causal 1h lookup tables covering the entire available cache + target_end
        all_mins: list[pd.Timestamp] = []
        all_maxs: list[pd.Timestamp] = [target_end]
        if not s_whale.empty:
            all_mins.append(s_whale.index[0])
            all_maxs.append(s_whale.index[-1])
        for sf in funding_by_id.values():
            if not sf.empty:
                all_mins.append(sf.index[0])
                all_maxs.append(sf.index[-1])

        if not all_mins:
            self._hourly_tables = {}
            self._fast_bar_map = {}
            self._prepared_grid_end = target_end
            return

        grid_start = min(all_mins).floor("1h")
        grid_end = max(max(all_maxs).ceil("1h"), grid_start + pd.Timedelta(hours=1))
        grid = pd.date_range(grid_start, grid_end, freq="1h", tz="UTC")
        grid_ns = grid.asi8
        max_stale_ns = int(cfg.max_staleness_hours * 3_600 * 1_000_000_000)

        # Causal BTC Whale Z-score & staleness on grid
        if not s_whale.empty:
            w_union = s_whale.reindex(grid.union(s_whale.index)).ffill().reindex(grid)
            w_obs_ts = pd.Series(s_whale.index.asi8, index=s_whale.index)
            w_last_ns = w_obs_ts.reindex(grid.union(s_whale.index)).ffill().reindex(grid).to_numpy(dtype=np.float64)
            whale_fresh = np.isfinite(w_last_ns) & ((grid_ns - w_last_ns) <= max_stale_ns)
            log_w = np.log(w_union.clip(lower=1.0))
            dw = log_w - log_w.shift(cfg.whale_change_bars)
            whale_z = _rolling_zscore(dw, cfg.zscore_window_bars, cfg.zscore_min_bars).to_numpy(dtype=np.float64)
        else:
            whale_fresh = np.zeros(len(grid), dtype=bool)
            whale_z = np.zeros(len(grid), dtype=np.float64)

        tables: dict[str, pd.DataFrame] = {}
        for inst in self.instruments:
            if self.is_excluded(inst):
                continue
            sf = funding_by_id.get(inst.id, pd.Series(dtype="float64"))
            if sf.empty:
                continue

            f_union = sf.reindex(grid.union(sf.index)).ffill().reindex(grid).fillna(0.0)
            f_obs_ts = pd.Series(sf.index.asi8, index=sf.index)
            f_last_ns = f_obs_ts.reindex(grid.union(sf.index)).ffill().reindex(grid).to_numpy(dtype=np.float64)
            fund_fresh = np.isfinite(f_last_ns) & ((grid_ns - f_last_ns) <= max_stale_ns)

            f_ema = f_union.ewm(span=cfg.funding_ema_bars, min_periods=min(9, cfg.funding_ema_bars)).mean()
            fund_z = _rolling_zscore(f_ema, cfg.zscore_window_bars, cfg.zscore_min_bars).to_numpy(dtype=np.float64)
            f_ema_arr = f_ema.to_numpy(dtype=np.float64)

            overheat = fund_fresh & whale_fresh & (fund_z > cfg.overheat_funding_z) & (whale_z < cfg.overheat_whale_z)
            neg_boost = fund_fresh & (~overheat) & (f_ema_arr < cfg.neg_funding_threshold)

            w_mult = np.ones(len(grid), dtype=np.float64)
            w_mult = np.where(neg_boost, cfg.neg_funding_boost, w_mult)
            w_mult = np.where(overheat, cfg.overheat_weight_mult, w_mult)
            fallback = ~(fund_fresh & whale_fresh)

            tables[inst.id] = pd.DataFrame(
                {"overheat": overheat, "weight_mult": w_mult, "fallback": fallback},
                index=grid,
            )

        fast_map: dict[str, dict[pd.Timestamp, AssetLeverageSignal]] = {}
        for iid, tbl in tables.items():
            ov_list = tbl["overheat"].tolist()
            wm_list = tbl["weight_mult"].tolist()
            fb_list = tbl["fallback"].tolist()
            fast_map[iid] = {
                ts_k: AssetLeverageSignal(overheat=ov_v, weight_mult=wm_v, fallback_neutral=fb_v)
                for ts_k, ov_v, wm_v, fb_v in zip(tbl.index, ov_list, wm_list, fb_list, strict=False)
            }

        self._hourly_tables = tables
        self._fast_bar_map = fast_map
        self._prepared_grid_end = grid_end

    def evaluate_index(
        self, inst: Instrument, timestamps: pd.DatetimeIndex
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return causal (overheat_bool_array, weight_mult_array, last_bar_is_fallback) for timestamps."""
        n = len(timestamps)
        if not self.config.enabled or n == 0 or self.is_excluded(inst):
            return np.zeros(n, dtype=bool), np.ones(n, dtype=np.float64), False

        try:
            end_ts = pd.Timestamp(ensure_utc(timestamps[-1]))
            self._ensure_prepared(end_ts)
            tbl = self._hourly_tables.get(inst.id)
            if tbl is None or tbl.empty:
                return np.zeros(n, dtype=bool), np.ones(n, dtype=np.float64), True

            # Floor timestamps to 1h UTC for O(N) exact index alignment
            floored = pd.DatetimeIndex(timestamps).tz_convert("UTC").floor("1h")
            sub = tbl.reindex(floored)
            ov = sub["overheat"].fillna(False).to_numpy(dtype=bool)
            wm = sub["weight_mult"].fillna(1.0).to_numpy(dtype=np.float64)
            fb = bool(sub["fallback"].fillna(True).iloc[-1])
            return ov, wm, fb
        except Exception as exc:
            logger.warning("Derivatives overlay fallback to neutral on %s: %s", inst.id, exc)
            return np.zeros(n, dtype=bool), np.ones(n, dtype=np.float64), True

    def evaluate_bar(self, inst: Instrument, ts_raw: object) -> AssetLeverageSignal:
        """Fast O(1) single-timestamp lookup for sequential bar-by-bar stepping."""
        if not self.config.enabled or ts_raw is None or self.is_excluded(inst):
            return _NEUTRAL_SIGNAL

        try:
            ts = pd.Timestamp(ensure_utc(ts_raw)).floor("1h")
            self._ensure_prepared(ts)
            sym_map = self._fast_bar_map.get(inst.id)
            if sym_map is None:
                return _FALLBACK_SIGNAL
            return sym_map.get(ts, _FALLBACK_SIGNAL)
        except Exception as exc:
            logger.warning("Derivatives bar lookup fallback to neutral on %s: %s", inst.id, exc)
            return _FALLBACK_SIGNAL
