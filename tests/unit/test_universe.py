"""Unit & causality tests for dynamic universe screening, SQLite snapshots, and point-in-time backtesting."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from universal_trader.core.calendar import MarketCalendar
from universal_trader.core.config import (
    AppConfig,
    BrokerConfig,
    DataConfig,
    PortfolioConfig,
    RiskConfig,
    StrategyConfig,
    UniverseConfig,
)
from universal_trader.core.models import AssetClass, Instrument, PortfolioState, Position, Quote
from universal_trader.engine.portfolio import PortfolioAllocator, PortfolioBacktestRunner
from universal_trader.engine.universe import (
    UniverseScreener,
    compute_median_daily_dollar_volume,
    period_key_for_timestamp,
)
from universal_trader.storage.sqlite_store import SQLiteStateStore


def _inst(base: str, quote: str = "USD") -> Instrument:
    return Instrument(
        id=f"{base}/{quote}",
        asset_class=AssetClass.CRYPTO,
        base=base,
        quote_currency=quote,
        calendar="24/7",
        fractional=True,
        min_qty=0.0001,
        qty_step=0.0001,
        min_notional=10.0,
        provider_symbols={"bitfinex": f"t{base}{quote}"},
    )


def _make_ohlcv(
    start: str,
    periods: int,
    *,
    base_price: float = 100.0,
    drift: float = 0.0002,
    hourly_vol_usd: float = 5_000.0,
    freq: str = "1h",
) -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=periods, freq=freq, tz=UTC)
    steps = np.arange(periods, dtype=np.float64)
    close = base_price * np.exp(drift * steps)
    vol = np.full(periods, hourly_vol_usd, dtype=np.float64) / close
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "volume": vol,
            "adj_close": close,
        },
        index=idx,
    )


def test_universe_config_validation() -> None:
    with pytest.raises(ValueError, match="top_m_exit"):
        UniverseConfig(top_m_enter=15, top_m_exit=10)
    with pytest.raises(ValueError, match="min_adv_usd_exit"):
        UniverseConfig(min_adv_usd_enter=50_000.0, min_adv_usd_exit=80_000.0)
    with pytest.raises(ValueError, match="exit_policy"):
        UniverseConfig(exit_policy="invalid")
    with pytest.raises(ValueError, match="rebalance_cadence"):
        UniverseConfig(rebalance_cadence="daily")


def test_median_daily_dollar_volume_causality_and_spike_robustness() -> None:
    # 40 days of steady $100k/day volume, plus a massive 1-day 50x pump spike on day 15
    df = _make_ohlcv("2025-01-01", periods=40 * 24, base_price=50.0, drift=0.0, hourly_vol_usd=100_000.0 / 24.0)
    df.iloc[15 * 24 : 16 * 24, df.columns.get_loc("volume")] *= 50.0

    cutoff = pd.Timestamp("2025-01-31T23:00:00Z")
    adv_before, h_before = compute_median_daily_dollar_volume(df, window_days=30, as_of=cutoff)
    assert abs(adv_before - 100_000.0) < 1.0  # Median completely ignores the 1-day 50x spike
    assert 30.0 <= h_before <= 31.5

    # Mutate future rows strictly AFTER cutoff -> result at cutoff must be bit-for-bit identical
    df_mut = df.copy()
    df_mut.loc[df_mut.index > cutoff, "volume"] *= 1000.0
    df_mut.loc[df_mut.index > cutoff, "close"] *= 10.0
    adv_after, h_after = compute_median_daily_dollar_volume(df_mut, window_days=30, as_of=cutoff)
    assert adv_after == adv_before
    assert h_after == h_before


def test_screener_entry_exit_hysteresis_and_core_rules() -> None:
    cfg = UniverseConfig(
        enabled=True,
        top_m_enter=2,
        top_m_exit=4,
        min_adv_usd_enter=100_000.0,
        min_adv_usd_exit=50_000.0,
        max_spread_bps_enter=25.0,
        max_spread_bps_exit=50.0,
        min_history_days=180,
        core_ids=["BTC/USD", "XAUT/USD"],
    )
    screener = UniverseScreener("test_univ", cfg)
    cands = [
        _inst("BTC"),
        _inst("XAUT"),
        _inst("UST"),  # Excluded stablecoin
        _inst("ETH"),  # Rank #1 among non-core -> enters
        _inst("SOL"),  # Rank #3 -> previously in, retained by buffer (<=4) & ADV >= 50k
        _inst("XRP"),  # Rank #4 -> NOT previously in -> out_of_rank (>2)
        _inst("DOGE"),  # Rank #2 -> spread 40bps > 25bps -> illiquid for entry
        _inst("NEW"),  # Only 60d history -> insufficient_history
        _inst("DEAD"),  # Previously in, ADV dropped to $20k < $50k -> exits
    ]
    adv = {
        "BTC/USD": 10_000_000.0,
        "ETH/USD": 5_000_000.0,
        "DOGE/USD": 1_000_000.0,
        "SOL/USD": 80_000.0,  # Between exit (50k) and enter (100k)
        "XRP/USD": 75_000.0,
        "XAUT/USD": 15_000.0,  # Low volume, but CORE -> stays!
        "DEAD/USD": 20_000.0,
        "UST/USD": 50_000_000.0,
        "NEW/USD": 2_000_000.0,
    }
    hist = {i.id: (60.0 if i.base == "NEW" else 365.0) for i in cands}
    spreads = {i.id: (40.0 if i.base == "DOGE" else 10.0) for i in cands}

    snap = screener.select_universe(
        candidates=cands,
        adv_by_id=adv,
        history_days_by_id=hist,
        spread_bps_by_id=spreads,
        previous_ids={"SOL/USD", "DEAD/USD"},
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
    )

    selected = snap.instrument_id_set
    assert "BTC/USD" in selected
    assert "XAUT/USD" in selected  # Core protection
    assert "ETH/USD" in selected  # Clean, mature, rank #2 <= 2, ADV >= 100k
    assert "SOL/USD" in selected  # Retained by hysteresis buffer (rank #4 <= 4, ADV 80k >= 50k)
    assert "UST/USD" not in selected  # Stablecoin excluded
    assert "DOGE/USD" not in selected  # Spread 40bps > 25bps entry max
    assert "XRP/USD" not in selected  # Not previously in and ADV < 100k / rank > 2
    assert "NEW/USD" not in selected  # Insufficient history (60d < 180d)
    assert "DEAD/USD" not in selected  # Exited (ADV 20k < 50k)

    status_by_id = {m.instrument_id: m.status for m in snap.metrics}
    assert status_by_id["XAUT/USD"] == "core"
    assert status_by_id["ETH/USD"] == "entered"
    assert status_by_id["SOL/USD"] == "retained"
    assert status_by_id["DEAD/USD"] == "exited"
    assert status_by_id["UST/USD"] == "excluded"
    assert status_by_id["NEW/USD"] == "insufficient_history"


def test_sqlite_universe_snapshot_roundtrip(tmp_path: Path) -> None:
    store = SQLiteStateStore(tmp_path / "test_univ.db")
    cfg = UniverseConfig(enabled=True, core_ids=["BTC/USD"])
    screener = UniverseScreener("dyn_cfg", cfg)
    cands = [_inst("BTC"), _inst("ETH")]
    snap1 = screener.select_universe(
        candidates=cands,
        adv_by_id={"BTC/USD": 5_000_000.0, "ETH/USD": 2_000_000.0},
        history_days_by_id={"BTC/USD": 400.0, "ETH/USD": 400.0},
        as_of=datetime(2026, 5, 1, tzinfo=UTC),
    )
    store.save_universe_snapshot(snap1)

    loaded = store.get_universe_snapshot("dyn_cfg", "2026-05")
    assert loaded is not None
    assert loaded.period_key == "2026-05"
    assert loaded.instrument_ids == ["BTC/USD", "ETH/USD"]
    assert len(loaded.metrics) == 2

    latest = store.get_latest_universe_snapshot("dyn_cfg")
    assert latest is not None
    assert latest.period_key == "2026-05"


def test_allocator_exit_policy_close_only_vs_liquidate() -> None:
    insts = [_inst("BTC"), _inst("SOL")]
    cfg = AppConfig(
        name="exit_policy_test",
        instrument=insts[0],
        instruments=insts,
        portfolio=PortfolioConfig(
            max_weight_per_asset=0.60,
            vol_lookback_bars=48,
            vol_min_bars=12,
            warmup_bars=30,
            rebalance_band=0.05,
        ),
        data=DataConfig(provider="bitfinex", timeframe="1h", lookback_bars=120),
        strategy=StrategyConfig(
            type="ema_trend",
            trend_fast_window=10,
            trend_slow_window=25,
            trend_hysteresis_pct=0.005,
        ),
    )
    cal = MarketCalendar("24/7")
    df_btc = _make_ohlcv("2026-01-01", periods=100, base_price=100.0, drift=0.003)
    df_sol = _make_ohlcv("2026-01-01", periods=100, base_price=50.0, drift=0.004)
    candles = {"BTC/USD": df_btc, "SOL/USD": df_sol}
    ts = df_btc.index[-1].to_pydatetime()
    btc_px = float(df_btc["close"].iloc[-1])
    sol_px = float(df_sol["close"].iloc[-1])
    quotes = {
        "BTC/USD": Quote(instrument_id="BTC/USD", timestamp=ts, bid=btc_px, ask=btc_px, last=btc_px),
        "SOL/USD": Quote(instrument_id="SOL/USD", timestamp=ts, bid=sol_px, ask=sol_px, last=sol_px),
    }
    # Currently holding 20% SOL (out of universe) and 0% BTC
    pf_held = PortfolioState(
        timestamp=ts,
        quote_currency="USD",
        cash=8000.0,
        equity=10000.0,
        high_water_mark=10000.0,
        positions={"SOL/USD": Position(instrument_id="SOL/USD", quantity=2000.0 / sol_px, avg_entry_price=sol_px)},
    )

    alloc = PortfolioAllocator(cfg, cal)
    # close_only: SOL exited universe, currently held at 20% -> stays frozen at 20%, BTC utilizes full max_cap (60%)
    dec_close_only = alloc.evaluate(
        candles, pf_held, quotes, eligible_ids={"BTC/USD"}, exit_policy="close_only"
    )
    assert abs(dec_close_only.target_weights["SOL/USD"] - 0.20) < 1e-6
    assert abs(dec_close_only.target_weights["BTC/USD"] - 0.60) < 1e-6
    assert "CLOSE_ONLY" in dec_close_only.reasons["SOL/USD"]

    # close_only when NOT held -> target must be 0.0 (cannot open new position)
    pf_flat = PortfolioState(
        timestamp=ts, quote_currency="USD", cash=10000.0, equity=10000.0, high_water_mark=10000.0
    )
    dec_flat = PortfolioAllocator(cfg, cal).evaluate(
        candles, pf_flat, quotes, eligible_ids={"BTC/USD"}, exit_policy="close_only"
    )
    assert dec_flat.target_weights["SOL/USD"] == 0.0

    # liquidate: SOL exited universe, even though held -> target forced to 0.0
    dec_liq = PortfolioAllocator(cfg, cal).evaluate(
        candles, pf_held, quotes, eligible_ids={"BTC/USD"}, exit_policy="liquidate"
    )
    assert dec_liq.target_weights["SOL/USD"] == 0.0
    assert "LIQUIDATE" in dec_liq.reasons["SOL/USD"]


def test_point_in_time_dynamic_backtest_strict_causality() -> None:
    insts = [_inst("BTC"), _inst("ETH"), _inst("SOL"), _inst("XRP")]
    cfg = AppConfig(
        name="pit_causality",
        instrument=insts[0],
        instruments=insts,
        universe=UniverseConfig(
            enabled=True,
            rebalance_cadence="monthly",
            top_m_enter=2,
            top_m_exit=3,
            adv_window_days=10,
            min_adv_usd_enter=50_000.0,
            min_adv_usd_exit=25_000.0,
            min_history_days=15,
            core_ids=["BTC/USD"],
            exit_policy="close_only",
        ),
        portfolio=PortfolioConfig(
            max_weight_per_asset=0.50,
            vol_lookback_bars=48,
            vol_min_bars=12,
            top_k_active=2,
            top_k_rank_hysteresis=1.30,
            warmup_bars=48,
            rebalance_band=0.10,
        ),
        data=DataConfig(provider="bitfinex", timeframe="1h", lookback_bars=200),
        strategy=StrategyConfig(
            type="ema_trend",
            trend_fast_window=12,
            trend_slow_window=36,
            trend_hysteresis_pct=0.01,
        ),
        risk=RiskConfig(max_drawdown_pct=0.80),
        broker=BrokerConfig(type="local_paper", initial_cash=10_000.0),
    )
    # 75 days of 1h candles covering Jan, Feb, Mar
    candles = {
        "BTC/USD": _make_ohlcv("2026-01-01", periods=75 * 24, base_price=100.0, drift=0.0003, hourly_vol_usd=20_000.0),
        "ETH/USD": _make_ohlcv("2026-01-01", periods=75 * 24, base_price=50.0, drift=0.0004, hourly_vol_usd=10_000.0),
        "SOL/USD": _make_ohlcv("2026-01-01", periods=75 * 24, base_price=20.0, drift=0.0005, hourly_vol_usd=6_000.0),
        "XRP/USD": _make_ohlcv("2026-01-01", periods=75 * 24, base_price=1.0, drift=0.0001, hourly_vol_usd=1_000.0),
    }

    cal = MarketCalendar("24/7")
    start_dt = datetime(2026, 1, 20, tzinfo=UTC)
    mid_dt = datetime(2026, 3, 2, tzinfo=UTC)

    res_base = PortfolioBacktestRunner(config=cfg, calendar=cal).run(
        candles, start=start_dt, end=mid_dt
    )
    assert len(res_base.universe_history) == 3  # 2026-01, 2026-02, 2026-03
    assert [s.period_key for s in res_base.universe_history] == ["2026-01", "2026-02", "2026-03"]

    # Mutate all data strictly AFTER mid_dt and re-run up to mid_dt -> must be bit-for-bit identical
    candles_mut = {k: v.copy() for k, v in candles.items()}
    cutoff = pd.Timestamp(mid_dt)
    for df in candles_mut.values():
        df.loc[df.index > cutoff, "close"] *= 5.0
        df.loc[df.index > cutoff, "volume"] *= 100.0

    res_mut = PortfolioBacktestRunner(config=cfg, calendar=cal).run(
        candles_mut, start=start_dt, end=mid_dt
    )
    assert [s.instrument_ids for s in res_mut.universe_history] == [
        s.instrument_ids for s in res_base.universe_history
    ]
    pd.testing.assert_series_equal(res_base.equity_df["equity"], res_mut.equity_df["equity"])


def test_period_key_for_timestamp() -> None:
    dt = datetime(2026, 12, 22, 15, 0, tzinfo=UTC)
    assert period_key_for_timestamp(dt, "monthly") == "2026-12"
    assert period_key_for_timestamp(dt, "weekly") == "2026-W52"
    assert period_key_for_timestamp(dt, "quarterly") == "2026-Q4"
    assert period_key_for_timestamp(dt, "semi_annual") == "2026-H2"
    assert period_key_for_timestamp(dt, "annual") == "2026"
