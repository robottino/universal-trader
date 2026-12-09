"""Unit tests for multi-asset portfolio config, allocator, Bitfinex adapters, and metrics."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from universal_trader import load_builtin_plugins
from universal_trader.brokers.bitfinex import BitfinexBroker
from universal_trader.core.calendar import MarketCalendar
from universal_trader.core.config import (
    AppConfig,
    DataConfig,
    PortfolioConfig,
    RiskConfig,
    StrategyConfig,
    load_config,
)
from universal_trader.core.models import (
    AssetClass,
    FillResult,
    Instrument,
    OrderSide,
    OrderStatus,
    PortfolioState,
    Quote,
)
from universal_trader.data.bitfinex import BitfinexDataProvider
from universal_trader.engine.metrics import compute_round_trip_pnls
from universal_trader.engine.portfolio import PortfolioAllocator


def _make_instruments() -> list[Instrument]:
    return [
        Instrument(
            id="BTC/USD",
            asset_class=AssetClass.CRYPTO,
            base="BTC",
            quote_currency="USD",
            provider_symbols={
                "bitfinex": "tBTCUSD",
                "bitfinex_paper": "tTESTBTC:TESTUSD",
            },
        ),
        Instrument(
            id="ETH/USD",
            asset_class=AssetClass.CRYPTO,
            base="ETH",
            quote_currency="USD",
            provider_symbols={
                "bitfinex": "tETHUSD",
                "bitfinex_paper": "tTESTETH:TESTUSD",
            },
        ),
        Instrument(
            id="XAUT/USD",
            asset_class=AssetClass.CRYPTO,
            base="XAUT",
            quote_currency="USD",
            provider_symbols={
                "bitfinex": "tXAUT:USD",
                "bitfinex_paper": "tTESTXAUT:TESTUSD",
            },
        ),
    ]


def test_portfolio_config_validation_and_production_yaml() -> None:
    # Production Option 2 YAML must validate cleanly
    cfg_path = Path(__file__).resolve().parents[2] / "configs" / "bitfinex_portfolio_btc_eth_gold.yaml"
    cfg = load_config(cfg_path)
    assert cfg.is_portfolio is True
    assert [i.id for i in cfg.instruments] == ["BTC/USD", "ETH/USD", "XAUT/USD"]
    assert cfg.instrument.id == "BTC/USD"
    assert cfg.benchmark_instrument.id == "BTC/USD"
    assert cfg.portfolio.allocation_method == "inverse_volatility"
    assert cfg.portfolio.max_weight_per_asset == pytest.approx(0.60)
    assert cfg.risk.fee_model.pct == pytest.approx(0.0)
    assert cfg.strategy.trend_fast_window == 240
    assert cfg.strategy.trend_slow_window == 720
    assert cfg.strategy.macro_ema_window == 4800

    # 5-asset (+XMR+SOL) production YAML must also validate cleanly
    cfg_5_path = (
        Path(__file__).resolve().parents[2]
        / "configs"
        / "bitfinex_portfolio_btc_eth_gold_xmr_sol.yaml"
    )
    cfg_5 = load_config(cfg_5_path)
    assert cfg_5.is_portfolio is True
    assert [i.id for i in cfg_5.instruments] == [
        "BTC/USD",
        "ETH/USD",
        "XAUT/USD",
        "XMR/USD",
        "SOL/USD",
    ]
    assert cfg_5.portfolio.max_weight_per_asset == pytest.approx(0.50)
    assert cfg_5.portfolio.vol_lookback_bars == 336
    assert cfg_5.portfolio.xsmom_power == pytest.approx(0.25)
    assert cfg_5.portfolio.top_k_active is None
    assert cfg_5.portfolio.derivatives_overlay.enabled is True
    assert cfg_5.portfolio.derivatives_overlay.overheat_funding_z == pytest.approx(1.5)
    assert cfg_5.portfolio.derivatives_overlay.overheat_whale_z == pytest.approx(-0.5)
    assert cfg_5.portfolio.rebalance_band == pytest.approx(0.15)
    assert cfg_5.strategy.trend_fast_window == 288
    assert cfg_5.strategy.trend_slow_window == 864
    assert cfg_5.strategy.trend_hysteresis_pct == pytest.approx(0.017)
    assert cfg_5.strategy.macro_ema_window == 4320
    assert cfg_5.strategy.macro_hysteresis_pct == pytest.approx(0.035)
    assert cfg_5.strategy.chandelier_atr_mult == pytest.approx(6.0)
    assert cfg_5.strategy.chandelier_overext_pct == pytest.approx(0.25)
    assert cfg_5.data.provider == "bitfinex"
    prov = BitfinexDataProvider()
    assert [prov._public_symbol(i) for i in cfg_5.instruments] == [
        "tBTCUSD",
        "tETHUSD",
        "tXAUT:USD",
        "tXMRUSD",
        "tSOLUSD",
    ]

    # Duplicate instrument IDs must fail
    insts = _make_instruments()
    with pytest.raises(ValueError, match="Duplicate instrument IDs"):
        AppConfig(name="dup_test", instrument=insts[0], instruments=[insts[0], insts[0]])

    # Mixed quote currencies must fail
    eur_btc = Instrument(id="BTC/EUR", asset_class=AssetClass.CRYPTO, base="BTC", quote_currency="EUR")
    with pytest.raises(ValueError, match="share one quote_currency"):
        AppConfig(name="mixed_ccy", instrument=insts[0], instruments=[insts[0], eur_btc])

    # Unknown benchmark_instrument_id must fail
    with pytest.raises(ValueError, match="benchmark_instrument_id"):
        AppConfig(
            name="bad_bench",
            instrument=insts[0],
            instruments=insts,
            portfolio=PortfolioConfig(benchmark_instrument_id="SOL/USD"),
        )


def test_bitfinex_broker_symbols_monotonic_nonce_and_multi_portfolio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    insts = _make_instruments()
    paper_broker = BitfinexBroker(api_key="k", api_secret="s", paper=True)
    live_broker = BitfinexBroker(api_key="k", api_secret="s", paper=False)

    assert paper_broker._exchange_symbol(insts[0]) == "tTESTBTC:TESTUSD"
    assert paper_broker._exchange_symbol(insts[1]) == "tTESTETH:TESTUSD"
    assert paper_broker._exchange_symbol(insts[2]) == "tTESTXAUT:TESTUSD"

    assert live_broker._exchange_symbol(insts[0]) == "tBTCUSD"
    assert live_broker._exchange_symbol(insts[1]) == "tETHUSD"
    assert live_broker._exchange_symbol(insts[2]) == "tXAUT:USD"

    # Consecutive auth headers MUST have strictly increasing nonces
    n1 = int(live_broker._auth_headers("v2/auth/r/wallets", "{}")["bfx-nonce"])
    n2 = int(live_broker._auth_headers("v2/auth/r/wallets", "{}")["bfx-nonce"])
    n3 = int(live_broker._auth_headers("v2/auth/r/wallets", "{}")["bfx-nonce"])
    assert n1 < n2 < n3

    # Multi-asset wallet aggregation across BTC + ETH + XAUT + USD cash
    monkeypatch.setattr(
        paper_broker,
        "_fetch_exchange_wallets",
        lambda: {"TESTUSD": 2000.0, "TESTBTC": 0.1, "TESTETH": 2.0, "TESTXAUT": 1.0},
    )
    now = datetime(2026, 6, 1, tzinfo=UTC)
    quotes = {
        "BTC/USD": Quote(instrument_id="BTC/USD", timestamp=now, bid=59990, ask=60010, last=60000),
        "ETH/USD": Quote(instrument_id="ETH/USD", timestamp=now, bid=1999, ask=2001, last=2000),
        "XAUT/USD": Quote(instrument_id="XAUT/USD", timestamp=now, bid=3599, ask=3601, last=3600),
    }
    pf = paper_broker.get_multi_portfolio(insts, quotes=quotes)
    assert pf.cash == pytest.approx(2000.0)
    # 2000 + 0.1*60000 (6000) + 2*2000 (4000) + 1*3600 (3600) = 15600
    assert pf.equity == pytest.approx(15600.0)
    assert set(pf.positions.keys()) == {"BTC/USD", "ETH/USD", "XAUT/USD"}


def test_bitfinex_data_provider_candle_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    load_builtin_plugins()
    prov = BitfinexDataProvider()
    inst = _make_instruments()[2]  # XAUT/USD -> tXAUT:USD
    assert prov._public_symbol(inst) == "tXAUT:USD"

    # Bitfinex wire format: [MTS, OPEN, CLOSE, HIGH, LOW, VOLUME]
    t0 = int(datetime(2026, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    t1 = int(datetime(2026, 1, 1, 1, 0, tzinfo=UTC).timestamp() * 1000)

    def _fake_req(tf_code: str, symbol: str, params: dict[str, int]) -> list[list[Any]]:
        assert tf_code == "1h"
        assert symbol == "tXAUT:USD"
        return [
            [t0, 3000.0, 3010.0, 3020.0, 2995.0, 12.5],
            [t1, 3010.0, 3005.0, 3015.0, 3001.0, 8.2],
        ]

    monkeypatch.setattr(prov, "_request_candles", _fake_req)
    df = prov.fetch_ohlcv(
        inst,
        "1h",
        start=datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
        end=datetime(2026, 1, 1, 2, 0, tzinfo=UTC),
    )
    assert len(df) == 2
    assert float(df["open"].iloc[0]) == pytest.approx(3000.0)
    assert float(df["high"].iloc[0]) == pytest.approx(3020.0)
    assert float(df["low"].iloc[0]) == pytest.approx(2995.0)
    assert float(df["close"].iloc[0]) == pytest.approx(3010.0)
    assert float(df["volume"].iloc[0]) == pytest.approx(12.5)


def test_portfolio_allocator_inv_vol_weighting_and_cap() -> None:
    insts = _make_instruments()
    cfg = AppConfig(
        name="alloc_unit",
        instrument=insts[0],
        instruments=insts,
        data=DataConfig(provider="local", timeframe="1h"),
        strategy=StrategyConfig(
            type="ema_trend",
            trend_fast_window=10,
            trend_slow_window=30,
            trend_hysteresis_pct=0.01,
            macro_ema_window=60,
            macro_hysteresis_pct=0.01,
        ),
        portfolio=PortfolioConfig(
            allocation_method="inverse_volatility",
            max_weight_per_asset=0.60,
            max_total_exposure=0.98,
            vol_lookback_bars=30,
            vol_min_bars=10,
            vol_floor=0.10,
            rebalance_band=0.12,
            warmup_bars=40,
        ),
        risk=RiskConfig(max_exposure_pct=0.98),
    )
    cal = MarketCalendar("24/7")
    allocator = PortfolioAllocator(cfg, cal)

    n = 120
    idx = pd.date_range(datetime(2026, 1, 1, tzinfo=UTC), periods=n, freq="1h", tz=UTC)
    alt = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)

    # All 3 deterministically uptrending with distinct volatilities (Gold << BTC < ETH) -> Gold hits 60% cap!
    def _df(drift: float, osc_amp: float) -> pd.DataFrame:
        rets = drift + osc_amp * alt
        close = 100.0 * np.exp(np.cumsum(rets))
        return pd.DataFrame(
            {"open": close, "high": close * 1.001, "low": close * 0.999, "close": close, "volume": 100.0},
            index=idx,
        )

    candles = {
        "BTC/USD": _df(0.005, 0.015),
        "ETH/USD": _df(0.005, 0.025),
        "XAUT/USD": _df(0.003, 0.002),  # very low volatility gold uptrend
    }
    quotes = {
        k: Quote(
            instrument_id=k,
            timestamp=idx[-1].to_pydatetime(),
            bid=float(df["close"].iloc[-1]),
            ask=float(df["close"].iloc[-1]),
            last=float(df["close"].iloc[-1]),
        )
        for k, df in candles.items()
    }
    pf = PortfolioState(
        timestamp=idx[-1].to_pydatetime(),
        quote_currency="USD",
        cash=10000.0,
        positions={},
        equity=10000.0,
        high_water_mark=10000.0,
    )

    decision = allocator.evaluate(candles, pf, quotes)
    assert all(decision.active_signals.values())
    assert decision.realized_vols["XAUT/USD"] < decision.realized_vols["BTC/USD"]
    # Low-vol gold gets capped at 60%, and BTC gets more weight than higher-vol ETH
    assert decision.target_weights["XAUT/USD"] == pytest.approx(0.60)
    assert decision.target_weights["BTC/USD"] > decision.target_weights["ETH/USD"]
    assert sum(decision.target_weights.values()) <= 0.98 + 1e-9
    assert decision.rebalance_triggered is True


def test_compute_round_trip_pnls_tracks_multiple_instruments_independently() -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    fills = [
        FillResult(
            order_id="1", instrument_id="BTC/USD", timestamp=ts, side=OrderSide.BUY,
            quantity=1.0, fill_price=100.0, notional=100.0, fee=0.0, status=OrderStatus.FILLED,
        ),
        FillResult(
            order_id="2", instrument_id="XAUT/USD", timestamp=ts, side=OrderSide.BUY,
            quantity=2.0, fill_price=50.0, notional=100.0, fee=0.0, status=OrderStatus.FILLED,
        ),
        FillResult(
            order_id="3", instrument_id="BTC/USD", timestamp=ts, side=OrderSide.SELL,
            quantity=1.0, fill_price=120.0, notional=120.0, fee=0.0, status=OrderStatus.FILLED,
        ),
        FillResult(
            order_id="4", instrument_id="XAUT/USD", timestamp=ts, side=OrderSide.SELL,
            quantity=2.0, fill_price=45.0, notional=90.0, fee=0.0, status=OrderStatus.FILLED,
        ),
    ]
    pnls = compute_round_trip_pnls(fills)
    assert pnls == pytest.approx([20.0, -10.0])


def test_telegram_notifier_event_filtering_html_escape_and_cli_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import httpx
    from typer.testing import CliRunner

    from universal_trader.cli.app import app
    from universal_trader.core.models import PortfolioStepOutcome
    from universal_trader.reporting.telegram import TelegramNotifier

    insts = _make_instruments()
    tpl_dir = Path(__file__).resolve().parents[2] / "configs" / "templates"
    tpl_path = tpl_dir / "telegram_portfolio.html.j2"
    daily_tpl_path = tpl_dir / "telegram_daily.html.j2"
    notifier = TelegramNotifier(
        bot_token="123456:fake-token",
        chat_id="99999",
        enabled=True,
        notify_on="events",
        daily_summary_hour_utc=8,
        template_path=tpl_path,
        daily_template_path=daily_tpl_path,
    )

    # 1. Quiet HOLD (even if rebalance_triggered without fills/rejections) at non-heartbeat hour -> suppressed
    quiet_14 = PortfolioStepOutcome(
        config_name="bitfinex_portfolio_btc_eth_gold",
        timeframe="1h",
        candle_timestamp=datetime(2026, 6, 1, 14, 0, tzinfo=UTC),
        active_signals={"BTC/USD": False, "ETH/USD": False, "XAUT/USD": True},
        realized_vols={"BTC/USD": 0.5, "ETH/USD": 0.7, "XAUT/USD": 0.15},
        target_weights={"BTC/USD": 0.0, "ETH/USD": 0.0, "XAUT/USD": 0.60},
        current_weights_before={"BTC/USD": 0.0, "ETH/USD": 0.0, "XAUT/USD": 0.60},
        current_weights_after={"BTC/USD": 0.0, "ETH/USD": 0.0, "XAUT/USD": 0.60},
        rebalance_triggered=True,
    )
    assert notifier.should_notify_portfolio_step(quiet_14) is False

    # 1b. Actual executed fill -> notified immediately
    with_fill = quiet_14.model_copy(
        update={
            "fills": [
                FillResult(
                    order_id="f1",
                    instrument_id="XAUT/USD",
                    timestamp=datetime(2026, 6, 1, 14, 0, tzinfo=UTC),
                    side=OrderSide.BUY,
                    quantity=1.0,
                    fill_price=3600.0,
                    notional=3600.0,
                    fee=0.0,
                    status=OrderStatus.FILLED,
                )
            ]
        }
    )
    assert notifier.should_notify_portfolio_event(with_fill) is True

    # 2. Quiet HOLD at daily heartbeat hour (08:00 UTC) -> triggers dedicated daily template
    quiet_08 = quiet_14.model_copy(update={"candle_timestamp": datetime(2026, 6, 1, 8, 0, tzinfo=UTC)})
    assert notifier.should_notify_portfolio_event(quiet_08) is False
    assert notifier.should_notify_portfolio_daily(quiet_08) is True
    msg_daily = notifier.format_daily_summary_message(
        quiet_08,
        insts,
        daily_stats={"start_equity": 9500.0, "fills": []},
    )
    assert "Riepilogo Giornaliero" in msg_daily
    assert "Inizio giornata" in msg_daily
    assert "Fine giornata" in msg_daily
    assert "Non allocato (Cash)" in msg_daily
    assert "Nessuna operazione eseguita" in msg_daily

    # 3. Error event -> sent immediately, HTML safely escaped via Jinja2 autoescape
    err_outcome = quiet_14.model_copy(update={"error": "API <timeout> & retry_failed"})
    assert notifier.should_notify_portfolio_event(err_outcome) is True
    msg_err = notifier.format_portfolio_step_message(err_outcome, insts)
    assert "[ERROR]" in msg_err
    assert "&lt;timeout&gt; &amp; retry_failed" in msg_err

    # 4. Missing template files MUST fail fast with FileNotFoundError (zero fallback!)
    bad_notifier = TelegramNotifier(
        bot_token="123456:fake-token",
        chat_id="99999",
        enabled=True,
        template_path=tmp_path / "does_not_exist.html.j2",
        daily_template_path=tmp_path / "daily_missing.html.j2",
    )
    with pytest.raises(FileNotFoundError, match="Telegram template file not found"):
        bad_notifier.format_portfolio_step_message(quiet_08, insts)
    with pytest.raises(FileNotFoundError, match="Telegram template file not found"):
        bad_notifier.format_daily_summary_message(quiet_08, insts)

    # 5. CLI `utrader test-telegram` renders external template and posts HTML message cleanly
    captured: dict[str, Any] = {}

    class _FakeResp:
        status_code = 200
        text = '{"ok": true}'

    def _fake_post(self: httpx.Client, url: str, **kwargs: Any) -> _FakeResp:
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return _FakeResp()

    monkeypatch.setattr(httpx.Client, "post", _fake_post)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:fake-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "99999")

    runner = CliRunner()
    res = runner.invoke(app, ["test-telegram", "--scenario", "trade"])
    assert res.exit_code == 0, res.output
    assert "Telegram test sent successfully" in res.output
    assert captured["json"]["parse_mode"] == "HTML"
    assert captured["json"]["chat_id"] == "99999"
    assert "[TRADE]" in captured["json"]["text"]

    # 6. CLI `--dry-run` for daily and daily_empty renders dedicated daily summary template
    res_dry = runner.invoke(app, ["test-telegram", "--scenario", "daily", "--dry-run"])
    assert res_dry.exit_code == 0, res_dry.output
    assert "Riepilogo Giornaliero" in res_dry.output
    assert "Operazioni della giornata (2)" in res_dry.output

    res_empty = runner.invoke(app, ["test-telegram", "--scenario", "daily_empty", "--dry-run"])
    assert res_empty.exit_code == 0, res_empty.output
    assert "Nessuna operazione eseguita" in res_empty.output


def test_bitfinex_paper_fallback_for_unsupported_sandbox_symbol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bitfinex Paper lacks tTESTXMR:TESTUSD; quotes must fall back to tXMRUSD and paper orders must not crash."""
    import httpx

    from universal_trader.core.models import ApprovedOrder

    xmr = Instrument(
        id="XMR/USD",
        asset_class=AssetClass.CRYPTO,
        base="XMR",
        quote_currency="USD",
        provider_symbols={"bitfinex": "tXMRUSD"},
    )
    sol = Instrument(
        id="SOL/USD",
        asset_class=AssetClass.CRYPTO,
        base="SOL",
        quote_currency="USD",
        provider_symbols={"bitfinex": "tSOLUSD", "bitfinex_paper": "tTESTSOL:TESTUSD"},
    )
    broker = BitfinexBroker(api_key="paper-k", api_secret="paper-s", paper=True)

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text or str(payload)

        def json(self) -> Any:
            return self._payload

    calls: list[str] = []

    def _fake_get(self: httpx.Client, url: str, **kwargs: Any) -> _FakeResp:
        params = kwargs.get("params") or {}
        calls.append(f"{url}?{params.get('symbols', '')}")
        if url.endswith("/v2/tickers"):
            # Batch returns tTESTSOL:TESTUSD (plus tXMRUSD once cached as unsupported paper sym)
            rows = [["tTESTSOL:TESTUSD", 73.4, 10.0, 73.5, 10.0, 0.5, 0.007, 73.45, 1000.0, 75.0, 71.0]]
            if "tXMRUSD" in str(params.get("symbols", "")):
                rows.append(["tXMRUSD", 441.0, 5.0, 442.0, 5.0, 2.0, 0.004, 441.5, 500.0, 450.0, 435.0])
            return _FakeResp(200, rows)
        if url.endswith("/v2/ticker/tTESTXMR:TESTUSD"):
            return _FakeResp(500, ["error", 10020, "symbol: invalid"], '["error",10020,"symbol: invalid"]')
        if url.endswith("/v2/ticker/tXMRUSD"):
            return _FakeResp(200, [441.0, 5.0, 442.0, 5.0, 2.0, 0.004, 441.5, 500.0, 450.0, 435.0])
        raise AssertionError(f"Unexpected GET {url}")

    def _fake_post(self: httpx.Client, url: str, **kwargs: Any) -> _FakeResp:
        return _FakeResp(500, ["error", 10020, "symbol: invalid"], '["error",10020,"symbol: invalid"]')

    monkeypatch.setattr(httpx.Client, "get", _fake_get)
    monkeypatch.setattr(httpx.Client, "post", _fake_post)

    # First get_quotes detects tTESTXMR:TESTUSD is unsupported and falls back to tXMRUSD
    quotes_1 = broker.get_quotes([sol, xmr])
    assert quotes_1["SOL/USD"].last == pytest.approx(73.45)
    assert quotes_1["XMR/USD"].last == pytest.approx(441.5)
    assert "tTESTXMR:TESTUSD" in broker._unsupported_paper_symbols

    # Second get_quotes queries tXMRUSD directly in the single batch call (zero extra HTTP calls!)
    calls.clear()
    quotes_2 = broker.get_quotes([sol, xmr])
    assert len(calls) == 1
    assert "tXMRUSD" in calls[0]
    assert quotes_2["XMR/USD"].last == pytest.approx(441.5)

    # Paper submit_order on unsupported tTESTXMR:TESTUSD returns REJECTED cleanly without crashing
    order = ApprovedOrder(
        instrument_id="XMR/USD",
        timestamp=datetime(2026, 11, 27, tzinfo=UTC),
        side=OrderSide.BUY,
        quantity=1.0,
        estimated_price=442.0,
        estimated_notional=442.0,
        estimated_fee=0.0,
        estimated_slippage=0.22,
        target_weight=0.25,
        reason="Test paper order",
    )
    fill = broker.submit_order(order, xmr)
    assert fill.status == OrderStatus.REJECTED
    assert fill.quantity == pytest.approx(0.0)


def test_xsmom_and_chandelier_cold_start_vs_incremental_and_behavior() -> None:
    load_builtin_plugins()
    insts = _make_instruments()[:2]  # BTC/USD, ETH/USD
    cfg = AppConfig(
        name="test_xsmom_chandelier",
        instrument=insts[0],
        instruments=insts,
        portfolio=PortfolioConfig(
            allocation_method="inverse_volatility",
            max_weight_per_asset=0.70,
            max_total_exposure=0.98,
            vol_lookback_bars=48,
            vol_min_bars=12,
            vol_floor=0.10,
            xsmom_power=0.25,
            warmup_bars=40,
        ),
        data=DataConfig(provider="bitfinex", timeframe="1h"),
        strategy=StrategyConfig(
            type="ema_trend",
            trend_fast_window=12,
            trend_slow_window=36,
            trend_hysteresis_pct=0.01,
            chandelier_atr_mult=2.0,
            chandelier_overext_pct=0.20,
            chandelier_window_bars=48,
            chandelier_tr_bars=6,
        ),
        risk=RiskConfig(max_exposure_pct=0.98),
    )
    cal = MarketCalendar("24/7")
    idx = pd.date_range("2026-01-01", periods=140, freq="1h", tz="UTC")

    # BTC: parabolic surge (+80%) followed by sharp 3-bar vertical drop (staying above EMA_slow), then new high breakout
    btc_c = np.concatenate(
        [
            np.linspace(100.0, 115.0, 70),
            np.linspace(116.0, 185.0, 30),  # parabolic extension > +20% above slow EMA (~142)
            np.array([175.0, 162.0, 158.0, 158.0, 159.0, 160.0, 161.0, 162.0, 163.0, 164.0]),  # vertical drop while still > EMA_slow
            np.linspace(166.0, 200.0, 30),  # fresh high breakout (>186.1) clears latch
        ]
    )
    # ETH: steady gentler uptrend with similar percentage volatility
    eth_c = np.linspace(100.0, 135.0, 140) * (1.0 + 0.004 * np.sin(np.arange(140)))

    def _df(c: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "open": c * 0.998,
                "high": c * 1.006,
                "low": c * 0.994,
                "close": c,
                "volume": np.full_like(c, 100.0),
            },
            index=idx,
        )

    full_candles = {"BTC/USD": _df(btc_c), "ETH/USD": _df(eth_c)}
    pf = PortfolioState(
        timestamp=idx[0].to_pydatetime(),
        cash=10000.0,
        equity=10000.0,
        quote_currency="USD",
        high_water_mark=10000.0,
    )

    alloc_inc = PortfolioAllocator(cfg, cal)
    saw_parabolic_boost = False
    saw_chandelier_stop = False
    saw_reentry = False

    for k in range(45, len(idx)):
        ts = idx[k].to_pydatetime()
        slices = {s: df.iloc[: k + 1] for s, df in full_candles.items()}
        quotes = {
            s: Quote(
                instrument_id=s,
                timestamp=ts,
                bid=float(slices[s]["close"].iloc[-1]),
                ask=float(slices[s]["close"].iloc[-1]),
                last=float(slices[s]["close"].iloc[-1]),
            )
            for s in slices
        }
        dec_inc = alloc_inc.evaluate(slices, pf, quotes)

        # Verify bit-for-bit cold-start equivalence on sample steps
        if k in (60, 99, 112, 139):
            alloc_cold = PortfolioAllocator(cfg, cal)
            dec_cold = alloc_cold.evaluate(slices, pf, quotes)
            assert dec_inc.active_signals == dec_cold.active_signals
            for s in insts:
                assert dec_inc.realized_vols[s.id] == pytest.approx(dec_cold.realized_vols[s.id])
                assert dec_inc.target_weights[s.id] == pytest.approx(dec_cold.target_weights[s.id])

        if k == 99 and dec_inc.active_signals["BTC/USD"] and dec_inc.active_signals["ETH/USD"]:
            saw_parabolic_boost = True
        if "CHANDELIER_STOP" in dec_inc.reasons["BTC/USD"]:
            assert dec_inc.active_signals["BTC/USD"] is False
            saw_chandelier_stop = True
        if saw_chandelier_stop and k > 115 and dec_inc.active_signals["BTC/USD"]:
            saw_reentry = True

    assert saw_parabolic_boost is True
    assert saw_chandelier_stop is True
    assert saw_reentry is True


def test_derivatives_overlay_sanity_failover_staleness_and_graceful_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from universal_trader.core.config import DerivativesOverlayConfig
    from universal_trader.data.derivatives import (
        DerivativesSignalProvider,
        sanitize_funding_series,
        sanitize_whale_series,
    )

    load_builtin_plugins()
    insts = _make_instruments()  # BTC/USD, ETH/USD, XAUT/USD

    # 1. Sanity filters discard zero/negative/NaN and >50% 1h whale glitches + >5%/8h funding spikes
    t_idx = pd.date_range("2026-01-01", periods=5, freq="1h", tz="UTC")
    raw_whale = pd.Series([40000.0, 0.0, 95000.0, 40500.0, float("nan")], index=t_idx)
    clean_w = sanitize_whale_series(raw_whale)
    assert list(clean_w.values) == pytest.approx([40000.0, 40500.0])

    raw_fund = pd.Series([0.0001, 0.12, -0.0002, float("inf"), 0.0003], index=t_idx)
    clean_f = sanitize_funding_series(raw_fund)
    assert list(clean_f.values) == pytest.approx([0.0001, -0.0002, 0.0003])

    # 2. Venue failover: Binance 451 geo-block -> automatically succeeds via Bybit V5 fallback
    class _MockResp:
        def __init__(self, status_code: int, payload: Any) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> Any:
            return self._payload

    def _mock_failover_get(self: httpx.Client, url: str, **kwargs: Any) -> _MockResp:
        if "fapi.binance.com" in url:
            return _MockResp(451, {"msg": "Service unavailable from restricted location"})
        if "api.bybit.com" in url:
            return _MockResp(
                200,
                {
                    "result": {
                        "list": [
                            {"fundingRateTimestamp": "1767225600000", "fundingRate": "0.00025"},
                            {"fundingRateTimestamp": "1767254400000", "fundingRate": "0.00030"},
                        ]
                    }
                },
            )
        return _MockResp(500, [])

    monkeypatch.setattr(httpx.Client, "get", _mock_failover_get)
    ov_cfg = DerivativesOverlayConfig(enabled=True, cache_dir=str(tmp_path / "c1"), allow_network=True)
    prov = DerivativesSignalProvider(ov_cfg, insts)
    with httpx.Client() as client:
        s_f = prov._fetch_funding_remote(insts[0], 1767220000000, 1767260000000, client)
    assert len(s_f) == 2
    assert float(s_f.iloc[-1]) == pytest.approx(0.00030)

    # 3. Total network outage + empty cache -> graceful neutral fallback (identical to disabled overlay)
    def _mock_total_outage(self: httpx.Client, url: str, **kwargs: Any) -> _MockResp:
        raise httpx.ConnectError("Total network outage")

    monkeypatch.setattr(httpx.Client, "get", _mock_total_outage)
    idx = pd.date_range("2026-02-01", periods=80, freq="1h", tz="UTC")
    candles = {
        i.id: pd.DataFrame(
            {
                "open": np.linspace(100.0, 130.0, 80),
                "high": np.linspace(101.0, 131.0, 80),
                "low": np.linspace(99.0, 129.0, 80),
                "close": np.linspace(100.0, 130.0, 80),
                "volume": np.full(80, 50.0),
            },
            index=idx,
        )
        for i in insts
    }
    pf = PortfolioState(
        timestamp=idx[-1].to_pydatetime(),
        cash=10000.0,
        equity=10000.0,
        quote_currency="USD",
        high_water_mark=10000.0,
    )
    quotes = {
        i.id: Quote(instrument_id=i.id, timestamp=idx[-1].to_pydatetime(), bid=130.0, ask=130.0, last=130.0)
        for i in insts
    }

    cfg_on = AppConfig(
        name="test_graceful_on",
        instrument=insts[0],
        instruments=insts,
        portfolio=PortfolioConfig(
            vol_lookback_bars=36,
            vol_min_bars=12,
            warmup_bars=40,
            xsmom_power=0.25,
            derivatives_overlay=DerivativesOverlayConfig(
                enabled=True, cache_dir=str(tmp_path / "empty_cache"), allow_network=True
            ),
        ),
        data=DataConfig(provider="bitfinex", timeframe="1h"),
        strategy=StrategyConfig(type="ema_trend", trend_fast_window=10, trend_slow_window=30),
        risk=RiskConfig(max_exposure_pct=0.98),
    )
    cfg_off = cfg_on.model_copy(
        update={
            "portfolio": cfg_on.portfolio.model_copy(
                update={"derivatives_overlay": DerivativesOverlayConfig(enabled=False)}
            )
        }
    )
    cal = MarketCalendar("24/7")
    dec_on = PortfolioAllocator(cfg_on, cal).evaluate(candles, pf, quotes)
    dec_off = PortfolioAllocator(cfg_off, cal).evaluate(candles, pf, quotes)

    assert dec_on.active_signals == dec_off.active_signals
    for i in insts:
        assert dec_on.target_weights[i.id] == pytest.approx(dec_off.target_weights[i.id])
    assert "LEV_FALLBACK" in dec_on.reasons["BTC/USD"]
    assert "LEV_FALLBACK" not in dec_on.reasons["XAUT/USD"]  # Gold is excluded!


def test_derivatives_overlay_d3_signals_and_incremental_equivalence(tmp_path: Path) -> None:
    from universal_trader.core.config import DerivativesOverlayConfig

    load_builtin_plugins()
    insts = _make_instruments()  # BTC/USD, ETH/USD, XAUT/USD
    cache_dir = tmp_path / "deriv_cache"
    cache_dir.mkdir(parents=True)

    # Create 120 hours of synthetic history:
    # - BTC funding spikes high in final 24h while BTC whale longs drop sharply -> LEV_OVERHEAT
    # - ETH funding goes negative in final 24h -> NEG_FUND_BOOST
    idx = pd.date_range("2026-03-01", periods=120, freq="1h", tz="UTC")
    btc_f = np.concatenate([np.full(96, 0.0001), np.full(24, 0.0012)])
    eth_f = np.concatenate([np.full(96, 0.0001), np.full(24, -0.0003)])
    whale_l = np.concatenate([np.linspace(45000.0, 45200.0, 96), np.linspace(45000.0, 38000.0, 24)])

    pd.DataFrame({"timestamp": idx, "funding_rate": btc_f}).to_parquet(
        cache_dir / "funding_BTC_USD.parquet", index=False
    )
    pd.DataFrame({"timestamp": idx, "funding_rate": eth_f}).to_parquet(
        cache_dir / "funding_ETH_USD.parquet", index=False
    )
    pd.DataFrame({"timestamp": idx, "long_pos": whale_l}).to_parquet(
        cache_dir / "bfx_margin_BTC_USD.parquet", index=False
    )

    cfg = AppConfig(
        name="test_d3_equivalence",
        instrument=insts[0],
        instruments=insts,
        portfolio=PortfolioConfig(
            max_weight_per_asset=0.60,
            max_total_exposure=0.98,
            vol_lookback_bars=36,
            vol_min_bars=12,
            warmup_bars=40,
            xsmom_power=0.25,
            derivatives_overlay=DerivativesOverlayConfig(
                enabled=True,
                funding_ema_bars=6,
                zscore_window_bars=60,
                zscore_min_bars=24,
                whale_change_bars=12,
                overheat_funding_z=1.2,
                overheat_whale_z=-0.5,
                overheat_weight_mult=0.50,
                overheat_chandelier_mult=2.5,
                overheat_chandelier_overext_pct=0.10,
                neg_funding_threshold=-0.00005,
                neg_funding_boost=1.30,
                max_staleness_hours=18.0,
                cache_dir=str(cache_dir),
                allow_network=False,
            ),
        ),
        data=DataConfig(provider="bitfinex", timeframe="1h"),
        strategy=StrategyConfig(
            type="ema_trend",
            trend_fast_window=10,
            trend_slow_window=30,
            chandelier_atr_mult=6.0,
            chandelier_overext_pct=0.25,
            chandelier_window_bars=48,
            chandelier_tr_bars=6,
        ),
        risk=RiskConfig(max_exposure_pct=0.98),
    )

    c_up = np.linspace(100.0, 145.0, 120)
    candles = {
        i.id: pd.DataFrame(
            {
                "open": c_up * 0.999,
                "high": c_up * 1.004,
                "low": c_up * 0.996,
                "close": c_up,
                "volume": np.full(120, 100.0),
            },
            index=idx,
        )
        for i in insts
    }
    cal = MarketCalendar("24/7")
    alloc_inc = PortfolioAllocator(cfg, cal)
    pf = PortfolioState(
        timestamp=idx[0].to_pydatetime(),
        cash=10000.0,
        equity=10000.0,
        quote_currency="USD",
        high_water_mark=10000.0,
    )

    saw_overheat = False
    saw_neg_boost = False
    for k in range(50, 120):
        ts = idx[k].to_pydatetime()
        slices = {s: df.iloc[: k + 1] for s, df in candles.items()}
        quotes = {
            s: Quote(
                instrument_id=s,
                timestamp=ts,
                bid=float(slices[s]["close"].iloc[-1]),
                ask=float(slices[s]["close"].iloc[-1]),
                last=float(slices[s]["close"].iloc[-1]),
            )
            for s in slices
        }
        dec_inc = alloc_inc.evaluate(slices, pf, quotes)
        if "LEV_OVERHEAT" in dec_inc.reasons["BTC/USD"]:
            saw_overheat = True
        if "NEG_FUND_BOOST" in dec_inc.reasons["ETH/USD"]:
            saw_neg_boost = True

        if k in (80, 105, 119):
            dec_cold = PortfolioAllocator(cfg, cal).evaluate(slices, pf, quotes)
            assert dec_inc.active_signals == dec_cold.active_signals
            for i in insts:
                assert dec_inc.target_weights[i.id] == pytest.approx(dec_cold.target_weights[i.id])

    assert saw_overheat is True
    assert saw_neg_boost is True
    # At k=119 both BTC and ETH have identical price/vol/xsmom, but ETH is boosted (1.3x) and BTC halved (0.5x)
    assert dec_inc.target_weights["ETH/USD"] > dec_inc.target_weights["BTC/USD"] * 2.0


def test_top_k_active_concentration_and_held_rank_hysteresis() -> None:
    from universal_trader.core.models import Position

    load_builtin_plugins()
    insts = _make_instruments()  # BTC/USD, ETH/USD, XAUT/USD
    cfg = AppConfig(
        name="test_top_k_hysteresis",
        instrument=insts[0],
        instruments=insts,
        portfolio=PortfolioConfig(
            max_weight_per_asset=0.50,
            max_total_exposure=0.98,
            vol_lookback_bars=36,
            vol_min_bars=12,
            warmup_bars=40,
            xsmom_power=0.25,
            top_k_active=2,
            top_k_rank_hysteresis=1.30,
        ),
        data=DataConfig(provider="bitfinex", timeframe="1h"),
        strategy=StrategyConfig(type="ema_trend", trend_fast_window=10, trend_slow_window=30),
        risk=RiskConfig(max_exposure_pct=0.98),
    )
    cal = MarketCalendar("24/7")
    idx = pd.date_range("2026-04-01", periods=80, freq="1h", tz="UTC")

    # All 3 assets in uptrend: BTC strongest (+60%), ETH second (+32%), XAUT slightly ahead of ETH (+36%, within 1.3x)
    def _mk(end_px: float) -> pd.DataFrame:
        c = np.linspace(100.0, end_px, 80)
        return pd.DataFrame({"open": c, "high": c * 1.002, "low": c * 0.998, "close": c, "volume": np.full(80, 50.0)}, index=idx)

    candles = {"BTC/USD": _mk(160.0), "ETH/USD": _mk(132.0), "XAUT/USD": _mk(136.0)}
    ts = idx[-1].to_pydatetime()
    quotes = {
        s: Quote(instrument_id=s, timestamp=ts, bid=float(df["close"].iloc[-1]), ask=float(df["close"].iloc[-1]), last=float(df["close"].iloc[-1]))
        for s, df in candles.items()
    }

    # Case 1: Empty portfolio -> picks BTC (+60%) and XAUT (+36%), excluding ETH (+32%) with OUT_OF_TOP_2
    pf_empty = PortfolioState(timestamp=ts, cash=10000.0, equity=10000.0, quote_currency="USD", high_water_mark=10000.0)
    dec_empty = PortfolioAllocator(cfg, cal).evaluate(candles, pf_empty, quotes)
    assert dec_empty.active_signals == {"BTC/USD": True, "ETH/USD": False, "XAUT/USD": True}
    assert dec_empty.target_weights["ETH/USD"] == pytest.approx(0.0)
    assert "OUT_OF_TOP_2" in dec_empty.reasons["ETH/USD"]

    # Case 2: ETH is already held in portfolio (>1% weight) -> 1.3x rank hysteresis keeps ETH over XAUT!
    pf_held_eth = PortfolioState(
        timestamp=ts,
        cash=5000.0,
        equity=10000.0,
        quote_currency="USD",
        high_water_mark=10000.0,
        positions={
            "ETH/USD": Position(instrument_id="ETH/USD", quantity=30.0, avg_entry_price=120.0, market_price=132.0),
        },
    )
    dec_held = PortfolioAllocator(cfg, cal).evaluate(candles, pf_held_eth, quotes)
    assert dec_held.active_signals == {"BTC/USD": True, "ETH/USD": True, "XAUT/USD": False}
    assert dec_held.target_weights["XAUT/USD"] == pytest.approx(0.0)
    assert "OUT_OF_TOP_2" in dec_held.reasons["XAUT/USD"]


def test_portfolio_backtest_late_listed_asset_no_synthetic_price(tmp_path: Path) -> None:
    """Late-listed assets must NEVER receive synthetic $1.00 candles/quotes or inflated B&H ROI."""
    from universal_trader.brokers.simulated import SimulatedBroker
    from universal_trader.core.models import Candle
    from universal_trader.engine.portfolio import PortfolioBacktestRunner
    from universal_trader.reporting.plots import plot_portfolio_backtest_report

    btc = Instrument(
        id="BTC/USD",
        asset_class=AssetClass.CRYPTO,
        base="BTC",
        quote_currency="USD",
        calendar="24/7",
    )
    newcoin = Instrument(
        id="NEW/USD",
        asset_class=AssetClass.CRYPTO,
        base="NEW",
        quote_currency="USD",
        calendar="24/7",
    )
    cfg = AppConfig(
        name="test_late_listing",
        instrument=btc,
        instruments=[btc, newcoin],
        portfolio=PortfolioConfig(
            max_weight_per_asset=0.60,
            max_total_exposure=0.98,
            vol_lookback_bars=12,
            vol_min_bars=4,
            warmup_bars=6,
            rebalance_band=0.05,
            min_trade_notional=10.0,
            benchmark_instrument_id="BTC/USD",
        ),
        data=DataConfig(provider="bitfinex", timeframe="1h"),
        strategy=StrategyConfig(
            type="ema_trend",
            trend_fast_window=3,
            trend_slow_window=6,
            trend_hysteresis_pct=0.005,
            macro_ema_window=None,
        ),
        risk=RiskConfig(
            max_exposure_pct=0.98,
            max_drawdown_pct=0.50,
            enable_fee_guard=False,
        ),
    )

    # BTC exists for all 60 bars; NEW/USD lists at bar 25 at $15.85 and climbs to $62.06
    idx_full = pd.date_range("2026-01-01", periods=60, freq="1h", tz="UTC")
    btc_px = np.linspace(100.0, 130.0, 60) * (1.0 + 0.02 * np.sin(np.arange(60)))
    btc_df = pd.DataFrame(
        {"open": btc_px, "high": btc_px * 1.01, "low": btc_px * 0.99, "close": btc_px, "volume": np.full(60, 100.0)},
        index=idx_full,
    )

    listing_pos = 25
    listing_ts = idx_full[listing_pos]
    idx_new = idx_full[listing_pos:]
    new_px = np.linspace(15.85, 62.06, len(idx_new))
    new_df = pd.DataFrame(
        {"open": new_px, "high": new_px * 1.01, "low": new_px * 0.99, "close": new_px, "volume": np.full(len(idx_new), 100.0)},
        index=idx_new,
    )

    # 1. Verify SimulatedBroker never leaks BTC's price to an unlisted asset
    sim = SimulatedBroker(initial_cash=10000.0)
    sim.on_new_bars(
        {
            "BTC/USD": Candle(
                timestamp=idx_full[0].to_pydatetime(),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.0,
                volume=10.0,
            )
        },
        [btc, newcoin],
    )
    assert list(sim.get_quotes([btc, newcoin]).keys()) == ["BTC/USD"]
    with pytest.raises(RuntimeError, match="no active bar"):
        sim.get_quote(newcoin)

    # 2. Run full multi-asset backtest across pre-listing and post-listing bars
    runner = PortfolioBacktestRunner(config=cfg, calendar=MarketCalendar("24/7"))
    res = runner.run({"BTC/USD": btc_df, "NEW/USD": new_df}, initial_cash=25000.0)
    eq = res.equity_df

    # Before listing: price and B&H must be strictly NaN (NEVER synthetic 1.0!) and weight must be 0
    pre_listing = eq.loc[eq.index < listing_ts]
    assert len(pre_listing) == listing_pos
    assert pre_listing["price_NEW/USD"].isna().all()
    assert pre_listing["bh_NEW/USD"].isna().all()
    assert (pre_listing["w_NEW/USD"] == 0.0).all()

    # Zero fills for NEW/USD before its listing timestamp
    new_fills = [f for f in res.fills if f.instrument_id == "NEW/USD"]
    assert all(f.timestamp >= listing_ts.to_pydatetime() for f in new_fills)
    assert len(new_fills) > 0  # And it DID trade once listed and warmed up!

    # Buy & Hold ROI for NEW/USD must match real listing-to-end return (~+291.5%), NOT 62.06/1.0 (+6106%)!
    expected_new_roi = 62.06 / 15.85 - 1.0
    assert res.asset_bh_rois["NEW/USD"] == pytest.approx(expected_new_roi, rel=1e-4)
    assert eq.loc[listing_ts, "bh_NEW/USD"] == pytest.approx(25000.0)

    # 3. Chart plotting must succeed cleanly with leading NaNs in bh_NEW/USD
    out_png = tmp_path / "late_listing_report.png"
    saved = plot_portfolio_backtest_report(
        equity_df=eq,
        metrics=res.metrics,
        instruments=res.instruments,
        benchmark_id=res.benchmark_id,
        config_name=cfg.name,
        output_path=out_png,
    )
    assert saved.exists() and saved.stat().st_size > 1000


def test_portfolio_delisting_and_relisting_lifecycle_and_parity(tmp_path: Path) -> None:
    """Cover full crypto lifecycle: late listing -> trading -> delisting liquidation -> relisting warmup reset."""
    from universal_trader.engine.portfolio import (
        PortfolioBacktestRunner,
        PortfolioStepRunner,
        align_multi_asset_candles,
        compute_max_ffill_bars,
    )
    from universal_trader.brokers.simulated import SimulatedBroker
    from universal_trader.core.models import Candle
    from universal_trader.reporting.plots import plot_portfolio_backtest_report
    from universal_trader.risk.manager import RiskManager

    btc = Instrument(
        id="BTC/USD",
        asset_class=AssetClass.CRYPTO,
        base="BTC",
        quote_currency="USD",
        calendar="24/7",
    )
    ephemeral = Instrument(
        id="TEMP/USD",
        asset_class=AssetClass.CRYPTO,
        base="TEMP",
        quote_currency="USD",
        calendar="24/7",
    )
    cfg = AppConfig(
        name="test_delist_relist",
        instrument=btc,
        instruments=[btc, ephemeral],
        portfolio=PortfolioConfig(
            max_weight_per_asset=0.60,
            max_total_exposure=0.98,
            vol_lookback_bars=12,
            vol_min_bars=4,
            warmup_bars=6,
            max_inactive_hours=4.0,  # 4h threshold on 1h timeframe -> gaps > 4h trigger delisting/suspension
            rebalance_band=0.05,
            min_trade_notional=10.0,
            benchmark_instrument_id="BTC/USD",
        ),
        data=DataConfig(provider="bitfinex", timeframe="1h"),
        strategy=StrategyConfig(
            type="ema_trend",
            trend_fast_window=3,
            trend_slow_window=6,
            trend_hysteresis_pct=0.005,
            macro_ema_window=None,
        ),
        risk=RiskConfig(
            max_exposure_pct=0.98,
            max_drawdown_pct=0.50,
            enable_fee_guard=False,
        ),
    )

    # 120 hourly bars for BTC; TEMP/USD exists in Episode 1 [15..45], disappears [46..74] (29h > 4h),
    # and relists in Episode 2 [75..119] at a completely different price level!
    idx_full = pd.date_range("2026-01-01", periods=120, freq="1h", tz="UTC")
    btc_px = np.linspace(100.0, 140.0, 120) * (1.0 + 0.015 * np.sin(np.arange(120)))
    btc_df = pd.DataFrame(
        {"open": btc_px, "high": btc_px * 1.01, "low": btc_px * 0.99, "close": btc_px, "volume": np.full(120, 100.0)},
        index=idx_full,
    )

    ep1_idx = idx_full[15:46]  # 31 bars
    ep1_px = np.linspace(20.0, 45.0, len(ep1_idx))
    ep1_df = pd.DataFrame(
        {"open": ep1_px, "high": ep1_px * 1.01, "low": ep1_px * 0.99, "close": ep1_px, "volume": np.full(len(ep1_idx), 100.0)},
        index=ep1_idx,
    )

    ep2_idx = idx_full[75:]  # 45 bars (relisted after 29h suspension!)
    ep2_px = np.linspace(5.0, 18.0, len(ep2_idx))
    ep2_df = pd.DataFrame(
        {"open": ep2_px, "high": ep2_px * 1.01, "low": ep2_px * 0.99, "close": ep2_px, "volume": np.full(len(ep2_idx), 100.0)},
        index=ep2_idx,
    )
    temp_df = pd.concat([ep1_df, ep2_df])

    # 1. Run backtest on Episode 1 ONLY (pure delisting without relisting)
    runner = PortfolioBacktestRunner(config=cfg, calendar=MarketCalendar("24/7"))
    res_delist = runner.run({"BTC/USD": btc_df, "TEMP/USD": ep1_df}, initial_cash=25000.0)
    eq_d = res_delist.equity_df

    # TEMP was bought in Episode 1 and force-liquidated once ffill limit (4 bars) expired after bar 45
    delist_cutoff_ts = idx_full[45 + 5]  # bar 50 = first NaN bar after 4-bar ffill limit
    temp_fills_d = [f for f in res_delist.fills if f.instrument_id == "TEMP/USD"]
    assert any(f.side == OrderSide.BUY for f in temp_fills_d)
    assert any(f.raw_response.get("delisting_liquidation") is True for f in temp_fills_d)
    post_delist = eq_d.loc[eq_d.index >= delist_cutoff_ts]
    assert post_delist["price_TEMP/USD"].isna().all()
    assert post_delist["bh_TEMP/USD"].isna().all()
    assert (post_delist["qty_TEMP/USD"] == 0.0).all()
    assert (post_delist["w_TEMP/USD"] == 0.0).all()
    # Chart renders cleanly with both late listing and early delisting NaNs
    out_png = tmp_path / "delisted_report.png"
    saved = plot_portfolio_backtest_report(
        equity_df=eq_d,
        metrics=res_delist.metrics,
        instruments=res_delist.instruments,
        benchmark_id=res_delist.benchmark_id,
        config_name=cfg.name,
        output_path=out_png,
    )
    assert saved.exists() and saved.stat().st_size > 1000

    # 2. Run backtest on Episode 1 + Suspension + Episode 2 (relisting!)
    res_relist = runner.run({"BTC/USD": btc_df, "TEMP/USD": temp_df}, initial_cash=25000.0)
    eq_r = res_relist.equity_df

    # During suspension (bars 50..74), TEMP must be NaN with zero position
    suspended = eq_r.loc[(eq_r.index >= idx_full[50]) & (eq_r.index < idx_full[75])]
    assert suspended["price_TEMP/USD"].isna().all()
    assert (suspended["qty_TEMP/USD"] == 0.0).all()

    # On bar 75..78 (first bars of Episode 2, before 6-bar warmup finishes), TEMP must stay FLAT!
    early_relist = eq_r.loc[(eq_r.index >= idx_full[75]) & (eq_r.index < idx_full[81])]
    assert (early_relist["qty_TEMP/USD"] == 0.0).all()
    # After Episode 2 warmup completes, TEMP resumes trading cleanly
    ep2_buys = [f for f in res_relist.fills if f.instrument_id == "TEMP/USD" and f.side == OrderSide.BUY and f.timestamp >= idx_full[75].to_pydatetime()]
    assert len(ep2_buys) > 0

    # 3. Verify bit-for-bit parity between incremental backtest tracker and cold-start live evaluator after relisting
    cal = MarketCalendar("24/7")
    aligned = align_multi_asset_candles(
        {"BTC/USD": btc_df, "TEMP/USD": temp_df},
        [btc, ephemeral],
        "BTC/USD",
        max_ffill_bars=compute_max_ffill_bars(cfg.portfolio.max_inactive_hours, cfg.data.timeframe),
    )
    inc_alloc = PortfolioAllocator(cfg, cal)
    for k in range(len(idx_full)):
        slices_k = {iid: df.iloc[: k + 1] for iid, df in aligned.items()}
        ts_k = idx_full[k].to_pydatetime()
        q_k: dict[str, Quote] = {}
        for iid, df_k in slices_k.items():
            px_k = float(df_k["close"].iloc[-1])
            if np.isfinite(px_k) and px_k > 0:
                q_k[iid] = Quote(instrument_id=iid, timestamp=ts_k, bid=px_k, ask=px_k, last=px_k)
        pf_k = PortfolioState(timestamp=ts_k, quote_currency="USD", cash=25000.0, equity=25000.0, high_water_mark=25000.0)
        dec_inc = inc_alloc.evaluate(slices_k, pf_k, q_k)
    # Cold-start evaluation at the final bar must match incremental evaluation identically!
    cold_alloc = PortfolioAllocator(cfg, cal)
    ts_last = idx_full[-1].to_pydatetime()
    q_last = {
        iid: Quote(
            instrument_id=iid,
            timestamp=ts_last,
            bid=float(aligned[iid]["close"].iloc[-1]),
            ask=float(aligned[iid]["close"].iloc[-1]),
            last=float(aligned[iid]["close"].iloc[-1]),
        )
        for iid in ("BTC/USD", "TEMP/USD")
    }
    pf_last = PortfolioState(timestamp=ts_last, quote_currency="USD", cash=25000.0, equity=25000.0, high_water_mark=25000.0)
    dec_cold = cold_alloc.evaluate(aligned, pf_last, q_last)
    assert dec_inc.active_signals == dec_cold.active_signals
    assert dec_inc.realized_vols["TEMP/USD"] == pytest.approx(dec_cold.realized_vols["TEMP/USD"], rel=1e-9)
    assert dec_inc.target_weights["TEMP/USD"] == pytest.approx(dec_cold.target_weights["TEMP/USD"], rel=1e-9)

    # 4. Live/batch resilience: delisted coin with stale candles or empty DF must NOT freeze candle_ts or block BTC
    sim = SimulatedBroker(initial_cash=25000.0)
    sim.on_new_bars(
        {
            "BTC/USD": Candle(
                timestamp=ts_last,
                open=float(btc_px[-1]),
                high=float(btc_px[-1]),
                low=float(btc_px[-1]),
                close=float(btc_px[-1]),
                volume=100.0,
            )
        },
        [btc, ephemeral],
    )
    sr = PortfolioStepRunner(
        config=cfg,
        allocator=PortfolioAllocator(cfg, cal),
        risk_manager=RiskManager(config=cfg.risk, calendar=cal),
        broker=sim,
    )
    # Pass raw delisted ep1_df (ended 74h ago!) alongside fresh btc_df
    step_out = sr.run_step(
        {"BTC/USD": btc_df, "TEMP/USD": ep1_df},
        now=ts_last,
        check_staleness=True,
        enforce_idempotency=False,
        persist=False,
        notify=False,
    )
    assert step_out.candle_timestamp == ts_last
    assert step_out.active_signals["BTC/USD"] is True
    assert step_out.active_signals["TEMP/USD"] is False
    assert step_out.target_weights["TEMP/USD"] == pytest.approx(0.0)





