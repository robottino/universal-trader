"""Reusable comparison chart generator (matches reports/comparison_tuned_5assets_6y.png style).

Runs the production PortfolioBacktestRunner on two strategy configurations
(e.g., current YAML vs a baseline YAML or overridden hysteresis/EMA params)
and plots a 2-panel dark-themed Equity + Drawdown PNG.

Examples:
    # Compare current config (1.7% / 3.5%) against previous thresholds (1.5% / 3.0%):
    .venv/bin/python scripts/compare_strategy_chart.py \\
        --baseline-trend-hyst 0.015 --baseline-macro-hyst 0.030 \\
        --output reports/comparison_hysteresis_6y.png

    # Compare two different YAML configs:
    .venv/bin/python scripts/compare_strategy_chart.py \\
        --config configs/new.yaml --baseline-config configs/old.yaml \\
        --output reports/comparison_new_vs_old.png
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from universal_trader.core.calendar import MarketCalendar, parse_timeframe
from universal_trader.core.config import AppConfig, RuntimePaths, load_config
from universal_trader.engine.factory import build_data_provider
from universal_trader.engine.portfolio import PortfolioBacktestResult, PortfolioBacktestRunner

ROOT = Path(__file__).resolve().parents[1]


def _load_candles(cfg: AppConfig, start: datetime, end: datetime) -> dict[str, pd.DataFrame]:
    """Load candles EXACTLY like `utrader backtest`: same provider (cfg.data.provider), same cache,
    same warmup window. Guarantees identical data (and numbers) between this script and the CLI/bot.
    """
    calendar = MarketCalendar(cfg.instrument.calendar)
    provider = build_data_provider(cfg, RuntimePaths.resolve())
    delta = parse_timeframe(cfg.data.timeframe)
    pad_factor = 1.25 if calendar.is_24_7 else 2.4
    ema_slow_need = max(
        [
            cfg.strategy.trend_slow_window,
            cfg.strategy.macro_ema_window or 0,
            cfg.portfolio.warmup_bars or 0,
            *[sw for _, sw in cfg.strategy.ema_pairs],
        ]
    )
    warmup_bars_need = max(
        cfg.data.lookback_bars,
        cfg.forecaster.params.context_len + 64,
        ema_slow_need + 64,
    )
    warmup_start = start - timedelta(seconds=delta.total_seconds() * warmup_bars_need * pad_factor)
    return {
        inst.id: provider.fetch_ohlcv(
            instrument=inst, timeframe=cfg.data.timeframe, start=warmup_start, end=end
        )
        for inst in cfg.instruments
    }


def _compute_metrics(eq: pd.Series, initial_cash: float) -> tuple[float, float, float, float]:
    """Return (roi_pct, final_eq, sharpe, max_dd_pct) from hourly equity series."""
    final_eq = float(eq.iloc[-1])
    roi_pct = (final_eq / initial_cash - 1.0) * 100.0
    roll_max = eq.cummax()
    dd = (eq / roll_max - 1.0) * 100.0
    max_dd_pct = float(abs(dd.min()))
    rets = eq.pct_change().dropna()
    sharpe = (
        float(rets.mean() / rets.std(ddof=1) * np.sqrt(365.25 * 24.0))
        if len(rets) > 1 and float(rets.std(ddof=1)) > 0.0
        else 0.0
    )
    return roi_pct, final_eq, sharpe, max_dd_pct


def _plot_comparison(
    res_new: PortfolioBacktestResult,
    res_base: PortfolioBacktestResult | None,
    *,
    label_new: str,
    label_base: str,
    title: str,
    subtitle: str,
    initial_cash: float,
    output_path: Path,
) -> None:
    eq_new = res_new.equity_df["equity"]
    eq_btc = res_new.equity_df["buy_and_hold_equity"]

    roi_n, fin_n, sh_n, dd_n = _compute_metrics(eq_new, initial_cash)
    roi_btc, fin_btc, _, dd_btc = _compute_metrics(eq_btc, initial_cash)

    # Resample to daily for clean, crisp plotting
    eq_new_d = eq_new.resample("1D").last().dropna()
    eq_btc_d = eq_btc.resample("1D").last().dropna()

    dd_new_s = (eq_new / eq_new.cummax() - 1.0) * 100.0
    dd_btc_s = (eq_btc / eq_btc.cummax() - 1.0) * 100.0

    dd_new_d = dd_new_s.resample("1D").min().dropna()
    dd_btc_d = dd_btc_s.resample("1D").min().dropna()

    if res_base is not None:
        eq_base = res_base.equity_df["equity"]
        roi_b, fin_b, sh_b, dd_b = _compute_metrics(eq_base, initial_cash)
        eq_base_d = eq_base.resample("1D").last().dropna()
        dd_base_s = (eq_base / eq_base.cummax() - 1.0) * 100.0
        dd_base_d = dd_base_s.resample("1D").min().dropna()

    bg_fig = "#0d1522"
    bg_ax = "#111a2b"
    grid_col = "#223047"
    text_col = "#e6edf3"
    muted_col = "#9fb0c7"

    plt.rcParams.update(
        {
            "figure.facecolor": bg_fig,
            "axes.facecolor": bg_ax,
            "axes.edgecolor": "#2c3d57",
            "axes.labelcolor": text_col,
            "xtick.color": muted_col,
            "ytick.color": muted_col,
            "text.color": text_col,
            "font.size": 10.5,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(16, 10),
        dpi=160,
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.2], "hspace": 0.08},
    )

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.965, color=text_col)
    ax1.set_title(subtitle, fontsize=11.5, fontweight="bold", pad=10, color=text_col)

    # Top panel: Equity
    ax1.plot(
        eq_new_d.index,
        eq_new_d.values,
        color="#00c896",
        linewidth=2.3,
        label=f"{label_new}  |  +{roi_n:,.1f}% (${fin_n:,.0f})  •  Sharpe {sh_n:.2f}  •  MaxDD {dd_n:.1f}%",
        zorder=4,
    )
    if res_base is not None:
        ax1.plot(
            eq_base_d.index,
            eq_base_d.values,
            color="#2ca9ff",
            linewidth=2.0,
            label=f"{label_base}  |  +{roi_b:,.1f}% (${fin_b:,.0f})  •  Sharpe {sh_b:.2f}  •  MaxDD {dd_b:.1f}%",
            zorder=3,
        )
    ax1.plot(
        eq_btc_d.index,
        eq_btc_d.values,
        color="#8b9bb4",
        linewidth=1.3,
        linestyle=":",
        label=f"Buy & Hold BTC/USD  |  +{roi_btc:,.1f}% (${fin_btc:,.0f})  •  MaxDD {dd_btc:.1f}%",
        zorder=2,
    )

    ax1.set_ylabel("Equity Portafoglio (USD)", fontsize=11)
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax1.grid(True, linestyle="--", linewidth=0.6, color=grid_col, alpha=0.8)
    leg1 = ax1.legend(
        loc="upper left",
        frameon=True,
        facecolor="#182438",
        edgecolor="#324663",
        framealpha=0.92,
        fontsize=10,
    )
    for txt in leg1.get_texts():
        txt.set_color(text_col)

    # Bottom panel: Drawdown
    ax2.fill_between(
        dd_btc_d.index,
        dd_btc_d.values,
        0.0,
        color="#364863",
        alpha=0.38,
        label=f"Buy & Hold BTC DD (max -{dd_btc:.1f}%)",
        zorder=1,
    )
    if res_base is not None:
        ax2.plot(
            dd_base_d.index,
            dd_base_d.values,
            color="#2ca9ff",
            linewidth=1.5,
            label=f"{label_base} DD (max -{dd_b:.1f}%)",
            zorder=2,
        )
    ax2.plot(
        dd_new_d.index,
        dd_new_d.values,
        color="#00c896",
        linewidth=1.7,
        label=f"{label_new} DD (max -{dd_n:.1f}%)",
        zorder=3,
    )

    ax2.set_ylabel("Drawdown (%)", fontsize=11)
    ax2.set_xlabel("Data (UTC)", fontsize=11)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax2.set_ylim(min(-80.0, float(dd_btc_d.min()) * 1.08), 3.0)
    ax2.grid(True, linestyle="--", linewidth=0.6, color=grid_col, alpha=0.8)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    leg2 = ax2.legend(
        loc="lower left",
        ncol=2,
        frameon=True,
        facecolor="#182438",
        edgecolor="#324663",
        framealpha=0.92,
        fontsize=9.5,
    )
    for txt in leg2.get_texts():
        txt.set_color(text_col)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor=bg_fig)
    plt.close(fig)
    print(f"[OK] Saved chart to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dark 2-panel strategy comparison PNG.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "bitfinex_portfolio_btc_eth_gold_xmr_sol.yaml",
        help="Primary (new) YAML config path",
    )
    parser.add_argument(
        "--baseline-config",
        type=Path,
        default=None,
        help="Optional baseline YAML config path (defaults to --config with overridden hysteresis)",
    )
    parser.add_argument("--baseline-trend-hyst", type=float, default=0.015)
    parser.add_argument("--baseline-macro-hyst", type=float, default=0.030)
    parser.add_argument("--baseline-max-weight", type=float, default=None)
    parser.add_argument("--baseline-vol-lookback", type=int, default=None)
    parser.add_argument("--baseline-xsmom-power", type=float, default=None)
    parser.add_argument("--baseline-disable-chandelier", action="store_true")
    parser.add_argument("--baseline-disable-derivatives", action="store_true")
    parser.add_argument("--baseline-disable-topk", action="store_true")
    parser.add_argument("--no-baseline", action="store_true", help="Plot only primary portfolio vs Buy & Hold BTC/USD")
    parser.add_argument("--label-new", type=str, default=None)
    parser.add_argument("--label-base", type=str, default=None)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--start", type=str, default="2021-01-01")
    parser.add_argument("--end", type=str, default="2026-11-22")
    parser.add_argument("--initial-cash", type=float, default=25000.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "comparison_hysteresis_tuned_6y.png",
    )
    args = parser.parse_args()

    start_dt = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    end_dt = datetime.fromisoformat(args.end).replace(tzinfo=UTC)

    cfg_new = load_config(args.config)
    if args.baseline_config is not None:
        cfg_base = load_config(args.baseline_config)
    else:
        pf_updates: dict = {}
        if args.baseline_max_weight is not None:
            pf_updates["max_weight_per_asset"] = args.baseline_max_weight
        if args.baseline_vol_lookback is not None:
            pf_updates["vol_lookback_bars"] = args.baseline_vol_lookback
        if args.baseline_xsmom_power is not None:
            pf_updates["xsmom_power"] = args.baseline_xsmom_power
        if args.baseline_disable_derivatives:
            pf_updates["derivatives_overlay"] = cfg_new.portfolio.derivatives_overlay.model_copy(
                update={"enabled": False}
            )
        if args.baseline_disable_topk:
            pf_updates["top_k_active"] = None
        strat_updates: dict = {
            "trend_hysteresis_pct": args.baseline_trend_hyst,
            "macro_hysteresis_pct": args.baseline_macro_hyst,
        }
        if args.baseline_disable_chandelier:
            strat_updates["chandelier_atr_mult"] = None
        cfg_base = cfg_new.model_copy(
            update={
                "portfolio": cfg_new.portfolio.model_copy(update=pf_updates) if pf_updates else cfg_new.portfolio,
                "strategy": cfg_new.strategy.model_copy(update=strat_updates),
            }
        )

    candles = _load_candles(cfg_new, start_dt, end_dt)
    cal = MarketCalendar("24/7")

    print("[RUN] Backtesting primary config...", flush=True)
    res_new = PortfolioBacktestRunner(config=cfg_new, calendar=cal).run(
        candles, start=start_dt, end=end_dt, initial_cash=args.initial_cash
    )
    res_base: PortfolioBacktestResult | None = None
    if not args.no_baseline:
        print("[RUN] Backtesting baseline config...", flush=True)
        res_base = PortfolioBacktestRunner(config=cfg_base, calendar=cal).run(
            candles, start=start_dt, end=end_dt, initial_cash=args.initial_cash
        )

    t_new = cfg_new.strategy.trend_hysteresis_pct * 100.0
    m_new = cfg_new.strategy.macro_hysteresis_pct * 100.0
    t_base = cfg_base.strategy.trend_hysteresis_pct * 100.0
    m_base = cfg_base.strategy.macro_hysteresis_pct * 100.0

    label_new = args.label_new or (
        cfg_new.name if args.no_baseline else f"Dopo Fine-Tune (trend {t_new:.1f}% / macro {m_new:.1f}%)"
    )
    label_base = args.label_base or f"Prima (trend {t_base:.1f}% / macro {m_base:.1f}%)"

    default_subject = (
        f"{cfg_new.name} vs Buy & Hold BTC/USD"
        if args.no_baseline
        else (
            f"{cfg_new.name} vs {cfg_base.name}"
            if args.baseline_config is not None
            else f"Effetto Fine-Tuning Isteresi ({len(cfg_new.instruments)} Asset)"
        )
    )
    title = args.title or (
        f"Confronto ({args.start[:4]}–{args.end[:4]}, ${args.initial_cash:,.0f} USD) — {default_subject}"
    )
    subtitle = (
        f"{label_new} vs Buy & Hold BTC/USD"
        if args.no_baseline
        else f"{label_new} vs {label_base} vs Buy & Hold BTC/USD"
    )

    runs_to_log: list[tuple[str, PortfolioBacktestResult]] = [(label_new, res_new)]
    if res_base is not None:
        runs_to_log.append((label_base, res_base))
    for lbl, r in runs_to_log:
        roi, fin, sh, dd = _compute_metrics(r.equity_df["equity"], args.initial_cash)
        print(
            f"[METRIC] {lbl}: Final=${fin:,.2f} | ROI=+{roi:.1f}% | Sharpe={sh:.2f} | MaxDD=-{dd:.1f}% | Fills={len(r.fills)}",
            flush=True,
        )

    _plot_comparison(
        res_new,
        res_base,
        label_new=label_new,
        label_base=label_base,
        title=title,
        subtitle=subtitle,
        initial_cash=args.initial_cash,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
