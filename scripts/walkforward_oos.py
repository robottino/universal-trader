"""Validazione fuori campione (train/test) sui dati REALI Bitfinex (stessa cache di `utrader backtest`).

Esegue una griglia di configurazioni del portafoglio con il motore di produzione
(`PortfolioBacktestRunner`), poi misura ogni configurazione separatamente su:
  - TRAIN: 2021-01-01 -> 2023-12-31
  - TEST : 2024-01-01 -> fine dati
e mostra:
  1. la configurazione di produzione (rank su train e su test);
  2. la migliore configurazione scelta SOLO guardando il train, e come va sul test;
  3. la correlazione di rango train/test (se ~0 -> la selezione sul passato non predice il futuro);
  4. l'effetto medio di ogni funzione (Top-K, XSMOM, Chandelier, derivati, cap, finestra vol.)
     separatamente su train e test (una funzione utile deve aiutare in ENTRAMBI i periodi).

Il circuit breaker e' disattivato (max_drawdown_pct=0.99) per confrontare le curve complete.

Uso:
    .venv/bin/python scripts/walkforward_oos.py [--workers 10] [--output reports/walkforward_oos.csv]
"""

from __future__ import annotations

import argparse
import itertools
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_strategy_chart import _load_candles  # noqa: E402

from universal_trader.core.calendar import MarketCalendar  # noqa: E402
from universal_trader.core.config import AppConfig, load_config  # noqa: E402
from universal_trader.engine.portfolio import PortfolioBacktestRunner  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "bitfinex_portfolio_btc_eth_gold_xmr_sol.yaml"
START = datetime(2021, 1, 1, tzinfo=UTC)
END = datetime(2026, 11, 22, tzinfo=UTC)
TRAIN_END = pd.Timestamp("2023-12-31 23:59:59", tz="UTC")
TEST_START = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
ANN = math.sqrt(365.25 * 24.0)

_CANDLES: dict[str, pd.DataFrame] = {}
_BASE_CFG: AppConfig | None = None


def _init_worker(candles_pkl: str) -> None:
    """Ogni worker legge lo snapshot dei dati prodotto dal processo principale (nessuna chiamata di rete)."""
    global _CANDLES, _BASE_CFG
    _BASE_CFG = load_config(CONFIG_PATH)
    _CANDLES = pd.read_pickle(candles_pkl)


def build_config(base: AppConfig, p: dict[str, Any]) -> AppConfig:
    ov = base.portfolio.derivatives_overlay.model_copy(
        update={"enabled": bool(p["deriv"]), "allow_network": False}
    )
    pf = base.portfolio.model_copy(
        update={
            "max_weight_per_asset": p["cap"],
            "vol_lookback_bars": p["vol"],
            "xsmom_power": p["xsmom"],
            "top_k_active": p["topk"],
            "top_k_rank_hysteresis": p.get("topk_hyst", 1.3),
            "derivatives_overlay": ov,
        }
    )
    st = base.strategy.model_copy(
        update={
            "trend_hysteresis_pct": p["trend_h"],
            "macro_hysteresis_pct": p["macro_h"],
            "chandelier_atr_mult": p["chand"],
        }
    )
    risk = base.risk.model_copy(update={"max_drawdown_pct": 0.99})
    return base.model_copy(update={"portfolio": pf, "strategy": st, "risk": risk})


def _period_stats(eq: pd.Series) -> dict[str, float]:
    if len(eq) < 48:
        return {"ret": float("nan"), "sharpe": float("nan"), "maxdd": float("nan")}
    rets = eq.pct_change().dropna()
    sd = float(rets.std(ddof=1))
    sharpe = float(rets.mean() / sd * ANN) if sd > 0 else 0.0
    dd = float(((eq / eq.cummax()) - 1.0).min() * 100.0)
    return {"ret": float(eq.iloc[-1] / eq.iloc[0] - 1.0) * 100.0, "sharpe": sharpe, "maxdd": dd}


def run_one(p: dict[str, Any]) -> dict[str, Any]:
    assert _BASE_CFG is not None
    cfg = build_config(_BASE_CFG, p)
    cal = MarketCalendar("24/7")
    res = PortfolioBacktestRunner(config=cfg, calendar=cal).run(
        _CANDLES, start=START, end=END, initial_cash=25000.0
    )
    eq = res.equity_df["equity"]
    tr = _period_stats(eq[eq.index <= TRAIN_END])
    te = _period_stats(eq[eq.index >= TEST_START])
    full = _period_stats(eq)
    out: dict[str, Any] = dict(p)
    out.update(
        {
            "tr_ret": tr["ret"],
            "tr_sharpe": tr["sharpe"],
            "tr_maxdd": tr["maxdd"],
            "te_ret": te["ret"],
            "te_sharpe": te["sharpe"],
            "te_maxdd": te["maxdd"],
            "full_final": float(eq.iloc[-1]),
            "full_sharpe": full["sharpe"],
            "full_maxdd": full["maxdd"],
            "fills": len(res.fills),
            "years": {int(k): float(v) * 100.0 for k, v in res.yearly_returns.items()},
        }
    )
    return out


def make_grid() -> list[dict[str, Any]]:
    grid = []
    for vol, cap, xs, ch, dv, tk in itertools.product(
        (336, 720), (0.35, 0.40, 0.50), (0.0, 0.25), (None, 6.0), (False, True), (None, 2, 3)
    ):
        grid.append(
            {
                "trend_h": 0.017,
                "macro_h": 0.035,
                "vol": vol,
                "cap": cap,
                "xsmom": xs,
                "chand": ch,
                "deriv": dv,
                "topk": tk,
            }
        )
    # Configurazione originale (prima delle ottimizzazioni di questa sessione)
    grid.append(
        {
            "trend_h": 0.015,
            "macro_h": 0.030,
            "vol": 720,
            "cap": 0.40,
            "xsmom": 0.0,
            "chand": None,
            "deriv": False,
            "topk": None,
            "tag": "V0_originale",
        }
    )
    return grid


def is_production(r: pd.Series) -> bool:
    return (
        abs(r["trend_h"] - 0.017) < 1e-9
        and r["vol"] == 336
        and abs(r["cap"] - 0.50) < 1e-9
        and abs(r["xsmom"] - 0.25) < 1e-9
        and r["chand"] == 6.0
        and bool(r["deriv"]) is True
        and r["topk"] == 2
    )


def fmt_row(label: str, r: pd.Series) -> str:
    return (
        f"{label:34s} | TRAIN ret={r['tr_ret']:+9.1f}% Sh={r['tr_sharpe']:.2f} DD={r['tr_maxdd']:6.1f}% "
        f"| TEST ret={r['te_ret']:+8.1f}% Sh={r['te_sharpe']:.2f} DD={r['te_maxdd']:6.1f}%"
    )


def report(df: pd.DataFrame) -> None:
    df = df.copy()
    df["topk_s"] = df["topk"].apply(lambda v: "none" if pd.isna(v) else f"top{int(v)}")
    df["chand_s"] = df["chand"].apply(lambda v: "off" if pd.isna(v) else "on")
    df["deriv_s"] = df["deriv"].apply(lambda v: "on" if v else "off")
    grid_df = df[df.get("tag").isna()] if "tag" in df.columns else df

    print("\n=== 1. CONFIGURAZIONE DI PRODUZIONE ===")
    prod = df[df.apply(is_production, axis=1)]
    if len(prod):
        r = prod.iloc[0]
        rk_tr = int((grid_df["tr_sharpe"] > r["tr_sharpe"]).sum()) + 1
        rk_te = int((grid_df["te_sharpe"] > r["te_sharpe"]).sum()) + 1
        print(fmt_row("Produzione attuale", r))
        print(f"Rank Sharpe su {len(grid_df)} config: train #{rk_tr}  |  test #{rk_te}")
        print("Rendimenti annui %:", {k: round(v) for k, v in r["years"].items()})

    print("\n=== 2. SCELTA SOLO SUL TRAIN (Sharpe) -> RISULTATO SUL TEST ===")
    best = grid_df.sort_values("tr_sharpe", ascending=False).head(5)
    for i, (_, r) in enumerate(best.iterrows(), 1):
        lab = f"#{i} cap{r['cap']:.2f} vol{r['vol']} xs{r['xsmom']} {r['topk_s']}/{r['chand_s']}/{r['deriv_s']}"
        print(fmt_row(lab, r))
    best_te = grid_df.sort_values("te_sharpe", ascending=False).iloc[0]
    print(fmt_row("(migliore a posteriori sul test)", best_te))
    if "tag" in df.columns and df["tag"].notna().any():
        print(fmt_row("V0 originale", df[df["tag"].notna()].iloc[0]))

    print("\n=== 3. CORRELAZIONE DI RANGO TRAIN vs TEST (Sharpe) ===")
    sp = grid_df["tr_sharpe"].rank().corr(grid_df["te_sharpe"].rank())
    print(f"Spearman train/test = {sp:+.2f}  (1 = il passato predice il futuro; 0 = per nulla)")

    print("\n=== 4. EFFETTO MEDIO DI OGNI FUNZIONE (media su tutte le altre combinazioni) ===")
    for col, label in [
        ("topk_s", "Top-K"),
        ("xsmom", "XSMOM power"),
        ("chand_s", "Chandelier"),
        ("deriv_s", "Overlay derivati"),
        ("cap", "Cap per asset"),
        ("vol", "Finestra vol (h)"),
    ]:
        g = grid_df.groupby(col)[["tr_sharpe", "te_sharpe", "tr_ret", "te_ret", "tr_maxdd", "te_maxdd"]].median()
        print(f"\n-- {label} (mediane) --")
        print(g.round(2).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--output", type=Path, default=ROOT / "reports" / "walkforward_oos.csv")
    ap.add_argument("--from-csv", type=Path, default=None, help="Rielabora un CSV gia' calcolato")
    args = ap.parse_args()

    if args.from_csv is not None:
        report(pd.read_pickle(args.from_csv.with_suffix(".pkl")))
        return

    grid = make_grid()
    print(f"Configurazioni: {len(grid)} | workers: {args.workers}", flush=True)
    # Dati caricati UNA volta (come `utrader backtest`) e condivisi ai worker via snapshot su disco.
    candles = _load_candles(load_config(CONFIG_PATH), START, END)
    snap = args.output.with_name("walkforward_candles_snapshot.pkl")
    snap.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(candles, snap)
    for iid, d in candles.items():
        print(f"  {iid:9s} {len(d):6d} barre  {d.index.min()} -> {d.index.max()}", flush=True)
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(str(snap),),
    ) as ex:
        futs = [ex.submit(run_one, p) for p in grid]
        for k, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if k % 10 == 0 or k == len(grid):
                print(f"  {k}/{len(grid)} fatte ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["years"]).to_csv(args.output, index=False)
    df.to_pickle(args.output.with_suffix(".pkl"))
    report(df)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
