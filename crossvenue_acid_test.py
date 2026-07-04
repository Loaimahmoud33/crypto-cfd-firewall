#!/usr/bin/env python3
"""
================================================================================
 PHOENIX V3  ·  CROSS-VENUE ACID TEST   —   Latency-Arb Validator & Broker Firewall
================================================================================

WHAT THIS IS
    A permanent falsification gate in the Phoenix testing suite. It answers ONE
    question with statistical and economic rigor, and it is DEFAULT-DENY: a strategy
    idea is dead until it clears BOTH hurdles here.

        "Does the order flow of a genuine PRICE-MAKER venue (Binance) predict the
         price a CFD BROKER (Pepperstone) prints for the same asset — NET of the
         broker's own realized spread?"

    It serves two distinct institutional functions in a single pass:

    1. CROSS-VENUE LATENCY-ARBITRAGE VALIDATION
       Binance is the deepest, most price-discovering crypto venue — its Cumulative
       Volume Delta (aggressor taker flow) and Level-2 Order-Book Imbalance are REAL
       microstructure. A retail CFD broker only re-prices a derived quote. If the
       maker's flow leads the broker's quote, that lead is exploitable latency
       arbitrage — BUT only if it survives the cost of trading on the broker. This
       test measures the predictive lead (Binance features -> forward Pepperstone
       mid-return) and nets it against that cost.

    2. BROKER SPREAD-TRAP DETECTION  (the "synthetic markup" firewall)
       Retail CFD brokers do not pass through a real market spread on illiquid
       instruments — they embed a SYNTHETIC MARKUP in the quote. This test measures
       the broker's REALIZED dynamic spread directly from live L1 ticks and nets it
       against any edge, so a statistically-significant signal can never be mistaken
       for a tradeable one. (Empirically, 2026-07-04, this markup was measured at a
       near-constant 44-341 bps on altcoin CFDs vs sub-2 bps on Binance itself —
       structurally larger than the spread on the very venue that discovers the price.)

METHODOLOGY  (both hurdles must pass; anything less = FAIL)
    • Target (no lookahead): forward log mid-return of the PEPPERSTONE quote over a
      horizon H, from features known at bucket close t.
    • Features: Binance net taker flow (delta), CVD momentum (slope), and top-of-book
      OBI, aligned to the Binance 1s bucket grid.
    • HURDLE 1 — STATISTICAL: OLS with NEWEY-WEST (HAC) standard errors (maxlags=H),
      because forward returns over H buckets overlap and naive OLS t-stats are wildly
      optimistic on the resulting autocorrelated residuals. Require min p < 0.05.
    • HURDLE 2 — ECONOMIC: a non-overlapping signal-following backtest whose net edge
      must beat the PEPPERSTONE round-trip cost = 1x mean(spread/mid) (enter crossing
      one side, exit crossing the other = one full spread). ZERO Binance fee — nothing
      is executed there; we only harvest its data for free.

DATA & TIME ALIGNMENT
    • Binance side  : data/binance_tape_vault (CVD) + data/binance_l2_vault (OBI),
                      already harvested; loaded via microstructure_acid_test.load_aligned.
    • Broker side   : Pepperstone L1 ticks via mt5.copy_ticks_range, cached to
                      data/mt5_tick_vault/{SYM}.parquet.
    • CRITICAL: MT5 tick timestamps are in BROKER-SERVER time, NOT UTC. The offset is
      MEASURED LIVE each run (tick.time - system_utc) and corrected before alignment —
      never assumed. (This broker measured +3.00h on 2026-07-04.)

VERDICT SEMANTICS
    PASS = significant predictor (HAC p<0.05) AND positive net-of-spread edge.
    Every run is appended to data/crossvenue_firewall_log.jsonl for an audit trail of
    broker-spread behavior over time.

CAVEAT (disclosed, not hidden)
    Broker commission (raw/ECN accounts) is NOT modeled — only the spread. On a
    standard spread-only account that is the full cost; on a commission account, add it.

    venv_gpu/Scripts/python.exe scripts/crossvenue_acid_test.py
    venv_gpu/Scripts/python.exe scripts/crossvenue_acid_test.py --symbols BTCUSDT,ETHUSDT --refresh-ticks
================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time as _time
from datetime import datetime, timedelta, timezone

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import pandas as pd

from scripts.microstructure_acid_test import load_aligned  # Binance-side loader (reused)

TICK_VAULT = os.path.join(BASE, "data", "mt5_tick_vault")
LEDGER = os.path.join(BASE, "data", "crossvenue_firewall_log.jsonl")
os.makedirs(TICK_VAULT, exist_ok=True)

# Binance symbol -> Pepperstone/MT5 symbol. ONLY pairs confirmed to exist in our
# Pepperstone universe with real MT5 history. DOGE/LINK/AVAX are not offered by this
# broker, so no cross-venue test is possible for them (correctly skipped, not faked).
SYMBOL_MAP = {
    "BTCUSDT": "BTCUSD", "ETHUSDT": "ETHUSD", "SOLUSDT": "SOLUSD",
    "XRPUSDT": "XRPUSD", "LTCUSDT": "LTCUSD", "ADAUSDT": "ADAUSD",
    "DOTUSDT": "DOTUSD",
}

# Forward horizons in SECONDS (== buckets, since the tape harvester uses bucket_ms=1000).
HORIZONS_S = [5, 10, 20, 30, 45, 60]

# Features (all known at bucket close t — strictly causal).
FEATS = ["f_delta", "f_cvd_slope", "f_obi"]
CVD_SLOPE_LOOKBACK = 10   # buckets, for the CVD-momentum feature


# ── MT5 lifecycle (connected ONCE per run, in main) ─────────────────────────
def mt5_connect(mt5, mt5_config) -> bool:
    if mt5_config.login and mt5_config.password and mt5_config.server:
        return bool(mt5.initialize(path=mt5_config.path, login=mt5_config.login,
                                   server=mt5_config.server, password=mt5_config.password))
    return bool(mt5.initialize(path=mt5_config.path))


def detect_utc_offset_sec(mt5) -> float:
    """Live offset (broker tick clock - system UTC). Measured, never assumed, so DST
    and broker-specific server timezones are handled correctly."""
    tick = mt5.symbol_info_tick("BTCUSD") or mt5.symbol_info_tick("EURUSD")
    return float(tick.time) - _time.time() if tick is not None else 0.0


def fetch_broker_ticks(mt5, mt5_symbol: str, start_utc: datetime, end_utc: datetime,
                       offset_sec: float, chunk_days: int = 2) -> pd.DataFrame:
    """Pull L1 ticks via copy_ticks_range in day-chunks, correcting broker-server time
    to true UTC. Cleans zero/crossed quotes (mirrors the proven tick_pipeline logic).
    Returns a UTC-indexed frame with columns [bid, ask]."""
    if not mt5.symbol_select(mt5_symbol, True):
        print(f"   ! {mt5_symbol}: cannot select in Market Watch")
        return pd.DataFrame()

    off = timedelta(seconds=offset_sec)
    cursor, req_end = start_utc + off, end_utc + off      # shift request INTO broker-local frame
    frames = []
    while cursor < req_end:
        nxt = min(cursor + timedelta(days=chunk_days), req_end)
        ticks = mt5.copy_ticks_range(mt5_symbol, cursor, nxt, mt5.COPY_TICKS_ALL)
        if ticks is not None and len(ticks):
            frames.append(pd.DataFrame(ticks))
        cursor = nxt
    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["dt_utc"] = pd.to_datetime(df["time_msc"], unit="ms") - off   # back to true UTC
    df = df.sort_values("dt_utc").set_index("dt_utc")
    df[["bid", "ask"]] = df[["bid", "ask"]].replace(0.0, np.nan).ffill()
    df = df.dropna(subset=["bid", "ask"])
    df = df[df["ask"] >= df["bid"]]                       # drop crossed / garbage quotes
    df = df[~df.index.duplicated(keep="last")]
    return df[["bid", "ask"]]


def get_ticks_cached(mt5, mt5_symbol: str, start_utc: datetime, end_utc: datetime,
                     offset_sec: float, refresh: bool) -> pd.DataFrame:
    """Return broker ticks for [start_utc, end_utc], served from the per-symbol parquet
    cache when it already covers the window (unless --refresh-ticks)."""
    fp = os.path.join(TICK_VAULT, f"{mt5_symbol}.parquet")
    s_naive, e_naive = start_utc.replace(tzinfo=None), end_utc.replace(tzinfo=None)
    if not refresh and os.path.exists(fp):
        cached = pd.read_parquet(fp)
        if len(cached) and cached.index.min() <= s_naive + timedelta(minutes=5):
            window = cached[(cached.index >= s_naive) & (cached.index <= e_naive)]
            if len(window):
                return window
    df = fetch_broker_ticks(mt5, mt5_symbol, start_utc, end_utc, offset_sec)
    if len(df):
        df.to_parquet(fp)
    return df


# ── alignment: broker ticks -> the Binance bucket grid (causal, backward as-of) ──
def align_broker_to_grid(ticks: pd.DataFrame, t_ms_grid: np.ndarray) -> pd.DataFrame:
    """Backward as-of join: each Binance bucket close t sees the LAST broker quote
    at-or-before t (no lookahead). Returns [t_ms, pep_mid, pep_spread]."""
    if ticks.empty:
        return pd.DataFrame(columns=["t_ms", "pep_mid", "pep_spread"])
    tk = ticks.reset_index().rename(columns={"dt_utc": "_t"})
    tk["_t"] = pd.to_datetime(tk["_t"]).astype("datetime64[ns]")
    tk["pep_mid"] = (tk["bid"] + tk["ask"]) / 2.0
    tk["pep_spread"] = tk["ask"] - tk["bid"]
    grid = pd.DataFrame({"_t": pd.to_datetime(t_ms_grid, unit="ms").astype("datetime64[ns]"),
                         "t_ms": t_ms_grid})
    merged = pd.merge_asof(grid.sort_values("_t"),
                           tk[["_t", "pep_mid", "pep_spread"]].sort_values("_t"),
                           on="_t", direction="backward")
    return merged[["t_ms", "pep_mid", "pep_spread"]]


# ── the two hurdles, per symbol ──────────────────────────────────────────────
def run_pair(mt5, bsym: str, msym: str, offset_sec: float,
             refresh_ticks: bool, min_rows: int) -> dict:
    """Full cross-venue test for one Binance->Pepperstone symbol pair. Returns a
    structured result dict (also drives the printed table + the ledger)."""
    print(f"\n{'='*74}\n  {bsym}  ->  Pepperstone:{msym}\n{'='*74}")
    bdf = load_aligned(bsym, bucket_ms=1000)
    if bdf is None or bdf.height == 0:
        print(f"  [SKIP] no Binance vault data for {bsym}")
        return {"symbol": bsym, "status": "no_binance_data"}

    t_min_ms, t_max_ms = int(bdf["t_ms"].min()), int(bdf["t_ms"].max())
    start_utc = datetime.fromtimestamp(t_min_ms / 1000, tz=timezone.utc)
    end_utc = datetime.fromtimestamp(t_max_ms / 1000, tz=timezone.utc)
    span_h = (t_max_ms - t_min_ms) / 1000 / 3600
    print(f"  Binance window : {start_utc:%Y-%m-%d %H:%M} -> {end_utc:%H:%M} UTC "
          f"({span_h:.1f}h, {bdf.height:,} buckets)")

    ticks = get_ticks_cached(mt5, msym, start_utc, end_utc, offset_sec, refresh_ticks)
    if ticks.empty:
        print(f"  [SKIP] no Pepperstone ticks for {msym} in this window")
        return {"symbol": bsym, "status": "no_broker_ticks"}
    print(f"  Broker ticks   : {len(ticks):,}  ({ticks.index.min()} -> {ticks.index.max()} UTC)")

    pep = align_broker_to_grid(ticks, bdf["t_ms"].to_numpy())
    df = bdf.to_pandas().merge(pep, on="t_ms", how="inner").sort_values("t_ms").reset_index(drop=True)
    df["f_delta"] = df["delta"]
    df["f_cvd_slope"] = df["cvd"] - df["cvd"].shift(CVD_SLOPE_LOOKBACK)
    df["f_obi"] = df["obi"]

    import statsmodels.api as sm
    results = []
    for H in HORIZONS_S:
        d = df.copy()
        d["fwd_ret"] = np.log(d["pep_mid"].shift(-H)) - np.log(d["pep_mid"])
        pdf = d[FEATS + ["fwd_ret", "pep_spread", "pep_mid"]].dropna()
        if len(pdf) < min_rows:
            results.append({"H": H, "n": int(len(pdf)), "status": "thin"})
            continue
        model = sm.OLS(pdf["fwd_ret"], sm.add_constant(pdf[FEATS])).fit(
            cov_type="HAC", cov_kwds={"maxlags": H})
        p_min = min(float(model.pvalues[f]) for f in FEATS)
        any_sig = p_min < 0.05
        sub = pdf.iloc[::max(1, H)]                       # non-overlapping decorrelated sample
        pred = model.predict(sm.add_constant(sub[FEATS], has_constant="add"))
        gross = np.sign(pred.to_numpy()) * sub["fwd_ret"].to_numpy()
        cost = float((sub["pep_spread"] / sub["pep_mid"]).mean())   # 1x broker spread, no Binance fee
        gross_mean = float(np.nanmean(gross))
        net = gross_mean - cost
        results.append({
            "H": H, "n": int(len(pdf)), "status": "ok",
            "p_min": round(p_min, 5), "any_sig": bool(any_sig),
            "gross_bps": round(gross_mean * 1e4, 3), "cost_bps": round(cost * 1e4, 3),
            "net_bps": round(net * 1e4, 3), "hit_pct": round(float(np.mean(gross > 0)) * 100, 1),
            "pass": bool(any_sig and net > 0),
        })

    print(f"\n  {'H(s)':>5}{'n':>9}{'p_min':>9}{'gross':>10}{'brk_spread':>12}{'NET':>10}{'hit%':>7}  verdict")
    best = None
    for r in results:
        if r["status"] == "thin":
            print(f"  {r['H']:>5}{r['n']:>9}   (too thin, need >= {min_rows:,})")
            continue
        flag = "PASS" if r["pass"] else ("sig-only" if r["any_sig"] else "-")
        print(f"  {r['H']:>5}{r['n']:>9}{r['p_min']:>9.4f}{r['gross_bps']:>+9.2f}b"
              f"{r['cost_bps']:>11.2f}b{r['net_bps']:>+9.2f}b{r['hit_pct']:>6.1f}%  {flag}")
        if best is None or r["net_bps"] > best["net_bps"]:
            best = r
    return {"symbol": bsym, "mt5_symbol": msym, "status": "ok",
            "binance_window_utc": [start_utc.isoformat(), end_utc.isoformat()],
            "n_binance_buckets": int(bdf.height), "broker_ticks": int(len(ticks)),
            "broker_spread_bps": (best or {}).get("cost_bps"),
            "results": results, "best": best}


def append_ledger(run: dict) -> None:
    """Audit trail: one JSON line per firewall run (broker-spread behavior over time)."""
    try:
        with open(LEDGER, "a", encoding="utf-8") as f:
            f.write(json.dumps(run, separators=(",", ":")) + "\n")
    except Exception as e:
        print(f"  [warn] ledger append failed: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Cross-venue acid test — Binance flow -> Pepperstone price (latency-arb & broker-spread firewall)")
    ap.add_argument("--symbols", default=",".join(SYMBOL_MAP),
                    type=lambda x: [s.strip() for s in x.split(",") if s.strip()])
    ap.add_argument("--refresh-ticks", action="store_true", help="ignore the tick cache; refetch from MT5")
    ap.add_argument("--min-rows", type=int, default=500,
                    help="floor below which a horizon is reported inconclusive (not PASS/FAIL)")
    args = ap.parse_args()

    print("CROSS-VENUE ACID TEST — Binance order flow  ->  Pepperstone price")
    print("Hypothesis : Binance CVD/OBI (real maker flow) leads the thinner CFD-broker quote.")
    print("Cost model : PEPPERSTONE spread ONLY (zero Binance fee — nothing executes there).")

    import MetaTrader5 as mt5
    from config import mt5_config
    if not mt5_connect(mt5, mt5_config):
        print(f"\n[FATAL] MT5 connect failed: {mt5.last_error()} — is the terminal running?")
        sys.exit(1)
    offset_sec = detect_utc_offset_sec(mt5)
    print(f"Broker/UTC clock offset (measured live): {offset_sec/3600:+.2f}h\n")

    all_results = []
    try:
        for bsym in args.symbols:
            msym = SYMBOL_MAP.get(bsym)
            if msym is None:
                print(f"\n[SKIP] {bsym}: not offered on Pepperstone (no MT5 mapping) — cross-venue test impossible")
                all_results.append({"symbol": bsym, "status": "not_on_broker"})
                continue
            try:
                all_results.append(run_pair(mt5, bsym, msym, offset_sec, args.refresh_ticks, args.min_rows))
            except Exception as e:
                print(f"\n[ERROR] {bsym}/{msym}: {e}")
                all_results.append({"symbol": bsym, "status": f"error: {e}"})
    finally:
        mt5.shutdown()

    print(f"\n\n{'='*74}\n  SUMMARY — best horizon per symbol  (broker-spread firewall)\n{'='*74}")
    print(f"  {'symbol':<10}{'broker_spread':>14}{'best H':>8}{'net bps':>10}  verdict")
    n_ok = n_pass = 0
    for r in all_results:
        if r.get("status") != "ok" or not r.get("best"):
            print(f"  {r['symbol']:<10}{'—':>14}{'—':>8}{'—':>10}  {r.get('status','')}")
            continue
        b = r["best"]; n_ok += 1; n_pass += int(b["pass"])
        v = "PASS" if b["pass"] else "FAIL"
        print(f"  {r['symbol']:<10}{r['broker_spread_bps']:>12.1f}b{b['H']:>7}s{b['net_bps']:>+9.2f}b  {v}")
    print(f"\n  RESULT: {n_pass}/{n_ok} symbols cleared BOTH hurdles (significance + net-of-spread edge).")
    if n_ok and n_pass == 0:
        print("  => Firewall holds: no cross-venue edge survives the broker's realized spread.")

    append_ledger({"run_utc": datetime.now(timezone.utc).isoformat(),
                   "offset_h": round(offset_sec / 3600, 2),
                   "n_pass": n_pass, "n_ok": n_ok, "symbols": all_results})


if __name__ == "__main__":
    main()
