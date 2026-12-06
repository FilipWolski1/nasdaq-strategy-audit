"""Multi-period and volatility-regime audit for the NQ 10:00 AM backtest results."""

import argparse
import sqlite3
from typing import Iterable, Tuple

import numpy as np
import pandas as pd


def _calc_block_stats(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return {"trades": 0, "wr": 0.0, "net_r": 0.0, "net_usd": 0.0, "pf": 0.0, "ev": 0.0, "max_dd_r": 0.0}

    wr = float((df["Net_PnL_USD"] > 0).mean() * 100.0)
    net_r = float(df["PnL_R"].sum())
    net_usd = float(df["Net_PnL_USD"].sum())
    gw = float(df.loc[df["PnL_R"] > 0, "PnL_R"].sum())
    gl = float(abs(df.loc[df["PnL_R"] <= 0, "PnL_R"].sum()))
    pf = (gw / gl) if gl > 0 else float("inf")

    eq = df["PnL_R"].cumsum().to_numpy()
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd_r = float(np.max(peak - eq))

    return {
        "trades": n,
        "wr": wr,
        "net_r": net_r,
        "net_usd": net_usd,
        "pf": pf,
        "ev": net_r / n,
        "max_dd_r": max_dd_r,
    }


def _print_table(title: str, rows: Iterable[Tuple[str, dict]]) -> None:
    print(f"\n{title}")
    print(f"{'Bucket':<22} | {'Trades':>6} | {'WR %':>6} | {'Net R':>8} | {'Net USD':>11} | {'PF':>5} | {'EV (R)':>7} | {'MaxDD R':>7}")
    print("-" * 92)
    for label, s in rows:
        pf_str = f"{s['pf']:.2f}" if np.isfinite(s["pf"]) else "inf"
        print(
            f"{label:<22} | {s['trades']:>6} | {s['wr']:>5.1f}% | {s['net_r']:>+8.2f} | "
            f"{s['net_usd']:>+11,.0f} | {pf_str:>5} | {s['ev']:>+7.3f} | {-s['max_dd_r']:>7.2f}"
        )


def compute_daily_atr_regimes(conn: sqlite3.Connection, window: int = 14) -> pd.DataFrame:
    """Build lagged 14-day daily range ATR from RTH session candles (strictly causal)."""
    candles = pd.read_sql("SELECT NY_Time_Str, High, Low FROM session_candles_ny", conn)
    candles["NY_Date"] = pd.to_datetime(candles["NY_Time_Str"]).dt.date
    daily = (
        candles.groupby("NY_Date", sort=True)
        .agg(High=("High", "max"), Low=("Low", "min"))
        .reset_index()
    )
    daily["Range_Pts"] = daily["High"] - daily["Low"]
    # Shift by 1 day so today's volatility regime only uses prior completed sessions
    daily["ATR_14"] = daily["Range_Pts"].rolling(window=window, min_periods=5).mean().shift(1)
    median_atr = float(daily["ATR_14"].median())
    daily["Vol_Regime"] = np.where(daily["ATR_14"] >= median_atr, f"High Vol (>= {median_atr:.0f}p)", f"Low Vol (< {median_atr:.0f}p)")
    return daily[["NY_Date", "ATR_14", "Vol_Regime"]]


def run_multi_period_audit(db_path: str = "nasdaq_data.db", trades_table: str = "powell_trades") -> None:
    with sqlite3.connect(db_path) as conn:
        trades = pd.read_sql(f"SELECT * FROM {trades_table}", conn)
        vol_df = compute_daily_atr_regimes(conn)

    if trades.empty:
        raise ValueError(f"Table '{trades_table}' is empty. Run src/backtester.py first.")

    trades["Entry_DT"] = pd.to_datetime(trades["Entry_Date"])
    trades["NY_Date"] = trades["Entry_DT"].dt.date
    trades["Year"] = trades["Entry_DT"].dt.year.astype(str)
    trades["HalfYear"] = trades["Year"] + "-H" + np.where(trades["Entry_DT"].dt.month <= 6, "1", "2")
    trades = trades.merge(vol_df, on="NY_Date", how="left")

    # 1. Year-by-Year
    yr_rows = [(yr, _calc_block_stats(grp)) for yr, grp in trades.groupby("Year", sort=True)]
    _print_table("1. YEAR-BY-YEAR BREAKDOWN (NET POST-COST)", yr_rows)

    # 2. Semi-Annual (H1 / H2)
    hy_rows = [(hy, _calc_block_stats(grp)) for hy, grp in trades.groupby("HalfYear", sort=True)]
    _print_table("2. SEMI-ANNUAL BREAKDOWN (H1 / H2)", hy_rows)

    # 3. Volatility Regimes (Causal 14D ATR)
    vol_sub = trades.dropna(subset=["Vol_Regime"])
    vol_rows = [(reg, _calc_block_stats(grp)) for reg, grp in vol_sub.groupby("Vol_Regime", sort=True)]
    _print_table("3. VOLATILITY REGIMES (LAGGED 14-DAY ATR)", vol_rows)

    # 4. Counter-Bias vs With-Bias Stability by Year
    print("\n4. COUNTER-BIAS vs WITH-BIAS STABILITY BY YEAR (NET R)")
    pivot = (
        trades.pivot_table(index="Year", columns="Bias_Aligned", values="PnL_R", aggfunc="sum", fill_value=0.0)
        .round(2)
    )
    print(pivot.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run multi-period and regime stability audit.")
    parser.add_argument("--db", default="nasdaq_data.db", help="Path to SQLite database.")
    parser.add_argument("--table", default="powell_trades", help="Trades table name.")
    args = parser.parse_args()
    run_multi_period_audit(args.db, args.table)