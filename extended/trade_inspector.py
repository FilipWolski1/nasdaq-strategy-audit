import sqlite3
import json
import os
import traceback
import pandas as pd


def convert_mt5_to_ny_time(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Identyczna konwersja czasu MT5 -> Nowy Jork jak w backtester.py."""
    raw_dt = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).copy()
    raw_dt = pd.to_datetime(df[date_col])

    if raw_dt.dt.tz is not None:
        df["MT5_Time_Str"] = raw_dt.dt.strftime("%Y-%m-%d %H:%M:%S")
        df["NY_Time"] = raw_dt.dt.tz_convert("America/New_York").dt.tz_localize(None)
        return df

    df["MT5_Time_Str"] = raw_dt.dt.strftime("%Y-%m-%d %H:%M:%S")

    cand_us_dst = raw_dt - pd.Timedelta(hours=7)
    cand_eu_dst = (
        raw_dt.dt.tz_localize("Europe/Athens", ambiguous="NaT", nonexistent="NaT")
        .dt.tz_convert("America/New_York")
        .dt.tz_localize(None)
    ).fillna(cand_us_dst)
    cand_utc = (
        raw_dt.dt.tz_localize("UTC")
        .dt.tz_convert("America/New_York")
        .dt.tz_localize(None)
    )

    candidates = [cand_us_dst, cand_eu_dst, cand_utc]
    selected_series = candidates[0]
    for s in candidates:
        chk = df[s == "2026-10-16 10:00:00"]
        if not chk.empty and abs(float(chk.iloc[0]["Open"]) - 29633.60) < 5.0:
            selected_series = s
            break

    df["Range_Pts"] = (df["High"] - df["Low"]).abs()
    trans_mask = (raw_dt.dt.month == 10) & (raw_dt.dt.day >= 25)
    if trans_mask.any():
        r_us = df.loc[trans_mask & (cand_us_dst.dt.hour == 9) & (cand_us_dst.dt.minute == 30), "Range_Pts"].mean()
        r_eu = df.loc[trans_mask & (cand_eu_dst.dt.hour == 9) & (cand_eu_dst.dt.minute == 30), "Range_Pts"].mean()
        if pd.notna(r_eu) and pd.notna(r_us) and r_eu > r_us * 1.25:
            selected_series = candidates[1]

    df["NY_Time"] = selected_series
    return df


def classify_daily_bias_detailed(d2: dict, d1: dict) -> dict:
    """
    Dokładne odwzorowanie funkcji classify_daily_bias_from_2_days(d2, d1) z backtester.py
    wraz ze szczegółami każdego warunku do wizualizacji na wykresie 1D.
    """
    h1, l1 = round(float(d2["High"]), 2), round(float(d2["Low"]), 2)
    o1, c1 = round(float(d2["Open"]), 2), round(float(d2["Close"]), 2)

    h2, l2, c2 = round(float(d1["High"]), 2), round(float(d1["Low"]), 2), round(float(d1["Close"]), 2)
    o2 = round(float(d1["Open"]), 2)

    broke_high = bool(h2 > h1)
    broke_low = bool(l2 < l1)
    high_diff = round(h2 - h1, 2)
    low_diff = round(l1 - l2, 2)

    if c2 > h1:
        bias = "BULLISH"
        pattern = "BULLISH (Close > PDH)"
        rule_id = "Układ #2 (if c2 > h1)"
        rule_desc = f"Zamknięcie D-1 (C2={c2}) powyżej szczytu D-2 (H1={h1}) o +{round(c2 - h1, 2)} pkt"
        action_desc = "Klasyczny Bias: BULLISH | Audyt Quant: przewaga LONG"
    elif c2 < l1:
        bias = "BEARISH"
        pattern = "BEARISH (Close < PDL)"
        rule_id = "Układ #5 (elif c2 < l1)"
        rule_desc = f"Zamknięcie D-1 (C2={c2}) poniżej dołka D-2 (L1={l1}) o -{round(l1 - c2, 2)} pkt"
        action_desc = "Klasyczny Bias: BEARISH | Uwaga: w audycie silny Counter-Bias LONG lub pomijanie"
    elif broke_high and broke_low:
        bias = "AVOID"
        pattern = "AVOID (Outside Sweep Both)"
        rule_id = "Układ #3 (elif broke_high and broke_low)"
        rule_desc = f"Świeca D-1 przebiła szczyt H1 (+{high_diff}p) ORAZ dołek L1 (-{low_diff}p), a zamknęła się wewnątrz ({c2})"
        action_desc = "Dzień AVOID -> Dozwolone OBA kierunki (LONG i SHORT)"
    elif not broke_high and not broke_low:
        bias = "AVOID"
        pattern = "AVOID (Inside Bar)"
        rule_id = "Układ #4 (elif not broke_high and not broke_low)"
        rule_desc = f"Inside Bar: D-1 nie przebiła ani szczytu H1 ({h2} <= {h1}), ani dołka L1 ({l2} >= {l1})"
        action_desc = "Dzień AVOID -> Dozwolone OBA kierunki (LONG i SHORT)"
    elif broke_high and not broke_low and c2 <= h1:
        bias = "BEARISH"
        pattern = "BEARISH (Sweep PDH)"
        rule_id = "Układ #1 (elif broke_high and not broke_low and c2 <= h1)"
        rule_desc = f"Sweep PDH: D-1 wybiła szczyt H1 o +{high_diff} pkt (H2={h2}), ale zamknęła się pod H1 (C2={c2} <= {h1})"
        action_desc = "Klasyczny Bias: BEARISH | Audyt Quant: bardzo zyskowny Counter-Bias LONG (Short Squeeze)"
    elif broke_low and not broke_high and c2 >= l1:
        bias = "BULLISH"
        pattern = "BULLISH (Sweep PDL)"
        rule_id = "Układ #6 (elif broke_low and not broke_high and c2 >= l1)"
        rule_desc = f"Sweep PDL: D-1 wybiła dołek L1 o -{low_diff} pkt (L2={l2}), ale zamknęła się nad L1 (C2={c2} >= {l1})"
        action_desc = "Klasyczny Bias: BULLISH | Audyt Quant: patern toksyczny (najniższy WR)"
    else:
        bias = "NEUTRAL"
        pattern = "NEUTRAL"
        rule_id = "Brak układu"
        rule_desc = "Brak dopasowania"
        action_desc = "Dozwolone oba kierunki"

    return {
        "bias": bias,
        "pattern": pattern,
        "rule_id": rule_id,
        "rule_desc": rule_desc,
        "action_desc": action_desc,
        "d2_date": str(d2["Date_Str"]),
        "d1_date": str(d1["Date_Str"]),
        "o1": o1, "h1": h1, "l1": l1, "c1": c1,
        "o2": o2, "h2": h2, "l2": l2, "c2": c2,
        "broke_high": broke_high,
        "broke_low": broke_low,
        "high_diff": high_diff,
        "low_diff": low_diff,
    }


def _build_daily_context_from_agg(daily_agg: pd.DataFrame, mode_label: str) -> dict:
    daily_records = daily_agg.to_dict(orient="records")
    daily_context_by_date = {}

    for idx_d, d_rec in enumerate(daily_records):
        d_str = str(d_rec["Date_Str"])
        start_idx = max(0, idx_d - 4)
        end_idx = min(len(daily_records) - 1, idx_d + 1)

        bars_1d = []
        for j in range(start_idx, end_idx + 1):
            r = daily_records[j]
            rel = j - idx_d
            if rel == 0:
                role = "D0 (DZIŚ)"
            elif rel == -1:
                role = "D-1 (WCZORAJ)"
            elif rel == -2:
                role = "D-2 (2 DNI TEMU)"
            elif rel < -2:
                role = f"D{rel}"
            else:
                role = f"D+{rel}"

            bars_1d.append({
                "date": str(r["Date_Str"]),
                "rel": rel,
                "role": role,
                "o": round(float(r["Open"]), 2),
                "h": round(float(r["High"]), 2),
                "l": round(float(r["Low"]), 2),
                "c": round(float(r["Close"]), 2),
            })

        if idx_d >= 2:
            d2 = daily_records[idx_d - 2]
            d1 = daily_records[idx_d - 1]
            calc_info = classify_daily_bias_detailed(d2, d1)
        else:
            calc_info = {
                "bias": "NEUTRAL",
                "pattern": "Brak (pierwsze 2 dni w bazie)",
                "rule_id": "idx_d < 2",
                "rule_desc": "Brak pełnych 2 poprzednich dni sesyjnych (D-2 i D-1) w bazie danych",
                "action_desc": "Dozwolone oba kierunki (LONG i SHORT)",
                "d2_date": "-",
                "d1_date": "-",
                "o1": None, "h1": None, "l1": None, "c1": None,
                "o2": None, "h2": None, "l2": None, "c2": None,
                "broke_high": False,
                "broke_low": False,
                "high_diff": 0.0,
                "low_diff": 0.0,
            }

        calc_info["agg_mode"] = mode_label
        daily_context_by_date[d_str] = {
            "bars": bars_1d,
            "calc": calc_info,
            "d0": {
                "o": round(float(d_rec["Open"]), 2),
                "h": round(float(d_rec["High"]), 2),
                "l": round(float(d_rec["Low"]), 2),
                "c": round(float(d_rec["Close"]), 2),
            },
        }
    return daily_context_by_date


def _select_matching_daily_context(conn: sqlite3.Connection, rth_candles: pd.DataFrame, trades: pd.DataFrame) -> dict:
    """
    Automatycznie dopasowuje metodę budowania świec 1D (Pełna doba 24h vs RTH 09:00-16:00)
    do kolumny Bias_Pattern zapisanej w powell_trades przez aktualny backtester.py.
    """
    rth_agg = (
        rth_candles.groupby("Date_Str", sort=True)
        .agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"), Bars=("Close", "count"))
        .reset_index()
    )
    rth_agg = rth_agg[rth_agg["Bars"] >= 30].reset_index(drop=True)
    ctx_rth = _build_daily_context_from_agg(rth_agg, "RTH (09:00-16:59 NY)")

    tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)["name"].tolist()
    if "intraday_1m" not in tables or trades.empty or "Bias_Pattern" not in trades.columns:
        return ctx_rth

    sample = trades.tail(40).copy()
    sample["Date_Str"] = pd.to_datetime(sample["Entry_Date"]).dt.strftime("%Y-%m-%d")

    rth_matches = sum(
        1 for _, r in sample.iterrows()
        if r["Date_Str"] in ctx_rth and ctx_rth[r["Date_Str"]]["calc"]["pattern"] == r["Bias_Pattern"]
    )
    if rth_matches == len(sample):
        print(f"   -> Zsynchronizowano świece 1D: tryb RTH ({rth_matches}/{len(sample)} zgodnych)")
        return ctx_rth

    # Sprawdzamy tryb pełnej doby (używany w nowym backtesterze z symulacją 100k)
    full_raw = pd.read_sql("SELECT * FROM intraday_1m", conn)
    for col in ["Open", "High", "Low", "Close"]:
        full_raw[col] = pd.to_numeric(full_raw[col], errors="coerce")
    full_raw = full_raw.dropna(subset=["Open", "High", "Low", "Close"])
    date_col = "Datetime_NY" if "Datetime_NY" in full_raw.columns else full_raw.columns[0]
    full_raw = convert_mt5_to_ny_time(full_raw, date_col)
    full_raw = full_raw.dropna(subset=["NY_Time"]).sort_values("NY_Time").drop_duplicates(subset=["NY_Time"])
    full_raw["Date_Str"] = full_raw["NY_Time"].dt.strftime("%Y-%m-%d")

    full_agg = (
        full_raw.groupby("Date_Str", sort=True)
        .agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"))
        .reset_index()
    )
    ctx_full = _build_daily_context_from_agg(full_agg, "Pełna Doba 24h (NY_Date)")

    full_matches = sum(
        1 for _, r in sample.iterrows()
        if r["Date_Str"] in ctx_full and ctx_full[r["Date_Str"]]["calc"]["pattern"] == r["Bias_Pattern"]
    )

    if full_matches >= rth_matches:
        print(f"   -> Zsynchronizowano świece 1D: tryb Pełna Doba 24h ({full_matches}/{len(sample)} zgodnych)")
        return ctx_full

    print(f"   -> Zsynchronizowano świece 1D: tryb RTH ({rth_matches}/{len(sample)} zgodnych)")
    return ctx_rth


def build_html_inspector(max_trades_to_export: int = 350, max_skipped_to_export: int = 350):
    try:
        db_path = "nasdaq_data.db"
        print("1. Wczytywanie danych z bazy SQLite...")

        if not os.path.exists(db_path):
            print(f"[BŁĄD]: Nie znaleziono pliku '{db_path}' w folderze: {os.getcwd()}")
            return

        with sqlite3.connect(db_path) as conn:
            tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)["name"].tolist()
            trades = pd.read_sql("SELECT * FROM powell_trades", conn) if "powell_trades" in tables else pd.DataFrame()
            skipped = pd.read_sql("SELECT * FROM powell_skipped", conn) if "powell_skipped" in tables else pd.DataFrame()

            if "session_candles_ny" in tables:
                candles = pd.read_sql("SELECT * FROM session_candles_ny", conn)
                candles["Time_Str"] = candles["NY_Time_Str"]
                candles["Date_Str"] = candles["Time_Str"].str.slice(0, 10)
            else:
                candles = pd.read_sql("SELECT * FROM intraday_1m", conn)
                date_col = "Datetime_NY" if "Datetime_NY" in candles.columns else candles.columns[0]
                candles = convert_mt5_to_ny_time(candles, date_col)
                candles["Time_Str"] = candles["NY_Time"].dt.strftime("%Y-%m-%d %H:%M:%S")
                candles["Date_Str"] = candles["NY_Time"].dt.strftime("%Y-%m-%d")

            if trades.empty and skipped.empty:
                print("[BŁĄD]: Tabele są puste. Uruchom najpierw backtester.py.")
                return

            for col in ["Open", "High", "Low", "Close"]:
                candles[col] = pd.to_numeric(candles[col], errors="coerce")
            candles = candles.dropna(subset=["Open", "High", "Low", "Close", "Time_Str"]).sort_values("Time_Str").reset_index(drop=True)
            candles["Hour"] = pd.to_numeric(candles["Time_Str"].str.slice(11, 13), errors="coerce")
            rth_candles = candles[(candles["Hour"] >= 9) & (candles["Hour"] <= 16)]

            daily_context_by_date = _select_matching_daily_context(conn, rth_candles, trades)

        trades_sub = trades.tail(max_trades_to_export).copy().reset_index(drop=True) if not trades.empty else pd.DataFrame()
        skipped_sub = skipped.tail(max_skipped_to_export).copy().reset_index(drop=True) if not skipped.empty else pd.DataFrame()

        needed_dates = set()
        if not trades_sub.empty:
            trades_sub["Date_Str"] = pd.to_datetime(trades_sub["Entry_Date"]).dt.strftime("%Y-%m-%d")
            needed_dates.update(trades_sub["Date_Str"].dropna().unique())
        if not skipped_sub.empty:
            skipped_sub["Date_Str"] = pd.to_datetime(skipped_sub["Entry_Date"]).dt.strftime("%Y-%m-%d")
            needed_dates.update(skipped_sub["Date_Str"].dropna().unique())

        candles_sub = rth_candles[rth_candles["Date_Str"].isin(needed_dates)].copy()

        candles_by_day = {}
        for d_str, grp in candles_sub.groupby("Date_Str"):
            candles_by_day[d_str] = {
                "t": grp["Time_Str"].tolist(),
                "mt5": grp["MT5_Time_Str"].tolist() if "MT5_Time_Str" in grp.columns else grp["Time_Str"].tolist(),
                "o": pd.to_numeric(grp["Open"]).round(2).tolist(),
                "h": pd.to_numeric(grp["High"]).round(2).tolist(),
                "l": pd.to_numeric(grp["Low"]).round(2).tolist(),
                "c": pd.to_numeric(grp["Close"]).round(2).tolist(),
            }

        daily_context_filtered = {k: v for k, v in daily_context_by_date.items() if k in needed_dates}

        # Statystyki portfela $100k USD (jeśli obecne w tabeli powell_trades)
        has_account_sim = (
            not trades_sub.empty
            and "Balance_USD" in trades_sub.columns
            and "Net_PnL_USD" in trades_sub.columns
        )
        account_meta = {"enabled": False}
        if has_account_sim:
            init_bal = float(trades["Balance_Before"].iloc[0]) if "Balance_Before" in trades.columns else 100000.0
            final_bal = float(trades["Balance_USD"].iloc[-1])
            tot_net_usd = float(trades["Net_PnL_USD"].sum())
            tot_cost_usd = float(trades["Total_Cost_USD"].sum()) if "Total_Cost_USD" in trades.columns else 0.0
            tot_slip_usd = float(trades["Slippage_Spread_USD"].sum()) if "Slippage_Spread_USD" in trades.columns else 0.0
            tot_comm_usd = float(trades["Commission_USD"].sum()) if "Commission_USD" in trades.columns else 0.0
            max_dd_usd = float(trades["Drawdown_USD"].max()) if "Drawdown_USD" in trades.columns else 0.0
            max_dd_pct = float(trades["Drawdown_Pct"].max()) if "Drawdown_Pct" in trades.columns else 0.0
            gross_r_sum = float(trades["Gross_PnL_R"].sum()) if "Gross_PnL_R" in trades.columns else float(trades["PnL_R"].sum())
            net_r_sum = float(trades["PnL_R"].sum())

            account_meta = {
                "enabled": True,
                "initial_balance": round(init_bal, 2),
                "final_balance": round(final_bal, 2),
                "return_usd": round(tot_net_usd, 2),
                "return_pct": round((final_bal - init_bal) / init_bal * 100.0, 2) if init_bal > 0 else 0.0,
                "total_cost_usd": round(tot_cost_usd, 2),
                "total_slip_usd": round(tot_slip_usd, 2),
                "total_comm_usd": round(tot_comm_usd, 2),
                "max_dd_usd": round(max_dd_usd, 2),
                "max_dd_pct": round(max_dd_pct, 2),
                "gross_r": round(gross_r_sum, 2),
                "net_r": round(net_r_sum, 2),
            }

        trades_list = trades_sub.astype(object).where(pd.notnull(trades_sub), None).to_dict(orient="records") if not trades_sub.empty else []
        skipped_list = skipped_sub.astype(object).where(pd.notnull(skipped_sub), None).to_dict(orient="records") if not skipped_sub.empty else []

        print(f"2. Generowanie Inspektora HTML (50/50 + Konto $100k): {len(trades_list)} transakcji, {len(skipped_list)} odrzuconych dni...")

        html_template = """<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="UTF-8">
<title>Powell 10AM Inspector - M1 + 1D Bias + Konto $100k</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  * { box-sizing: border-box; }
  body { background: #131722; color: #d1d4dc; font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; margin: 0; padding: 8px 10px 10px 10px; overflow: hidden; user-select: none; height: 100vh; display: flex; flex-direction: column; }
  .toolbar { display: flex; align-items: center; gap: 7px; background: #1e222d; padding: 7px 10px; border-radius: 6px; border: 1px solid #2a2e39; margin-bottom: 6px; flex-wrap: wrap; flex-shrink: 0; }
  button { background: #2962ff; color: white; border: none; padding: 6px 11px; border-radius: 4px; cursor: pointer; font-weight: 600; font-size: 12px; }
  button:hover { background: #1e53e5; }
  button.secondary { background: #2a2e39; color: #d1d4dc; border: 1px solid #363a45; }
  button.secondary:hover { background: #363a45; }
  button.mode-btn { background: #2a2e39; color: #9db2bd; border: 1px solid #363a45; }
  button.mode-btn.active-trades { background: #089981; color: #ffffff; border-color: #089981; }
  button.mode-btn.active-skipped { background: #e65100; color: #ffffff; border-color: #ff9800; }
  button.tab-btn { background: #131722; color: #9db2bd; border: 1px solid #363a45; padding: 3px 9px; font-size: 11px; }
  button.tab-btn.active { background: #2962ff; color: #ffffff; border-color: #2962ff; }
  select { background: #131722; color: #d1d4dc; border: 1px solid #2a2e39; padding: 5px 8px; border-radius: 4px; font-size: 12px; }
  #tradeSelect { min-width: 340px; max-width: 480px; }
  #reasonFilter { max-width: 210px; }
  #biasFilter { max-width: 175px; }
  .stat-box { font-size: 12px; padding: 5px 10px; background: #131722; border: 1px solid #2a2e39; border-radius: 4px; line-height: 1.35; flex: 1; min-width: 280px; }

  .account-bar { display: none; align-items: center; justify-content: space-between; gap: 10px; background: #181c27; border: 1px solid #2a2e39; border-left: 3px solid #089981; border-radius: 5px; padding: 6px 12px; margin-bottom: 6px; font-size: 12px; flex-wrap: wrap; flex-shrink: 0; }
  .account-bar.visible { display: flex; }
  .acc-group { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .acc-pill { background: #131722; border: 1px solid #2a2e39; padding: 3px 8px; border-radius: 4px; font-size: 11.5px; }

  .win { color: #089981; font-weight: bold; }
  .be { color: #ffeb3b; font-weight: bold; }
  .loss { color: #f23645; font-weight: bold; }
  .skip { color: #ff9800; font-weight: bold; }
  .muted { color: #787b86; }

  .main-split { display: flex; flex: 1; gap: 10px; width: 100%; min-height: 0; }
  .panel-half { width: 50%; height: 100%; background: #181c27; border: 1px solid #2a2e39; border-radius: 6px; display: flex; flex-direction: column; overflow: hidden; }
  .panel-half.full-width { width: 100%; }
  .panel-half.hidden { display: none; }

  .panel-header { background: #1e222d; padding: 6px 12px; font-size: 12px; font-weight: 700; border-bottom: 1px solid #2a2e39; display: flex; justify-content: space-between; align-items: center; color: #b2b5be; flex-shrink: 0; gap: 8px; }
  .header-tabs { display: flex; align-items: center; gap: 6px; }

  .badge-bull { background: rgba(8, 153, 129, 0.22); color: #00e676; border: 1px solid #089981; padding: 2px 8px; border-radius: 4px; font-weight: 700; font-size: 11px; }
  .badge-bear { background: rgba(242, 54, 69, 0.22); color: #ff5252; border: 1px solid #f23645; padding: 2px 8px; border-radius: 4px; font-weight: 700; font-size: 11px; }
  .badge-avoid { background: rgba(255, 152, 0, 0.22); color: #ffb74d; border: 1px solid #ff9800; padding: 2px 8px; border-radius: 4px; font-weight: 700; font-size: 11px; }
  .badge-neutral { background: rgba(158, 158, 158, 0.2); color: #bdbdbd; border: 1px solid #757575; padding: 2px 8px; border-radius: 4px; font-weight: 700; font-size: 11px; }

  .bias-logic-box { background: #131722; border-bottom: 1px solid #2a2e39; padding: 8px 12px; font-size: 12px; line-height: 1.45; flex-shrink: 0; }
  .logic-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 6px; }
  .logic-card { background: #1e222d; border: 1px solid #2a2e39; border-radius: 4px; padding: 5px 8px; font-size: 11.5px; }
  .logic-card .lbl { color: #787b86; font-size: 10.5px; text-transform: uppercase; display: block; margin-bottom: 2px; }
  .code-rule-bar { margin-top: 6px; padding: 5px 8px; border-radius: 4px; background: rgba(41, 98, 255, 0.12); border-left: 3px solid #2962ff; font-family: Consolas, monospace; font-size: 11.5px; color: #e0e3eb; }

  .chart-box { flex: 1; width: 100%; min-height: 0; cursor: crosshair; }
  .yaxislayer-above, .nsdrag { cursor: ns-resize !important; }
  .xaxislayer-above, .ewdrag { cursor: ew-resize !important; }
</style>
</head>
<body>
<div class="toolbar">
  <button id="btnTrades" class="mode-btn active-trades" onclick="setMode('TRADES')">Transakcje (__TRADES_COUNT__)</button>
  <button id="btnSkipped" class="mode-btn" onclick="setMode('SKIPPED')">Odrzucone (__SKIPPED_COUNT__)</button>
  <select id="reasonFilter" onchange="applyFilter()"></select>
  <select id="biasFilter" onchange="applyFilter()">
    <option value="ALL">Wszystkie Daily Bias</option>
    <option value="BULLISH">Tylko BULLISH Bias</option>
    <option value="BEARISH">Tylko BEARISH Bias</option>
    <option value="AVOID">Tylko AVOID (Inside/Outside)</option>
  </select>
  <button onclick="prevItem()">&#8592; Poprz. (A)</button>
  <select id="tradeSelect" onchange="selectItem(this.value)"></select>
  <button onclick="nextItem()">Nast. (D) &#8594;</button>
  <button class="secondary" onclick="resetView()">Auto-Fit (R)</button>
  <button class="secondary" onclick="toggleFullSession()" id="zoomBtn">Cała Sesja M1</button>
  <button class="secondary" onclick="toggleSplitScreen()" id="splitBtn">Układ: 50/50</button>
  <div id="tradeInfo" class="stat-box">Wybierz pozycję...</div>
</div>

<!-- PASEK KONTA $100K USD, LOTÓW, SLIPPAGE I PROWIZJI -->
<div id="accountBar" class="account-bar">
  <div class="acc-group" id="accTradeDetails"></div>
  <div class="acc-group" id="accPortfolioSummary"></div>
</div>

<div class="main-split">
  <!-- LEWA POŁOWA EKRANU (50%): WYKRES M1 INTRADAY 10:00 AM SETUP -->
  <div class="panel-half" id="leftPanel">
    <div class="panel-header">
      <span>1. WYKRES INTRADAY M1 (SETUP 10:00 AM OPEN + FIBO + POZYCJA)</span>
      <span id="m1HeaderSub" style="font-weight:400; color:#787b86;">Czas NY (EST/EDT)</span>
    </div>
    <div id="chart" class="chart-box"></div>
  </div>

  <!-- PRAWA POŁOWA EKRANU (50%): 1D DAILY BIAS LUB KRZYWA KAPITAŁU $100K -->
  <div class="panel-half" id="rightPanel">
    <div class="panel-header">
      <div class="header-tabs">
        <button id="tabBias" class="tab-btn active" onclick="setRightTab('BIAS')">1D Daily Bias</button>
        <button id="tabEquity" class="tab-btn" onclick="setRightTab('EQUITY')">Krzywa $100k (E)</button>
        <span id="rightPanelTitle" style="margin-left:4px;">2. WYKRES 1D DAILY BIAS</span>
      </div>
      <span id="biasHeaderBadge"></span>
    </div>
    <div id="biasLogicBox" class="bias-logic-box"></div>
    <div id="biasChart" class="chart-box"></div>
  </div>
</div>

<script>
const allTrades = __TRADES_JSON__;
const allSkipped = __SKIPPED_JSON__;
const candlesByDay = __CANDLES_JSON__;
const dailyContextByDate = __DAILY_CONTEXT_JSON__;
const accountMeta = __ACCOUNT_META_JSON__;

let currentMode = allTrades.length > 0 ? 'TRADES' : 'SKIPPED';
let activeList = [];
let currentIdx = 0;
let fullSessionView = false;
let splitScreenMode = true;
let rightPanelTab = 'BIAS'; // 'BIAS' lub 'EQUITY'

const sel = document.getElementById('tradeSelect');
const reasonSel = document.getElementById('reasonFilter');
const biasSel = document.getElementById('biasFilter');

if (!accountMeta.enabled) {
  document.getElementById('tabEquity').style.display = 'none';
}

function fmtUsd(val, withSign = false) {
  if (val === null || val === undefined || isNaN(val)) return '-';
  const num = Number(val);
  const absStr = Math.abs(num).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (num < 0) return `-$${absStr}`;
  return withSign ? `+$${absStr}` : `$${absStr}`;
}

function fmtUsdInt(val, withSign = false) {
  if (val === null || val === undefined || isNaN(val)) return '-';
  const num = Number(val);
  const absStr = Math.round(Math.abs(num)).toLocaleString('en-US');
  if (num < 0) return `-$${absStr}`;
  return withSign ? `+$${absStr}` : `$${absStr}`;
}

function setMode(mode) {
  currentMode = mode;
  document.getElementById('btnTrades').className = mode === 'TRADES' ? 'mode-btn active-trades' : 'mode-btn';
  document.getElementById('btnSkipped').className = mode === 'SKIPPED' ? 'mode-btn active-skipped' : 'mode-btn';
  populateReasonFilter();
  applyFilter();
}

function setRightTab(tab) {
  if (tab === 'EQUITY' && !accountMeta.enabled) return;
  rightPanelTab = tab;
  document.getElementById('tabBias').className = tab === 'BIAS' ? 'tab-btn active' : 'tab-btn';
  document.getElementById('tabEquity').className = tab === 'EQUITY' ? 'tab-btn active' : 'tab-btn';
  document.getElementById('rightPanelTitle').innerText =
    tab === 'BIAS' ? '2. WYKRES 1D DAILY BIAS (D-2 vs D-1)' : '2. KRZYWA KAPITAŁU $100K (NETTO vs BRUTTO)';
  renderRightPanel();
}

function populateReasonFilter() {
  const src = currentMode === 'TRADES' ? allTrades : allSkipped;
  const counts = {};
  src.forEach(item => {
    const r = item.Close_Reason || 'Inne';
    counts[r] = (counts[r] || 0) + 1;
  });
  reasonSel.innerHTML = '';
  const allOpt = document.createElement('option');
  allOpt.value = 'ALL';
  allOpt.text = `Wszystkie powody (${src.length})`;
  reasonSel.appendChild(allOpt);

  Object.keys(counts).sort((a, b) => counts[b] - counts[a]).forEach(r => {
    const opt = document.createElement('option');
    opt.value = r;
    opt.text = `${r} (${counts[r]})`;
    reasonSel.appendChild(opt);
  });
}

function applyFilter() {
  const src = currentMode === 'TRADES' ? allTrades : allSkipped;
  const filterVal = reasonSel.value;
  const biasVal = biasSel.value;

  activeList = src.filter(x => {
    const matchReason = filterVal === 'ALL' || (x.Close_Reason || 'Inne') === filterVal;
    const itemBias = x.Daily_Bias || (dailyContextByDate[x.Date_Str] ? dailyContextByDate[x.Date_Str].calc.bias : 'NEUTRAL');
    const matchBias = biasVal === 'ALL' || itemBias === biasVal;
    return matchReason && matchBias;
  });

  sel.innerHTML = '';
  activeList.forEach((tr, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    const itemBias = tr.Daily_Bias || (dailyContextByDate[tr.Date_Str] ? dailyContextByDate[tr.Date_Str].calc.bias : '');
    const bTag = itemBias ? ` [${itemBias}]` : '';
    if (currentMode === 'TRADES') {
      const pnlR = (tr.PnL_R !== undefined && tr.PnL_R !== null) ? `${tr.PnL_R > 0 ? '+' : ''}${Number(tr.PnL_R).toFixed(2)}R` : '';
      const usdTag = (tr.Net_PnL_USD !== undefined && tr.Net_PnL_USD !== null) ? ` / ${fmtUsdInt(tr.Net_PnL_USD, true)}` : '';
      const balTag = (tr.Balance_USD !== undefined && tr.Balance_USD !== null) ? ` | Bal: ${fmtUsdInt(tr.Balance_USD)}` : '';
      opt.text = `#${i+1} | ${tr.Entry_Date.slice(0,16)} | ${tr.Type}${bTag} | ${tr.Result} (${pnlR}${usdTag})${balTag}`;
    } else {
      const mPts = (tr.Manip_Pts !== undefined && tr.Manip_Pts !== null) ? ` | Manip:${Number(tr.Manip_Pts).toFixed(1)}p` : '';
      opt.text = `#${i+1} | ${tr.Date_Str} (${tr.Entry_Date.slice(11,16)})${bTag} | ${tr.Close_Reason}${mPts}`;
    }
    sel.appendChild(opt);
  });

  currentIdx = activeList.length > 0 ? activeList.length - 1 : 0;
  renderCurrent();
}

function toggleFullSession() {
  fullSessionView = !fullSessionView;
  document.getElementById('zoomBtn').innerText = fullSessionView ? 'Okno Wejścia M1' : 'Cała Sesja M1';
  renderCurrent();
}

function toggleSplitScreen() {
  splitScreenMode = !splitScreenMode;
  const leftP = document.getElementById('leftPanel');
  const rightP = document.getElementById('rightPanel');
  const btn = document.getElementById('splitBtn');
  if (splitScreenMode) {
    leftP.className = 'panel-half';
    rightP.className = 'panel-half';
    btn.innerText = 'Układ: 50/50';
  } else {
    leftP.className = 'panel-half full-width';
    rightP.className = 'panel-half hidden';
    btn.innerText = 'Pokaż 1D / Equity';
  }
  renderCurrent();
}

function resetView() {
  renderCurrent();
}

function renderAccountBar(tr) {
  const bar = document.getElementById('accountBar');
  if (!accountMeta.enabled || currentMode !== 'TRADES' || !tr || tr.Net_PnL_USD === undefined || tr.Net_PnL_USD === null) {
    bar.className = 'account-bar';
    return;
  }

  bar.className = 'account-bar visible';
  const netCls = tr.Net_PnL_USD > 0 ? 'win' : (tr.Net_PnL_USD < 0 ? 'loss' : 'be');
  const portCls = accountMeta.return_usd >= 0 ? 'win' : 'loss';
  const grossR = (tr.Gross_PnL_R !== undefined && tr.Gross_PnL_R !== null) ? Number(tr.Gross_PnL_R).toFixed(2) : Number(tr.PnL_R).toFixed(2);
  const netR = Number(tr.PnL_R).toFixed(2);
  const slipPts = (tr.Slippage_Spread_Pts !== undefined && tr.Slippage_Spread_Pts !== null) ? `${Number(tr.Slippage_Spread_Pts).toFixed(2)}p` : '-';

  document.getElementById('accTradeDetails').innerHTML = `
    <span class="acc-pill">Wolumen: <b>${Number(tr.Lots).toFixed(2)} lot</b> | Ryzyko: <b>${fmtUsd(tr.Risk_USD)}</b></span>
    <span class="acc-pill">Brutto: <b>${fmtUsd(tr.Gross_PnL_USD, true)}</b> (${Number(grossR) > 0 ? '+' : ''}${grossR}R)</span>
    <span class="acc-pill">Koszty: <span class="loss">-${fmtUsd(tr.Total_Cost_USD)}</span> <span class="muted">(Slip/Spr ${slipPts}: -${fmtUsd(tr.Slippage_Spread_USD)} | Prow: -${fmtUsd(tr.Commission_USD)})</span></span>
    <span class="acc-pill">Netto: <span class="${netCls}">${fmtUsd(tr.Net_PnL_USD, true)} (${Number(netR) > 0 ? '+' : ''}${netR}R)</span></span>
    <span class="acc-pill">Saldo: <b>${fmtUsd(tr.Balance_USD)}</b> <span class="muted">(DD: -${Number(tr.Drawdown_Pct || 0).toFixed(2)}%)</span></span>
  `;

  document.getElementById('accPortfolioSummary').innerHTML = `
    <span class="acc-pill">Portfel: <b>${fmtUsdInt(accountMeta.initial_balance)}</b> &rarr; <span class="${portCls}">${fmtUsdInt(accountMeta.final_balance)} (${accountMeta.return_pct >= 0 ? '+' : ''}${accountMeta.return_pct}%)</span> | Max DD: <span class="loss">-${accountMeta.max_dd_pct}%</span> | Koszty razem: <span class="loss">-${fmtUsdInt(accountMeta.total_cost_usd)}</span></span>
  `;
}

function renderEquityCurveChart(selectedTrade) {
  const logicBox = document.getElementById('biasLogicBox');
  const badgeEl = document.getElementById('biasHeaderBadge');

  const retCls = accountMeta.return_usd >= 0 ? 'badge-bull' : 'badge-bear';
  badgeEl.innerHTML = `<span class="${retCls}">${fmtUsd(accountMeta.final_balance)} (${accountMeta.return_pct >= 0 ? '+' : ''}${accountMeta.return_pct}%)</span>`;

  logicBox.innerHTML = `
    <div class="logic-grid">
      <div class="logic-card">
        <span class="lbl">Zysk Netto vs Brutto</span>
        <span class="${accountMeta.return_usd >= 0 ? 'win' : 'loss'}">${fmtUsd(accountMeta.return_usd, true)} (${accountMeta.net_r >= 0 ? '+' : ''}${accountMeta.net_r}R)</span>
        <span class="muted"> | Brutto: ${accountMeta.gross_r >= 0 ? '+' : ''}${accountMeta.gross_r}R</span>
      </div>
      <div class="logic-card">
        <span class="lbl">Łączne Koszty Egzekucji</span>
        <span class="loss">-${fmtUsd(accountMeta.total_cost_usd)}</span>
        <span class="muted"> (Slip/Spr: -${fmtUsdInt(accountMeta.total_slip_usd)} | Prow: -${fmtUsdInt(accountMeta.total_comm_usd)})</span>
      </div>
      <div class="logic-card">
        <span class="lbl">Maksymalne Obsunięcie (Max DD)</span>
        <span class="loss">-${fmtUsd(accountMeta.max_dd_usd)} (-${accountMeta.max_dd_pct}%)</span>
        <span class="muted"> | Kliknij punkt, aby przejść do tradu</span>
      </div>
    </div>
  `;

  const xDates = allTrades.map(t => t.Entry_Date);
  const netBalances = allTrades.map(t => t.Balance_USD);

  // Skumulowane saldo Brutto (bez kosztów, przy tej samej wielkości lotów)
  let runningGross = accountMeta.initial_balance;
  const grossBalances = allTrades.map(t => {
    runningGross += Number(t.Gross_PnL_USD || 0);
    return Math.round(runningGross * 100) / 100;
  });

  const hoverTexts = allTrades.map((t, i) =>
    `#${i+1} | ${t.Entry_Date}<br>${t.Type} (${t.Result})<br>Netto: ${fmtUsd(t.Net_PnL_USD, true)} (${Number(t.PnL_R).toFixed(2)}R)<br>Koszt: -${fmtUsd(t.Total_Cost_USD)}<br>Saldo: ${fmtUsd(t.Balance_USD)}<br>DD: -${Number(t.Drawdown_Pct || 0).toFixed(2)}%`
  );

  const traceGross = {
    x: xDates,
    y: grossBalances,
    type: 'scatter',
    mode: 'lines',
    name: 'Brutto (bez kosztów)',
    line: { color: '#787b86', width: 1.5, dash: 'dot' },
    hoverinfo: 'skip'
  };

  const traceNet = {
    x: xDates,
    y: netBalances,
    text: hoverTexts,
    hoverinfo: 'text',
    type: 'scatter',
    mode: 'lines+markers',
    name: 'Netto (po kosztach)',
    line: { color: '#089981', width: 2.2 },
    marker: { size: 5, color: allTrades.map(t => t.Net_PnL_USD > 0 ? '#089981' : '#f23645') }
  };

  const traces = [traceGross, traceNet];

  if (selectedTrade && selectedTrade.Balance_USD !== undefined && selectedTrade.Balance_USD !== null) {
    traces.push({
      x: [selectedTrade.Entry_Date],
      y: [selectedTrade.Balance_USD],
      type: 'scatter',
      mode: 'markers',
      name: 'Wybrany Trade',
      marker: { size: 12, color: '#ffeb3b', symbol: 'diamond', line: { color: '#131722', width: 2 } },
      hoverinfo: 'skip'
    });
  }

  const layoutEq = {
    dragmode: 'pan',
    template: 'plotly_dark',
    paper_bgcolor: '#131722',
    plot_bgcolor: '#131722',
    margin: { l: 16, r: 78, t: 16, b: 42 },
    legend: { orientation: 'h', y: 1.02, x: 0.01, font: { size: 11 } },
    xaxis: {
      gridcolor: '#1e222d',
      linecolor: '#2a2e39',
      fixedrange: false
    },
    yaxis: {
      side: 'right',
      tickprefix: '$',
      gridcolor: '#1e222d',
      linecolor: '#2a2e39',
      fixedrange: false
    },
    shapes: [{
      type: 'line', xref: 'paper', x0: 0, x1: 1,
      y0: accountMeta.initial_balance, y1: accountMeta.initial_balance,
      line: { color: '#2962ff', width: 1, dash: 'dash' }
    }]
  };

  Plotly.newPlot('biasChart', traces, layoutEq, { scrollZoom: true, displayModeBar: true, responsive: true }).then(gd => {
    gd.on('plotly_click', data => {
      if (!data || !data.points || data.points.length === 0) return;
      const pt = data.points[0];
      if (pt.curveNumber !== 1) return;
      const clickedDate = pt.x;
      const foundIdx = activeList.findIndex(item => item.Entry_Date === clickedDate);
      if (foundIdx !== -1) {
        currentIdx = foundIdx;
        renderCurrent();
      } else if (currentMode !== 'TRADES') {
        setMode('TRADES');
        const idx2 = activeList.findIndex(item => item.Entry_Date === clickedDate);
        if (idx2 !== -1) {
          currentIdx = idx2;
          renderCurrent();
        }
      }
    });
  });
}

function renderDailyBiasChart(tr) {
  const ctx = dailyContextByDate[tr.Date_Str];
  const logicBox = document.getElementById('biasLogicBox');
  const badgeEl = document.getElementById('biasHeaderBadge');

  if (!ctx || !ctx.bars || ctx.bars.length === 0) {
    badgeEl.innerHTML = `<span class="badge-neutral">BRAK DANYCH 1D</span>`;
    logicBox.innerHTML = `<span class="loss">Brak zagregowanych świec 1D dla daty ${tr.Date_Str}</span>`;
    Plotly.purge('biasChart');
    return;
  }

  const c = ctx.calc;
  let badgeCls = 'badge-neutral';
  if (c.bias === 'BULLISH') badgeCls = 'badge-bull';
  else if (c.bias === 'BEARISH') badgeCls = 'badge-bear';
  else if (c.bias === 'AVOID') badgeCls = 'badge-avoid';

  const alignedTag = tr.Bias_Aligned ? ` | ${tr.Bias_Aligned}` : '';
  badgeEl.innerHTML = `<span class="${badgeCls}">${c.pattern}${alignedTag}</span>`;

  if (c.h1 === null) {
    logicBox.innerHTML = `<div><b>${c.pattern}</b>: ${c.rule_desc}</div>`;
  } else {
    const bhStr = c.broke_high
      ? `<span class="win">TAK (+${c.high_diff.toFixed(1)} pkt nad H1)</span>`
      : `<span style="color:#9e9e9e;">NIE (H2=${c.h2} &le; H1=${c.h1})</span>`;

    const blStr = c.broke_low
      ? `<span class="loss">TAK (-${c.low_diff.toFixed(1)} pkt pod L1)</span>`
      : `<span style="color:#9e9e9e;">NIE (L2=${c.l2} &ge; L1=${c.l1})</span>`;

    let c2RelStr = '';
    if (c.c2 > c.h1) {
      c2RelStr = `<span class="win">C2 (${c.c2}) &gt; H1 (${c.h1}) [Wybicie górą]</span>`;
    } else if (c.c2 < c.l1) {
      c2RelStr = `<span class="loss">C2 (${c.c2}) &lt; L1 (${c.l1}) [Wybicie dołem]</span>`;
    } else {
      c2RelStr = `<span class="be">Wewnątrz zakresu L1..H1 (${c.l1} &le; ${c.c2} &le; ${c.h1})</span>`;
    }

    logicBox.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
        <div><b>Świeca D-2 (${c.d2_date}):</b> H1 = <b>${c.h1}</b> | L1 = <b>${c.l1}</b></div>
        <div><b>Świeca D-1 (${c.d1_date}):</b> H2 = <b>${c.h2}</b> | L2 = <b>${c.l2}</b> | C2 = <b>${c.c2}</b> <span class="muted">[${c.agg_mode || '1D'}]</span></div>
      </div>
      <div class="logic-grid">
        <div class="logic-card">
          <span class="lbl">1. Wybicie szczytu D-2 (H2 &gt; H1)</span>
          ${bhStr}
        </div>
        <div class="logic-card">
          <span class="lbl">2. Wybicie dołka D-2 (L2 &lt; L1)</span>
          ${blStr}
        </div>
        <div class="logic-card">
          <span class="lbl">3. Pozycja zamknięcia D-1 (C2)</span>
          ${c2RelStr}
        </div>
      </div>
      <div class="code-rule-bar">
        <b>Warunek 1D:</b> <code>${c.rule_id}</code> &rarr; <b>${c.rule_desc}</b><br>
        <span style="color:#ffeb3b;"><b>Kontekst D0 (${tr.Date_Str}):</b> ${c.action_desc}${tr.Bias_Aligned ? ' | Ten trade: ' + tr.Type + ' (' + tr.Bias_Aligned + ')' : ''}</span>
      </div>
    `;
  }

  const bars = ctx.bars;
  const xVals = bars.map((_, idx) => idx);
  const tickTexts = bars.map(b => {
    if (b.rel === -2) return `<b>★ D-2</b><br>${b.date}`;
    if (b.rel === -1) return `<b>★ D-1</b><br>${b.date}`;
    if (b.rel === 0) return `<b>D0 (DZIŚ)</b><br>${b.date}`;
    return `${b.role}<br>${b.date}`;
  });

  const idxD2 = bars.findIndex(b => b.rel === -2);
  const idxD1 = bars.findIndex(b => b.rel === -1);
  const idxD0 = bars.findIndex(b => b.rel === 0);

  const trace1D = {
    x: xVals,
    open: bars.map(b => b.o),
    high: bars.map(b => b.h),
    low: bars.map(b => b.l),
    close: bars.map(b => b.c),
    text: bars.map(b => `${b.role} (${b.date})<br>O: ${b.o}<br>H: ${b.h}<br>L: ${b.l}<br>C: ${b.c}`),
    hoverinfo: 'text',
    type: 'candlestick',
    name: 'NQ 1D',
    increasing: {line: {color: '#089981', width: 2}, fillcolor: 'rgba(8, 153, 129, 0.75)'},
    decreasing: {line: {color: '#f23645', width: 2}, fillcolor: 'rgba(242, 54, 69, 0.75)'}
  };

  const shapes = [];
  const annotations = [];
  const allPrices = [];
  bars.forEach(b => { allPrices.push(b.h, b.l); });

  if (idxD0 !== -1) {
    shapes.push({
      type: 'rect', xref: 'x', yref: 'paper',
      x0: idxD0 - 0.42, x1: idxD0 + 0.42, y0: 0, y1: 1,
      fillcolor: 'rgba(41, 98, 255, 0.07)', line: {color: 'rgba(41, 98, 255, 0.35)', width: 1, dash: 'dot'}
    });
  }

  if (idxD2 !== -1 && idxD1 !== -1 && c.h1 !== null) {
    shapes.push({
      type: 'rect',
      x0: idxD2 - 0.38, x1: idxD1 + 0.42,
      y0: c.l1, y1: c.h1,
      fillcolor: 'rgba(158, 158, 158, 0.10)',
      line: {width: 0}
    });

    shapes.push({
      type: 'line',
      x0: idxD2 - 0.38, x1: (idxD0 !== -1 ? idxD0 + 0.15 : idxD1 + 0.45),
      y0: c.h1, y1: c.h1,
      line: {color: '#00bcd4', width: 2, dash: 'dash'}
    });
    annotations.push({
      x: idxD2, y: c.h1,
      text: `<b>H1 (D-2): ${c.h1}</b>`,
      showarrow: false, yshift: 12,
      bgcolor: 'rgba(0, 188, 212, 0.88)', borderpad: 3,
      font: {color: '#131722', size: 11}
    });

    shapes.push({
      type: 'line',
      x0: idxD2 - 0.38, x1: (idxD0 !== -1 ? idxD0 + 0.15 : idxD1 + 0.45),
      y0: c.l1, y1: c.l1,
      line: {color: '#ff9800', width: 2, dash: 'dash'}
    });
    annotations.push({
      x: idxD2, y: c.l1,
      text: `<b>L1 (D-2): ${c.l1}</b>`,
      showarrow: false, yshift: -12,
      bgcolor: 'rgba(255, 152, 0, 0.88)', borderpad: 3,
      font: {color: '#131722', size: 11}
    });

    if (c.broke_high) {
      const isSweepH = c.c2 <= c.h1;
      shapes.push({
        type: 'rect',
        x0: idxD1 - 0.30, x1: idxD1 + 0.30,
        y0: c.h1, y1: c.h2,
        fillcolor: isSweepH ? 'rgba(242, 54, 69, 0.32)' : 'rgba(8, 153, 129, 0.28)',
        line: {color: isSweepH ? '#f23645' : '#089981', width: 1.5}
      });
      annotations.push({
        x: idxD1, y: c.h2,
        text: isSweepH ? `<b>SWEEP H1 (+${c.high_diff}p)</b>` : `<b>Wybicie H1 (+${c.high_diff}p)</b>`,
        showarrow: true, arrowhead: 2, ax: 0, ay: -24,
        bgcolor: isSweepH ? '#f23645' : '#089981', borderpad: 3,
        font: {color: '#ffffff', size: 10.5}
      });
    }

    if (c.broke_low) {
      const isSweepL = c.c2 >= c.l1;
      shapes.push({
        type: 'rect',
        x0: idxD1 - 0.30, x1: idxD1 + 0.30,
        y0: c.l2, y1: c.l1,
        fillcolor: isSweepL ? 'rgba(8, 153, 129, 0.32)' : 'rgba(242, 54, 69, 0.28)',
        line: {color: isSweepL ? '#089981' : '#f23645', width: 1.5}
      });
      annotations.push({
        x: idxD1, y: c.l2,
        text: isSweepL ? `<b>SWEEP L1 (-${c.low_diff}p)</b>` : `<b>Wybicie L1 (-${c.low_diff}p)</b>`,
        showarrow: true, arrowhead: 2, ax: 0, ay: 24,
        bgcolor: isSweepL ? '#089981' : '#f23645', borderpad: 3,
        font: {color: '#ffffff', size: 10.5}
      });
    }

    annotations.push({
      x: idxD1, y: c.c2,
      text: `<b>Close D-1 (C2 = ${c.c2})</b>`,
      showarrow: true, arrowhead: 2, ax: 62, ay: 0,
      bgcolor: '#ffeb3b', borderpad: 3,
      font: {color: '#131722', size: 11}
    });
  }

  const open10 = (tr.Open_10AM !== undefined && tr.Open_10AM !== null) ? tr.Open_10AM : tr.Entry_Price;
  if (idxD0 !== -1 && open10 !== undefined && open10 !== null) {
    shapes.push({
      type: 'line',
      x0: idxD0 - 0.42, x1: idxD0 + 0.42,
      y0: open10, y1: open10,
      line: {color: '#2962ff', width: 2.5}
    });
    annotations.push({
      x: idxD0, y: open10,
      text: `<b>10:00 Open (${open10})</b>`,
      showarrow: true, arrowhead: 2, ax: 55, ay: 0,
      bgcolor: '#2962ff', borderpad: 3,
      font: {color: '#ffffff', size: 10.5}
    });
  }

  const yMin = Math.min(...allPrices);
  const yMax = Math.max(...allPrices);
  const pad = Math.max(20, (yMax - yMin) * 0.14);

  const layout1D = {
    dragmode: 'pan',
    template: 'plotly_dark',
    paper_bgcolor: '#131722',
    plot_bgcolor: '#131722',
    margin: {l: 12, r: 68, t: 15, b: 48},
    xaxis: {
      type: 'linear',
      tickmode: 'array',
      tickvals: xVals,
      ticktext: tickTexts,
      range: [-0.6, bars.length - 0.2],
      rangeslider: {visible: false},
      gridcolor: '#1e222d',
      linecolor: '#2a2e39',
      fixedrange: false
    },
    yaxis: {
      side: 'right',
      range: [yMin - pad, yMax + pad],
      gridcolor: '#1e222d',
      linecolor: '#2a2e39',
      showspikes: true,
      spikemode: 'across',
      spikecolor: '#787b86',
      spikethickness: 1,
      fixedrange: false
    },
    shapes: shapes,
    annotations: annotations
  };

  Plotly.newPlot('biasChart', [trace1D], layout1D, {scrollZoom: true, displayModeBar: true, responsive: true});
}

function renderRightPanel() {
  if (!splitScreenMode || activeList.length === 0) return;
  const tr = activeList[currentIdx];
  if (rightPanelTab === 'EQUITY' && accountMeta.enabled) {
    renderEquityCurveChart(tr);
  } else {
    renderDailyBiasChart(tr);
  }
}

function renderCurrent() {
  if (activeList.length === 0) {
    document.getElementById('tradeInfo').innerHTML = `<span class="loss">Brak pozycji dla wybranego filtra</span>`;
    document.getElementById('accountBar').className = 'account-bar';
    Plotly.purge('chart');
    Plotly.purge('biasChart');
    return;
  }
  if (currentIdx < 0) currentIdx = 0;
  if (currentIdx >= activeList.length) currentIdx = activeList.length - 1;
  sel.value = currentIdx;

  const tr = activeList[currentIdx];

  renderAccountBar(tr);
  renderRightPanel();

  const dayCandles = candlesByDay[tr.Date_Str];
  if (!dayCandles) {
    document.getElementById('tradeInfo').innerHTML = `<span class="loss">Brak świec M1 w bazie dla daty ${tr.Date_Str}</span>`;
    return;
  }

  const open10 = (tr.Open_10AM !== undefined && tr.Open_10AM !== null) ? tr.Open_10AM : tr.Entry_Price;
  const manipVal = tr.Manip_Ext;
  const manipPts = (tr.Manip_Pts !== undefined && tr.Manip_Pts !== null) ? Number(tr.Manip_Pts).toFixed(1) : (manipVal ? Math.abs(manipVal - open10).toFixed(1) : '0.0');
  const fibInfo = (tr.Fib_10AM_Pct !== undefined && tr.Fib_10AM_Pct !== null) ? ` | 10AM Fibo: <b>${tr.Fib_10AM_Pct}%</b>` : '';
  const mt5Info = tr.MT5_Entry_Date ? ` (MT5: ${tr.MT5_Entry_Date.slice(11,16)})` : '';
  const biasStr = tr.Bias_Pattern ? ` | Bias: <b>${tr.Bias_Pattern}</b>` : '';

  document.getElementById('m1HeaderSub').innerHTML = `Data: <b>${tr.Date_Str}</b>${biasStr}`;

  const trace = {
    x: dayCandles.t,
    open: dayCandles.o,
    high: dayCandles.h,
    low: dayCandles.l,
    close: dayCandles.c,
    text: dayCandles.mt5.map(m => 'MT5: ' + m),
    type: 'candlestick',
    name: 'NQ M1',
    increasing: {line: {color: '#089981', width: 1}, fillcolor: '#089981'},
    decreasing: {line: {color: '#f23645', width: 1}, fillcolor: '#f23645'}
  };

  const t10 = tr.Date_Str + ' 10:00:00';
  const tExit = tr.Exit_Date || (tr.Date_Str + ' 12:00:00');
  const shapes = [];
  const annotations = [];

  if (tr.Fib_50 !== undefined && tr.Fib_50 !== null && tr.Fib_79 !== undefined && tr.Fib_79 !== null) {
    shapes.push({
      type: 'rect', x0: t10, x1: tr.Entry_Date, y0: tr.Fib_50, y1: tr.Fib_79,
      fillcolor: 'rgba(156, 39, 176, 0.16)', line: {color: '#ab47bc', width: 1, dash: 'dot'}
    });
  }

  if (manipVal !== undefined && manipVal !== null) {
    shapes.push({
      type: 'line', x0: t10, x1: tr.Entry_Date, y0: manipVal, y1: manipVal,
      line: {color: '#ff9800', width: 1.5, dash: 'dash'}
    });
    annotations.push({
      x: t10, y: manipVal,
      text: `<b>Manipulacja: ${manipVal} (${manipPts} pkt)</b>`,
      showarrow: false, xanchor: 'left', yshift: manipVal >= open10 ? 11 : -11,
      bgcolor: 'rgba(255, 152, 0, 0.85)', borderpad: 2,
      font: {color: '#131722', size: 11}
    });
  }

  if (tr.Reversal_Ext !== undefined && tr.Reversal_Ext !== null) {
    shapes.push({
      type: 'line', x0: t10, x1: tr.Entry_Date, y0: tr.Reversal_Ext, y1: tr.Reversal_Ext,
      line: {color: '#29b6f6', width: 1, dash: 'dash'}
    });
    annotations.push({
      x: t10, y: tr.Reversal_Ext,
      text: `0% Fib Odwrócenie (${tr.Reversal_Ext})`,
      showarrow: false, xanchor: 'left', yshift: tr.Reversal_Ext < open10 ? -10 : 10,
      font: {color: '#29b6f6', size: 11}
    });
  }

  if (open10 !== undefined && open10 !== null) {
    const lineEnd = currentMode === 'TRADES' ? tExit : (tr.Date_Str + ' 11:15:00');
    shapes.push({
      type: 'line', x0: t10, x1: lineEnd, y0: open10, y1: open10,
      line: {color: '#2962ff', width: 2, dash: 'dash'}
    });
    annotations.push({
      x: t10, y: open10, text: `10:00 Open (${open10})`,
      showarrow: true, arrowhead: 2, ax: -45, ay: -20, font: {color: '#2962ff', size: 11}
    });
  }

  let visPrices = [open10];
  if (manipVal !== null && manipVal !== undefined) visPrices.push(manipVal);
  if (tr.Reversal_Ext !== null && tr.Reversal_Ext !== undefined) visPrices.push(tr.Reversal_Ext);

  if (currentMode === 'TRADES') {
    const cls = tr.Result === 'WIN' ? 'win' : (tr.Result === 'BE' ? 'be' : 'loss');
    const slPts = (tr.Risk !== undefined && tr.Risk !== null) ? Number(tr.Risk).toFixed(1) : Math.abs(tr.SL - tr.Entry_Price).toFixed(1);
    const tp1Pts = tr.TP1 ? Math.abs(tr.TP1 - tr.Entry_Price).toFixed(1) : '';
    const tp7Pts = tr.TP ? Math.abs(tr.TP - tr.Entry_Price).toFixed(1) : '';
    const slModeInfo = tr.SL_Mode ? ` [${tr.SL_Mode}]` : '';
    const pnlRStr = `${tr.PnL_R > 0 ? '+' : ''}${Number(tr.PnL_R).toFixed(2)}R`;
    const usdSummary = (tr.Net_PnL_USD !== undefined && tr.Net_PnL_USD !== null) ? ` | ${fmtUsd(tr.Net_PnL_USD, true)}` : '';

    document.getElementById('tradeInfo').innerHTML =
      `<b>${tr.Type}</b> | NY: <b>${tr.Entry_Date.slice(11,16)}</b>${mt5Info} | Manip: <b>${manipPts}p</b> | Entry: <b>${tr.Entry_Price}</b> | SL: <b>${tr.SL}</b> (<span class="loss">-${slPts}p</span>${slModeInfo}) | TP: <b>${tr.TP}</b>${fibInfo} | <span class="${cls}">${tr.Result} (${pnlRStr}${usdSummary} | ${tr.Close_Reason})</span>`;

    shapes.push(
      { type: 'line', x0: tr.Entry_Date, x1: tExit, y0: tr.Entry_Price, y1: tr.Entry_Price, line: {color: '#ffeb3b', width: 2} },
      { type: 'line', x0: tr.Entry_Date, x1: tExit, y0: tr.SL, y1: tr.SL, line: {color: '#f23645', width: 1.5, dash: 'dot'} },
      { type: 'line', x0: tr.Entry_Date, x1: tExit, y0: tr.TP, y1: tr.TP, line: {color: '#089981', width: 1.5, dash: 'dot'} },
      { type: 'rect', x0: tr.Entry_Date, x1: tExit, y0: tr.Entry_Price, y1: tr.SL, fillcolor: 'rgba(242, 54, 69, 0.14)', line: {width: 0} },
      { type: 'rect', x0: tr.Entry_Date, x1: tExit, y0: tr.Entry_Price, y1: tr.TP, fillcolor: 'rgba(8, 153, 129, 0.12)', line: {width: 0} }
    );

    if (tr.Price_1R) {
      shapes.push({ type: 'line', x0: tr.Entry_Date, x1: tExit, y0: tr.Price_1R, y1: tr.Price_1R, line: {color: '#9e9e9e', width: 1, dash: 'dot'} });
    }
    if (tr.Price_2R) {
      shapes.push({ type: 'line', x0: tr.Entry_Date, x1: tExit, y0: tr.Price_2R, y1: tr.Price_2R, line: {color: '#ffeb3b', width: 1, dash: 'dot'} });
    }
    if (tr.TP1) {
      shapes.push({ type: 'line', x0: tr.Entry_Date, x1: tExit, y0: tr.TP1, y1: tr.TP1, line: {color: '#00e676', width: 1.5, dash: 'dash'} });
      annotations.push({
        x: tr.Entry_Date, y: tr.TP1,
        text: `<b>TP1: ${tr.TP1} (+${tp1Pts} pkt)</b>`,
        showarrow: false, xanchor: 'left', yshift: 0,
        bgcolor: 'rgba(0, 200, 83, 0.75)', borderpad: 2,
        font: {color: '#ffffff', size: 10.5}
      });
    }

    const slShift = tr.Type === 'SHORT' ? 12 : -12;
    const tpShift = tr.Type === 'SHORT' ? -12 : 12;
    const costNote = (tr.Total_Cost_USD !== undefined && tr.Total_Cost_USD !== null) ? `<br>Netto: ${fmtUsd(tr.Net_PnL_USD, true)} (Koszt: -${fmtUsd(tr.Total_Cost_USD)})` : '';

    annotations.push(
      {
        x: tr.Entry_Date, y: tr.SL,
        text: `<b>SL: ${tr.SL} (-${slPts} pkt)</b>`,
        showarrow: false, xanchor: 'left', yshift: slShift,
        bgcolor: 'rgba(242, 54, 69, 0.85)', borderpad: 3,
        font: {color: '#ffffff', size: 11}
      },
      {
        x: tr.Entry_Date, y: tr.TP,
        text: `<b>TP: ${tr.TP} (+${tp7Pts} pkt)</b>`,
        showarrow: false, xanchor: 'left', yshift: tpShift,
        bgcolor: 'rgba(8, 153, 129, 0.85)', borderpad: 3,
        font: {color: '#ffffff', size: 11}
      },
      {
        x: tExit, y: tr.Exit_Price,
        text: `<b>Wyjście: ${tr.Close_Reason} (${pnlRStr})</b>${costNote}`,
        showarrow: true, arrowhead: 2, ax: 45, ay: 0,
        bgcolor: '#1e222d', bordercolor: '#787b86', borderpad: 3,
        font: {color: '#ffffff', size: 11}
      }
    );

    visPrices.push(tr.Entry_Price, tr.SL, tr.TP1 || tr.Entry_Price, tr.Exit_Price || tr.Entry_Price);
  } else {
    document.getElementById('tradeInfo').innerHTML =
      `<span class="skip">ODRZUCONO: ${tr.Close_Reason}</span> | Godz.: <b>${tr.Entry_Date.slice(11,16)}</b>${mt5Info} | Kierunek: <b>${tr.Type}</b> | 10AM Open: <b>${open10}</b> | Manip: <b>${manipVal} (${manipPts}p)</b>${fibInfo}`;

    shapes.push({
      type: 'line', x0: tr.Entry_Date, x1: tr.Entry_Date, y0: Math.min(...dayCandles.l), y1: Math.max(...dayCandles.h),
      line: {color: '#ff9800', width: 1.5, dash: 'dot'}
    });
    annotations.push({
      x: tr.Entry_Date, y: open10,
      text: `<b>ODRZUCONO (${tr.Entry_Date.slice(11,16)}): ${tr.Close_Reason}</b>`,
      showarrow: true, arrowhead: 2, ax: 0, ay: -35,
      bgcolor: 'rgba(230, 81, 0, 0.9)', borderpad: 4,
      font: {color: '#ffffff', size: 11}
    });
  }

  let xStart = tr.Date_Str + ' 09:45:00';
  let xEnd = tr.Date_Str + ' 12:00:00';
  if (fullSessionView || (currentMode === 'TRADES' && tExit > xEnd)) {
    xEnd = tr.Date_Str + ' 16:00:00';
  }

  for (let i = 0; i < dayCandles.t.length; i++) {
    if (dayCandles.t[i] >= xStart && dayCandles.t[i] <= xEnd) {
      visPrices.push(dayCandles.h[i], dayCandles.l[i]);
    }
  }
  let yMin = Math.min(...visPrices);
  let yMax = Math.max(...visPrices);
  let pad = Math.max(5, (yMax - yMin) * 0.08);

  const layout = {
    dragmode: 'pan',
    template: 'plotly_dark',
    paper_bgcolor: '#131722',
    plot_bgcolor: '#131722',
    margin: {l: 12, r: 68, t: 15, b: 48},
    xaxis: {
      rangeslider: {visible: false},
      range: [xStart, xEnd],
      gridcolor: '#1e222d',
      linecolor: '#2a2e39',
      showspikes: true,
      spikemode: 'across',
      spikesnap: 'cursor',
      spikecolor: '#787b86',
      spikethickness: 1,
      fixedrange: false
    },
    yaxis: {
      side: 'right',
      range: [yMin - pad, yMax + pad],
      gridcolor: '#1e222d',
      linecolor: '#2a2e39',
      showspikes: true,
      spikemode: 'across',
      spikesnap: 'cursor',
      spikecolor: '#787b86',
      spikethickness: 1,
      fixedrange: false
    },
    shapes: shapes,
    annotations: annotations
  };

  Plotly.newPlot('chart', [trace], layout, {scrollZoom: true, displayModeBar: true, responsive: true});
}

function prevItem() { if (currentIdx > 0) { currentIdx--; renderCurrent(); } }
function nextItem() { if (currentIdx < activeList.length - 1) { currentIdx++; renderCurrent(); } }
function selectItem(val) { currentIdx = parseInt(val); renderCurrent(); }

document.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') prevItem();
  if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') nextItem();
  if (e.key === 'r' || e.key === 'R') resetView();
  if ((e.key === 'e' || e.key === 'E') && accountMeta.enabled) {
    setRightTab(rightPanelTab === 'BIAS' ? 'EQUITY' : 'BIAS');
  }
});

setMode(currentMode);
</script>
</body>
</html>"""

        html_content = (
            html_template
            .replace("__TRADES_COUNT__", str(len(trades_list)))
            .replace("__SKIPPED_COUNT__", str(len(skipped_list)))
            .replace("__TRADES_JSON__", json.dumps(trades_list))
            .replace("__SKIPPED_JSON__", json.dumps(skipped_list))
            .replace("__CANDLES_JSON__", json.dumps(candles_by_day))
            .replace("__DAILY_CONTEXT_JSON__", json.dumps(daily_context_filtered))
            .replace("__ACCOUNT_META_JSON__", json.dumps(account_meta))
        )

        out_file = os.path.join(os.getcwd(), "powell_inspector.html")
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(html_content)
        print("3. Gotowe! Odśwież powell_inspector.html w przeglądarce (F5).")

    except Exception:
        print("\n[BŁĄD KRYTYCZNY]:")
        print(traceback.format_exc())


if __name__ == "__main__":
    build_html_inspector()