import sqlite3
import time
import os
import csv
import json
import math
import itertools
from statistics import NormalDist
from dataclasses import dataclass, replace
from typing import Optional, List, Dict, Tuple, Any
from collections import Counter
import pandas as pd
import numpy as np

OPTIMIZATION_GRID: Dict[str, List[Any]] = {
    "min_manip_pts": [10.0, 12.0, 14.0],
    "fib_min": [0.40, 0.50],
    "fib_max": [0.79],
    "fib_reject_level": [0.0, 0.25],
    "min_sl_pts": [25.0],
    "default_sl_pts": [30.0],
    "final_tp_r": [3.0, 3.5, 4.0],
    "setup_end_min": [0, 30],
    "use_chop_filter": [False, True],
    "require_clean_prev_bar": [False, True],
    "bias_filter_mode": ["OFF", "SKIP_TOXIC_ONLY", "QUANT_OPTIMAL", "CLASSIC_GUIDE"],
    "mgmt_mode": ["CLASSIC", "BE_1R", "PARTIAL_3R_7R"],
}

EULER_GAMMA = 0.5772156649015329


@dataclass
class BacktestConfig:
    run_optimization: bool = True
    min_trades_for_ranking: int = 25
    top_n_results: int = 15

    export_csv_path: str = "optimization_results_quant.csv"
    export_matrix_csv_path: str = "quant_daily_returns_matrix.csv"
    export_matrix_npz_path: str = "quant_daily_returns_matrix.npz"
    export_meta_json_path: str = "quant_metadata.json"
    save_matrix_csv: bool = True
    save_matrix_npz: bool = True

    export_best_trades_csv: bool = True
    best_trades_csv_path: str = "best_strategy_trades.csv"

    db_path: str = "nasdaq_data.db"
    source_table: str = "intraday_1m"
    target_table: str = "powell_trades"
    skipped_table: str = "powell_skipped"

    show_advanced_stats: bool = True
    months_to_display: int = 24

    min_manip_pts: float = 12.0
    max_manip_pts: float = 9999.0

    fib_min: float = 0.40
    fib_max: float = 0.79
    use_fib_escape_filter: bool = True
    fib_touch_level: float = 0.50
    fib_reject_level: float = 0.0

    use_dynamic_sl: bool = True
    min_sl_pts: float = 25.0
    default_sl_pts: float = 30.0
    max_sl_pts: float = 35.0
    sl_buffer_pts: float = 3.0

    final_tp_r: float = 3.5
    setup_end_hour: int = 11
    setup_end_min: int = 30

    use_chop_filter: bool = False
    max_chop_bars: int = 8
    require_clean_prev_bar: bool = False
    mgmt_mode: str = "CLASSIC"

    require_true_manip_extremum: bool = True
    pre_10am_lookback_bars: int = 3

    bias_filter_mode: str = "QUANT_OPTIMAL"
    skip_toxic_sweep_pdl: bool = True
    block_short_on_close_above_pdh: bool = True
    skip_avoid_bias_days: bool = False
    allow_neutral_bias: bool = True

    allow_direction_flips: bool = False
    max_direction_flips: int = 2
    entry_offset_pts: float = 0.0
    freeze_rev_on_fib50: bool = True

    tp_in_points: bool = False
    use_break_even: bool = False
    use_partial_tp: bool = False
    partial_close_pct: float = 0.50

    be_trigger_r: float = 1.0
    be_offset_r: float = 0.0
    partial_tp_r: float = 3.0
    trail_sl_after_tp1_r: float = 2.0

    be_trigger_pts: float = 30.0
    be_offset_pts: float = 0.0
    partial_tp_pts: float = 90.0
    trail_sl_after_tp1_pts: float = 60.0
    final_tp_pts: float = 105.0

    anchor_hour: int = 10
    anchor_min: int = 0

    use_1h_no_profit_exit: bool = False
    no_profit_timeout_min: int = 60

    use_max_duration_exit: bool = False
    max_trade_duration_min: int = 210

    session_close_hour: int = 15
    session_close_min: int = 59


@dataclass
class DayFast:
    ny_date: Any
    valid: bool
    skip_reason: str = ""
    open_10am: float = 0.0
    pre_low: float = 0.0
    pre_high: float = 0.0
    pre_trend: str = "NONE"
    daily_bias: str = "NEUTRAL"
    bias_pattern: str = "Brak (początek bazy)"
    d2_info: str = ""
    d1_info: str = ""
    n_bars: int = 0
    opens: Optional[np.ndarray] = None
    highs: Optional[np.ndarray] = None
    lows: Optional[np.ndarray] = None
    closes: Optional[np.ndarray] = None
    hours: Optional[np.ndarray] = None
    minutes: Optional[np.ndarray] = None
    ny_times: Optional[np.ndarray] = None
    mt5_times: Optional[np.ndarray] = None


def apply_mgmt_mode(cfg: BacktestConfig) -> BacktestConfig:
    if cfg.mgmt_mode == "CLASSIC":
        return replace(cfg, use_break_even=False, use_partial_tp=False, use_1h_no_profit_exit=False, use_max_duration_exit=False)
    elif cfg.mgmt_mode == "BE_1R":
        return replace(cfg, use_break_even=True, use_partial_tp=False, use_1h_no_profit_exit=False, use_max_duration_exit=False)
    elif cfg.mgmt_mode == "PARTIAL_3R_7R":
        return replace(
            cfg,
            use_break_even=True,
            use_partial_tp=True,
            partial_tp_r=3.0,
            trail_sl_after_tp1_r=2.0,
            final_tp_r=max(cfg.final_tp_r, 7.0),
            use_1h_no_profit_exit=False,
            use_max_duration_exit=False,
        )
    elif cfg.mgmt_mode == "TIME_EXIT":
        return replace(cfg, use_break_even=False, use_partial_tp=False, use_1h_no_profit_exit=True, use_max_duration_exit=True)
    return cfg


def classify_daily_bias_from_2_days(d2: Dict, d1: Dict) -> Tuple[str, str]:
    h1, l1 = float(d2["High"]), float(d2["Low"])
    h2, l2, c2 = float(d1["High"]), float(d1["Low"]), float(d1["Close"])

    broke_high = h2 > h1
    broke_low = l2 < l1

    if c2 > h1:
        return "BULLISH", "BULLISH (Close > PDH)"
    if c2 < l1:
        return "BEARISH", "BEARISH (Close < PDL)"
    if broke_high and broke_low:
        return "AVOID", "AVOID (Outside Sweep Both)"
    if not broke_high and not broke_low:
        return "AVOID", "AVOID (Inside Bar)"
    if broke_high and not broke_low and c2 <= h1:
        return "BEARISH", "BEARISH (Sweep PDH)"
    if broke_low and not broke_high and c2 >= l1:
        return "BULLISH", "BULLISH (Sweep PDL)"

    return "NEUTRAL", "NEUTRAL"


def get_bias_alignment_label(trade_dir: str, daily_bias: str) -> str:
    if daily_bias in ("BULLISH", "BEARISH"):
        if (daily_bias == "BULLISH" and trade_dir == "LONG") or (daily_bias == "BEARISH" and trade_dir == "SHORT"):
            return "ZGODNE Z BIAS (With Bias)"
        return "PRZECIWNE DO BIAS (Counter-Bias)"
    elif daily_bias == "AVOID":
        return "DNI 'AVOID' (Oba kierunki)"
    return "NEUTRAL"


def resolve_allowed_directions(day: DayFast, cfg: BacktestConfig) -> Tuple[bool, bool, Optional[str]]:
    mode = cfg.bias_filter_mode.upper()

    if mode == "OFF":
        return True, True, None

    if cfg.skip_avoid_bias_days and day.daily_bias == "AVOID":
        return False, False, f"Pominięto dzień AVOID ({day.bias_pattern})"

    if not cfg.allow_neutral_bias and day.daily_bias == "NEUTRAL":
        return False, False, "Brak jednoznacznego Daily Bias (NEUTRAL)"

    if (mode in ("QUANT_OPTIMAL", "SKIP_TOXIC_ONLY") or cfg.skip_toxic_sweep_pdl) and day.bias_pattern == "BULLISH (Sweep PDL)":
        return False, False, "Pominięto toksyczny układ: BULLISH (Sweep PDL)"

    if mode == "QUANT_OPTIMAL":
        if cfg.block_short_on_close_above_pdh and day.bias_pattern == "BULLISH (Close > PDH)":
            return True, False, None
        return True, True, None

    if mode == "SKIP_TOXIC_ONLY":
        return True, True, None

    if mode == "CLASSIC_GUIDE":
        if day.daily_bias == "BULLISH":
            return True, False, None
        elif day.daily_bias == "BEARISH":
            return False, True, None
        return True, True, None

    return True, True, None


def convert_mt5_to_ny_time(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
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

    candidates = [
        ("MT5 Server (US DST: -7h, 17:00 MT5 = 10:00 NY)", cand_us_dst),
        ("MT5 Server (EU DST: Europe/Athens -> NY)", cand_eu_dst),
        ("Standard UTC -> America/New_York", cand_utc),
    ]

    selected_name, selected_series = candidates[0]
    for name, s in candidates:
        chk = df[s == "2026-10-16 10:00:00"]
        if not chk.empty and abs(float(chk.iloc[0]["Open"]) - 29633.60) < 5.0:
            selected_name, selected_series = name, s
            break

    df["Range_Pts"] = (df["High"] - df["Low"]).abs()
    trans_mask = (raw_dt.dt.month == 10) & (raw_dt.dt.day >= 25)
    if trans_mask.any():
        r_us = df.loc[trans_mask & (cand_us_dst.dt.hour == 9) & (cand_us_dst.dt.minute == 30), "Range_Pts"].mean()
        r_eu = df.loc[trans_mask & (cand_eu_dst.dt.hour == 9) & (cand_eu_dst.dt.minute == 30), "Range_Pts"].mean()
        if pd.notna(r_eu) and pd.notna(r_us) and r_eu > r_us * 1.25:
            selected_name, selected_series = candidates[1]

    df["NY_Time"] = selected_series
    print(f"   -> Wykryta strefa bazy: {selected_name}")
    return df


def load_and_prepare_data(cfg: BacktestConfig) -> Tuple[pd.DataFrame, List[DayFast], List]:
    print(f"1. Odczyt tabeli '{cfg.source_table}' z bazy '{cfg.db_path}'...")
    with sqlite3.connect(cfg.db_path) as conn:
        df = pd.read_sql(f"SELECT * FROM {cfg.source_table}", conn)

    if df.empty:
        raise ValueError(f"Tabela '{cfg.source_table}' jest pusta!")

    for col in ["Open", "High", "Low", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])

    date_col = "Datetime_NY" if "Datetime_NY" in df.columns else df.columns[0]
    df = convert_mt5_to_ny_time(df, date_col)
    df = df.dropna(subset=["NY_Time"]).sort_values("NY_Time").drop_duplicates(subset=["NY_Time"]).reset_index(drop=True)

    df["NY_Date"] = df["NY_Time"].dt.date
    df["NY_Hour"] = df["NY_Time"].dt.hour
    df["NY_Minute"] = df["NY_Time"].dt.minute

    rth_for_daily = df[(df["NY_Hour"] >= 9) & (df["NY_Hour"] <= 16)]
    daily_agg = (
        rth_for_daily.groupby("NY_Date", sort=True)
        .agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"), Bars=("Close", "count"))
        .reset_index()
    )
    daily_agg = daily_agg[daily_agg["Bars"] >= 30].reset_index(drop=True)
    daily_records = daily_agg.to_dict(orient="records")
    bias_by_date: Dict[Any, Tuple[str, str, str, str]] = {}

    for idx_d, d_rec in enumerate(daily_records):
        if idx_d < 2:
            bias_by_date[d_rec["NY_Date"]] = ("NEUTRAL", "NEUTRAL (Brak 2 dni)", "", "")
        else:
            d2 = daily_records[idx_d - 2]
            d1 = daily_records[idx_d - 1]
            b_dir, b_pat = classify_daily_bias_from_2_days(d2, d1)
            d2_str = f"D-2 ({d2['NY_Date']}): H={d2['High']:.1f}, L={d2['Low']:.1f}"
            d1_str = f"D-1 ({d1['NY_Date']}): H={d1['High']:.1f}, L={d1['Low']:.1f}, C={d1['Close']:.1f}"
            bias_by_date[d_rec["NY_Date"]] = (b_dir, b_pat, d2_str, d1_str)

    df = df[(df["NY_Hour"] >= 9) & (df["NY_Hour"] <= 16)].copy()
    df["NY_Time_Str"] = df["NY_Time"].dt.strftime("%Y-%m-%d %H:%M:%S")

    grouped = list(df.groupby("NY_Date", sort=True))
    all_dates = [d for d, _ in grouped]
    fast_days: List[DayFast] = []

    for ny_date, day_df in grouped:
        b_dir, b_pat, d2_s, d1_s = bias_by_date.get(ny_date, ("NEUTRAL", "NEUTRAL", "", ""))
        pre_df = day_df[day_df["NY_Hour"] < cfg.anchor_hour].tail(max(1, cfg.pre_10am_lookback_bars))

        session_df = day_df[
            (
                (day_df["NY_Hour"] > cfg.anchor_hour)
                | ((day_df["NY_Hour"] == cfg.anchor_hour) & (day_df["NY_Minute"] >= cfg.anchor_min))
            )
            & (
                (day_df["NY_Hour"] < cfg.session_close_hour)
                | ((day_df["NY_Hour"] == cfg.session_close_hour) & (day_df["NY_Minute"] <= cfg.session_close_min))
            )
        ]
        if len(session_df) < 15:
            fast_days.append(DayFast(ny_date=ny_date, valid=False, skip_reason="Brak pełnych danych sesji", daily_bias=b_dir, bias_pattern=b_pat))
            continue

        first_row = session_df.iloc[0]
        if first_row["NY_Hour"] != cfg.anchor_hour or abs(first_row["NY_Minute"] - cfg.anchor_min) > 5:
            fast_days.append(DayFast(ny_date=ny_date, valid=False, skip_reason="Brak świecy 10:00 Open", daily_bias=b_dir, bias_pattern=b_pat))
            continue

        open_10am_val = round(float(first_row["Open"]), 2)
        if not pre_df.empty:
            last_pre = pre_df.iloc[-1]
            pre_low_val = float(last_pre["Low"])
            pre_high_val = float(last_pre["High"])
            first_pre_open = float(pre_df.iloc[0]["Open"])
            last_pre_close = float(last_pre["Close"])
            if last_pre_close > first_pre_open + 3.0:
                pre_trend_val = "UP"
            elif last_pre_close < first_pre_open - 3.0:
                pre_trend_val = "DOWN"
            else:
                pre_trend_val = "FLAT"
        else:
            pre_low_val = open_10am_val
            pre_high_val = open_10am_val
            pre_trend_val = "NONE"

        fast_days.append(
            DayFast(
                ny_date=ny_date,
                valid=True,
                open_10am=open_10am_val,
                pre_low=pre_low_val,
                pre_high=pre_high_val,
                pre_trend=pre_trend_val,
                daily_bias=b_dir,
                bias_pattern=b_pat,
                d2_info=d2_s,
                d1_info=d1_s,
                n_bars=len(session_df),
                opens=session_df["Open"].to_numpy(dtype=float),
                highs=session_df["High"].to_numpy(dtype=float),
                lows=session_df["Low"].to_numpy(dtype=float),
                closes=session_df["Close"].to_numpy(dtype=float),
                hours=session_df["NY_Hour"].to_numpy(dtype=int),
                minutes=session_df["NY_Minute"].to_numpy(dtype=int),
                ny_times=session_df["NY_Time_Str"].to_numpy(),
                mt5_times=session_df["MT5_Time_Str"].to_numpy(),
            )
        )

    print(f"   -> Przygotowano {len(df):,} świec sesyjnych M1 ({len(all_dates)} dni).")
    return df, fast_days, all_dates


def calculate_sl_and_targets(entry_p: float, open_10am: float, manip_ext: float, direction: str, cfg: BacktestConfig) -> Dict:
    manip_dist = abs(manip_ext - open_10am)
    candidate_sl_pts = round(manip_dist + cfg.sl_buffer_pts, 2)

    if cfg.use_dynamic_sl and (cfg.min_sl_pts <= candidate_sl_pts <= cfg.max_sl_pts):
        risk_pts = candidate_sl_pts
        sl_mode = f"PEAK+{cfg.sl_buffer_pts:.0f} ({risk_pts:.1f}p)"
    else:
        risk_pts = cfg.default_sl_pts
        sl_mode = f"FIXED {cfg.default_sl_pts:.0f}p"

    if cfg.tp_in_points:
        be_trig_dist = cfg.be_trigger_pts
        be_off_dist = cfg.be_offset_pts
        tp1_dist = cfg.partial_tp_pts
        trail_dist = cfg.trail_sl_after_tp1_pts
        tp2_dist = cfg.final_tp_pts
    else:
        be_trig_dist = cfg.be_trigger_r * risk_pts
        be_off_dist = cfg.be_offset_r * risk_pts
        tp1_dist = cfg.partial_tp_r * risk_pts
        trail_dist = cfg.trail_sl_after_tp1_r * risk_pts
        tp2_dist = cfg.final_tp_r * risk_pts

    sign = -1.0 if direction == "SHORT" else 1.0
    sl_price = round(entry_p - sign * risk_pts, 2)
    p_1r = round(entry_p + sign * be_trig_dist, 2)
    p_be_sl = round(entry_p + sign * be_off_dist, 2)
    p_2r = round(entry_p + sign * trail_dist, 2)
    p_3r = round(entry_p + sign * tp1_dist, 2)
    p_7r = round(entry_p + sign * tp2_dist, 2)

    return {
        "SL": sl_price,
        "Risk": risk_pts,
        "SL_Mode": sl_mode,
        "Price_1R": p_1r,
        "Price_BE_SL": p_be_sl,
        "Price_2R": p_2r,
        "TP1": p_3r if cfg.use_partial_tp else None,
        "TP": p_7r,
        "TP1_R_Val": (tp1_dist / risk_pts) if risk_pts > 0 else 0.0,
        "Trail_R_Val": (trail_dist / risk_pts) if risk_pts > 0 else 0.0,
        "BE_R_Val": (be_off_dist / risk_pts) if risk_pts > 0 else 0.0,
        "TP2_R_Val": (tp2_dist / risk_pts) if risk_pts > 0 else 0.0,
    }


def simulate_day(day: DayFast, cfg: BacktestConfig, detailed: bool = True) -> Tuple[Optional[Any], str, Optional[Dict]]:
    if not day.valid:
        return None, day.skip_reason, None

    open_10am = day.open_10am
    opens = day.opens
    highs = day.highs
    lows = day.lows
    closes = day.closes
    hours = day.hours
    minutes = day.minutes
    ny_times = day.ny_times
    mt5_times = day.mt5_times
    n_bars = day.n_bars

    end_time_label = f"{cfg.setup_end_hour:02d}:{cfg.setup_end_min:02d}"

    state = "FIND_MANIPULATION"
    direction = None
    manip_ext = open_10am
    rev_ext = open_10am

    bar0_h, bar0_l, bar0_c = float(highs[0]), float(lows[0]), float(closes[0])
    if cfg.require_true_manip_extremum:
        valid_bar0_low = (bar0_l < day.pre_low) or (bar0_c < open_10am)
        valid_bar0_high = (bar0_h > day.pre_high) or (bar0_c > open_10am)

        run_low = bar0_l if valid_bar0_low else open_10am
        run_high = bar0_h if valid_bar0_high else open_10am
    else:
        run_low = bar0_l
        run_high = bar0_h

    chop_count = 0
    touched_fib = False
    flips_used = 0
    last_fib_min_p = None
    last_fib_max_p = None
    last_fib_pct = None
    last_skip_reason = f"Brak manipulacji >= {cfg.min_manip_pts:.0f} pkt i wybicia do {end_time_label}"
    position: Optional[Dict] = None

    def make_skip_record(idx: int, reason_str: str) -> Optional[Dict]:
        if not detailed:
            return None
        eff_manip = manip_ext
        if direction is None:
            eff_manip = run_high if (run_high - open_10am) >= (open_10am - run_low) else run_low
        m_pts = round(abs(eff_manip - open_10am), 2)
        return {
            "Type": direction if direction is not None else "BRAK_KIERUNKU",
            "Daily_Bias": day.daily_bias,
            "Bias_Pattern": day.bias_pattern,
            "Bias_Aligned": "SKIP",
            "Entry_Date": ny_times[idx],
            "MT5_Entry_Date": mt5_times[idx],
            "Exit_Date": ny_times[idx],
            "Open_10AM": open_10am,
            "Manip_Ext": round(eff_manip, 2),
            "Manip_Pts": m_pts,
            "Reversal_Ext": round(rev_ext, 2) if rev_ext != open_10am else None,
            "Fib_50": round(last_fib_min_p, 2) if last_fib_min_p is not None else None,
            "Fib_79": round(last_fib_max_p, 2) if last_fib_max_p is not None else None,
            "Fib_10AM_Pct": round(last_fib_pct, 1) if last_fib_pct is not None else None,
            "Entry_Price": open_10am,
            "SL": None,
            "TP1": None,
            "TP": None,
            "Risk": None,
            "SL_Mode": "SKIP",
            "Exit_Price": round(closes[idx], 2),
            "Result": "SKIP",
            "Close_Reason": reason_str,
            "PnL_R": 0.0,
            "Duration_Min": 0,
        }

    allow_long, allow_short, early_skip_reason = resolve_allowed_directions(day, cfg)
    if early_skip_reason is not None:
        return None, early_skip_reason, make_skip_record(0, early_skip_reason)

    up_exc_0 = run_high - open_10am
    down_exc_0 = open_10am - run_low
    if up_exc_0 >= cfg.min_manip_pts and up_exc_0 >= down_exc_0:
        if not cfg.require_true_manip_extremum or (bar0_h > day.pre_high):
            direction = "SHORT_CANDIDATE"
            manip_ext = run_high
    elif down_exc_0 >= cfg.min_manip_pts and down_exc_0 > up_exc_0:
        if not cfg.require_true_manip_extremum or (bar0_l < day.pre_low):
            direction = "LONG_CANDIDATE"
            manip_ext = run_low

    for i in range(1, n_bars):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        hr, mn = hours[i], minutes[i]

        in_entry_window = (hr < cfg.setup_end_hour) or (hr == cfg.setup_end_hour and mn <= cfg.setup_end_min)

        if state == "FIND_MANIPULATION":
            if not in_entry_window:
                return None, last_skip_reason, make_skip_record(i, last_skip_reason)

            if h > run_high:
                run_high = h
            if l < run_low:
                run_low = l

            up_exc = run_high - open_10am
            down_exc = open_10am - run_low

            if l <= open_10am <= h:
                chop_count += 1
                if cfg.use_chop_filter and chop_count > cfg.max_chop_bars:
                    reason = "Konsolidacja na 10:00 Open (Chop)"
                    return None, reason, make_skip_record(i, reason)

            if direction is None:
                if up_exc >= cfg.min_manip_pts and up_exc >= down_exc:
                    if not cfg.require_true_manip_extremum or (run_high > day.pre_high) or (c > open_10am):
                        direction = "SHORT_CANDIDATE"
                        manip_ext = run_high
                elif down_exc >= cfg.min_manip_pts and down_exc > up_exc:
                    if not cfg.require_true_manip_extremum or (run_low < day.pre_low) or (c < open_10am):
                        direction = "LONG_CANDIDATE"
                        manip_ext = run_low

            elif direction == "SHORT_CANDIDATE":
                if h > manip_ext:
                    manip_ext = h
                if (manip_ext - open_10am) > cfg.max_manip_pts:
                    reason = f"Manipulacja przekroczyła limit {cfg.max_manip_pts:.0f} pkt"
                    return None, reason, make_skip_record(i, reason)

                if c < open_10am and l < open_10am:
                    if cfg.require_true_manip_extremum and manip_ext <= day.pre_high and day.pre_trend == "DOWN":
                        if down_exc >= cfg.min_manip_pts:
                            direction = "LONG_CANDIDATE"
                            manip_ext = run_low
                        else:
                            direction = None
                    else:
                        if not allow_short:
                            reason = f"Zablokowano SHORT przy {day.bias_pattern} (tryb {cfg.bias_filter_mode})"
                            return None, reason, make_skip_record(i, reason)
                        direction = "SHORT"
                        rev_ext = l
                        touched_fib = False
                        state = "TRACK_FIB_AND_LIMIT"
                elif down_exc >= cfg.min_manip_pts and down_exc > (manip_ext - open_10am):
                    direction = "LONG_CANDIDATE"
                    manip_ext = run_low

            elif direction == "LONG_CANDIDATE":
                if l < manip_ext:
                    manip_ext = l
                if (open_10am - manip_ext) > cfg.max_manip_pts:
                    reason = f"Manipulacja przekroczyła limit {cfg.max_manip_pts:.0f} pkt"
                    return None, reason, make_skip_record(i, reason)

                if c > open_10am and h > open_10am:
                    if cfg.require_true_manip_extremum and manip_ext >= day.pre_low and day.pre_trend == "UP":
                        if up_exc >= cfg.min_manip_pts:
                            direction = "SHORT_CANDIDATE"
                            manip_ext = run_high
                        else:
                            direction = None
                    else:
                        if not allow_long:
                            reason = f"Zablokowano LONG przy {day.bias_pattern} (tryb {cfg.bias_filter_mode})"
                            return None, reason, make_skip_record(i, reason)
                        direction = "LONG"
                        rev_ext = h
                        touched_fib = False
                        state = "TRACK_FIB_AND_LIMIT"
                elif up_exc >= cfg.min_manip_pts and up_exc > (open_10am - manip_ext):
                    direction = "SHORT_CANDIDATE"
                    manip_ext = run_high

        elif state == "TRACK_FIB_AND_LIMIT":
            if not in_entry_window:
                reason = f"Cena nie wróciła do 10:00 Open przed {end_time_label}"
                return None, reason, make_skip_record(i, reason)

            if direction == "SHORT":
                entry_target = round(open_10am - cfg.entry_offset_pts, 2)

                if cfg.require_clean_prev_bar:
                    prev_clean_bar = (i > 0) and (closes[i - 1] < open_10am) and (highs[i - 1] < open_10am)
                else:
                    prev_clean_bar = True

                if cfg.freeze_rev_on_fib50:
                    if not touched_fib and l < rev_ext:
                        rev_ext = l
                else:
                    prev_range = manip_ext - rev_ext
                    prev_fib_10am = ((open_10am - rev_ext) / prev_range) if prev_range > 0 else 0.0
                    limit_was_armed = prev_clean_bar and (cfg.fib_min <= prev_fib_10am <= cfg.fib_max)
                    if l < rev_ext and not (limit_was_armed and h >= entry_target):
                        rev_ext = l
                        touched_fib = False

                leg_range = manip_ext - rev_ext
                if leg_range <= 0:
                    reason = "Błąd zakresu Fibo"
                    return None, reason, make_skip_record(i, reason)

                fib_10am = (open_10am - rev_ext) / leg_range
                fib_min_price = rev_ext + cfg.fib_min * leg_range
                fib_max_price = rev_ext + cfg.fib_max * leg_range
                fib_touch_price = rev_ext + cfg.fib_touch_level * leg_range
                fib_reject_price = rev_ext + cfg.fib_reject_level * leg_range

                last_fib_min_p = fib_min_price
                last_fib_max_p = fib_max_price
                last_fib_pct = fib_10am * 100.0

                if fib_10am > cfg.fib_max:
                    if allow_long and cfg.allow_direction_flips and flips_used < cfg.max_direction_flips and (open_10am - rev_ext) >= cfg.min_manip_pts:
                        flips_used += 1
                        direction = "LONG_CANDIDATE"
                        manip_ext = rev_ext
                        run_low = min(run_low, rev_ext)
                        touched_fib = False
                        state = "FIND_MANIPULATION"
                        last_skip_reason = f"Zbyt głęboki impuls (10:00 Open > {cfg.fib_max*100:.0f}% Fibo)"
                        continue
                    reason = f"Zbyt głęboki impuls (10:00 Open > {cfg.fib_max*100:.0f}% Fibo)"
                    return None, reason, make_skip_record(i, reason)

                if fib_10am < cfg.fib_min:
                    if h >= open_10am:
                        reason = f"Za płytkie wybicie (powrót przed {cfg.fib_min*100:.0f}% Fibo)"
                        return None, reason, make_skip_record(i, reason)
                    continue

                if h >= fib_min_price:
                    if h >= entry_target:
                        if not prev_clean_bar:
                            reason = "Powrót do 10:00 Open bez czystej świecy pod 10:00 Open"
                            return None, reason, make_skip_record(i, reason)

                        t_info = calculate_sl_and_targets(entry_target, open_10am, manip_ext, "SHORT", cfg)
                        manip_pts = round(abs(manip_ext - open_10am), 2)
                        bias_aligned = get_bias_alignment_label("SHORT", day.daily_bias)

                        position = {
                            "Type": "SHORT",
                            "Daily_Bias": day.daily_bias,
                            "Bias_Pattern": day.bias_pattern,
                            "Bias_Aligned": bias_aligned,
                            "Entry_Date": ny_times[i],
                            "MT5_Entry_Date": mt5_times[i],
                            "Entry_Idx": i,
                            "Open_10AM": open_10am,
                            "Manip_Ext": round(manip_ext, 2),
                            "Manip_Pts": manip_pts,
                            "Reversal_Ext": round(rev_ext, 2),
                            "Fib_50": round(fib_min_price, 2),
                            "Fib_79": round(fib_max_price, 2),
                            "Fib_10AM_Pct": round(fib_10am * 100, 1),
                            "Entry_Price": entry_target,
                            **t_info,
                            "Reached_1R": False,
                            "Reached_3R": False,
                            "Current_SL": t_info["SL"],
                            "Max_Adverse_Pts": max(0.0, h - entry_target),
                            "Max_Favorable_Pts": 0.0,
                        }
                        state = "IN_POSITION"
                    elif h >= fib_touch_price:
                        touched_fib = True

                if cfg.use_fib_escape_filter and state != "IN_POSITION" and touched_fib:
                    if l <= fib_reject_price or c < fib_reject_price:
                        reason = f"Reakcja na {cfg.fib_touch_level*100:.0f}% Fibo i ucieczka bez 10:00 Open"
                        return None, reason, make_skip_record(i, reason)

            elif direction == "LONG":
                entry_target = round(open_10am + cfg.entry_offset_pts, 2)

                if cfg.require_clean_prev_bar:
                    prev_clean_bar = (i > 0) and (closes[i - 1] > open_10am) and (lows[i - 1] > open_10am)
                else:
                    prev_clean_bar = True

                if cfg.freeze_rev_on_fib50:
                    if not touched_fib and h > rev_ext:
                        rev_ext = h
                else:
                    prev_range = rev_ext - manip_ext
                    prev_fib_10am = ((rev_ext - open_10am) / prev_range) if prev_range > 0 else 0.0
                    limit_was_armed = prev_clean_bar and (cfg.fib_min <= prev_fib_10am <= cfg.fib_max)
                    if h > rev_ext and not (limit_was_armed and l <= entry_target):
                        rev_ext = h
                        touched_fib = False

                leg_range = rev_ext - manip_ext
                if leg_range <= 0:
                    reason = "Błąd zakresu Fibo"
                    return None, reason, make_skip_record(i, reason)

                fib_10am = (rev_ext - open_10am) / leg_range
                fib_min_price = rev_ext - cfg.fib_min * leg_range
                fib_max_price = rev_ext - cfg.fib_max * leg_range
                fib_touch_price = rev_ext - cfg.fib_touch_level * leg_range
                fib_reject_price = rev_ext - cfg.fib_reject_level * leg_range

                last_fib_min_p = fib_min_price
                last_fib_max_p = fib_max_price
                last_fib_pct = fib_10am * 100.0

                if fib_10am > cfg.fib_max:
                    if allow_short and cfg.allow_direction_flips and flips_used < cfg.max_direction_flips and (rev_ext - open_10am) >= cfg.min_manip_pts:
                        flips_used += 1
                        direction = "SHORT_CANDIDATE"
                        manip_ext = rev_ext
                        run_high = max(run_high, rev_ext)
                        touched_fib = False
                        state = "FIND_MANIPULATION"
                        last_skip_reason = f"Zbyt głęboki impuls (10:00 Open > {cfg.fib_max*100:.0f}% Fibo)"
                        continue
                    reason = f"Zbyt głęboki impuls (10:00 Open > {cfg.fib_max*100:.0f}% Fibo)"
                    return None, reason, make_skip_record(i, reason)

                if fib_10am < cfg.fib_min:
                    if l <= open_10am:
                        reason = f"Za płytkie wybicie (powrót przed {cfg.fib_min*100:.0f}% Fibo)"
                        return None, reason, make_skip_record(i, reason)
                    continue

                if l <= fib_min_price:
                    if l <= entry_target:
                        if not prev_clean_bar:
                            reason = "Powrót do 10:00 Open bez czystej świecy nad 10:00 Open"
                            return None, reason, make_skip_record(i, reason)

                        t_info = calculate_sl_and_targets(entry_target, open_10am, manip_ext, "LONG", cfg)
                        manip_pts = round(abs(manip_ext - open_10am), 2)
                        bias_aligned = get_bias_alignment_label("LONG", day.daily_bias)

                        position = {
                            "Type": "LONG",
                            "Daily_Bias": day.daily_bias,
                            "Bias_Pattern": day.bias_pattern,
                            "Bias_Aligned": bias_aligned,
                            "Entry_Date": ny_times[i],
                            "MT5_Entry_Date": mt5_times[i],
                            "Entry_Idx": i,
                            "Open_10AM": open_10am,
                            "Manip_Ext": round(manip_ext, 2),
                            "Manip_Pts": manip_pts,
                            "Reversal_Ext": round(rev_ext, 2),
                            "Fib_50": round(fib_min_price, 2),
                            "Fib_79": round(fib_max_price, 2),
                            "Fib_10AM_Pct": round(fib_10am * 100, 1),
                            "Entry_Price": entry_target,
                            **t_info,
                            "Reached_1R": False,
                            "Reached_3R": False,
                            "Current_SL": t_info["SL"],
                            "Max_Adverse_Pts": max(0.0, entry_target - l),
                            "Max_Favorable_Pts": 0.0,
                        }
                        state = "IN_POSITION"
                    elif l <= fib_touch_price:
                        touched_fib = True

                if cfg.use_fib_escape_filter and state != "IN_POSITION" and touched_fib:
                    if h >= fib_reject_price or c > fib_reject_price:
                        reason = f"Reakcja na {cfg.fib_touch_level*100:.0f}% Fibo i ucieczka bez 10:00 Open"
                        return None, reason, make_skip_record(i, reason)

        if state == "IN_POSITION" and position is not None:
            p_type = position["Type"]
            entry_p = position["Entry_Price"]
            risk = position["Risk"]
            p_1r = position["Price_1R"]
            p_be_sl = position["Price_BE_SL"]
            p_2r = position["Price_2R"]
            p_3r = position["TP1"]
            p_7r = position["TP"]
            curr_sl = position["Current_SL"]
            reached_1r = position["Reached_1R"]
            reached_3r = position["Reached_3R"]

            tp1_r_val = position["TP1_R_Val"]
            trail_r_val = position["Trail_R_Val"]
            be_r_val = position["BE_R_Val"]
            tp2_r_val = position["TP2_R_Val"]

            elapsed_min = i - position["Entry_Idx"]
            duration = max(1, elapsed_min + 1)

            def finalize_trade(exit_price: float, res_str: str, reason_str: str, pnl_r_val: float, hit_tp2: bool = False) -> Any:
                pnl_rounded = round(pnl_r_val, 4)
                if not detailed:
                    return pnl_rounded
                mae_pts = round(min(risk, position["Max_Adverse_Pts"]), 2)
                mfe_pts = round(position["Max_Favorable_Pts"], 2)
                hidden = {
                    "Entry_Idx", "Current_SL", "Max_Adverse_Pts", "Max_Favorable_Pts",
                    "Price_BE_SL", "TP1_R_Val", "Trail_R_Val", "BE_R_Val", "TP2_R_Val"
                }
                base = {k: v for k, v in position.items() if k not in hidden}
                return {
                    **base,
                    "Reached_1R": bool(position["Reached_1R"]),
                    "Reached_3R": bool(position["Reached_3R"]),
                    "Reached_7R": bool(hit_tp2),
                    "MAE_Pts": mae_pts,
                    "MAE_R": round(mae_pts / risk, 2) if risk > 0 else 0.0,
                    "MFE_Pts": mfe_pts,
                    "MFE_R": round(mfe_pts / risk, 2) if risk > 0 else 0.0,
                    "Exit_Date": ny_times[i],
                    "Exit_Price": round(exit_price, 2),
                    "Result": res_str,
                    "Close_Reason": reason_str,
                    "PnL_R": round(pnl_r_val, 2),
                    "Duration_Min": duration,
                }

            if i == position["Entry_Idx"]:
                if (p_type == "SHORT" and h >= curr_sl) or (p_type == "LONG" and l <= curr_sl):
                    position["Max_Adverse_Pts"] = risk
                    return finalize_trade(curr_sl, "LOSS", "SL", -1.0), "TRADE", None
                continue

            if detailed:
                if p_type == "SHORT":
                    bar_adv = max(0.0, h - entry_p)
                    bar_fav = max(0.0, entry_p - l)
                else:
                    bar_adv = max(0.0, entry_p - l)
                    bar_fav = max(0.0, h - entry_p)
                position["Max_Adverse_Pts"] = max(position["Max_Adverse_Pts"], bar_adv)
                position["Max_Favorable_Pts"] = max(position["Max_Favorable_Pts"], bar_fav)

            hit_sl = (h >= curr_sl) if p_type == "SHORT" else (l <= curr_sl)
            hit_7r = (l <= p_7r) if p_type == "SHORT" else (h >= p_7r)

            if hit_sl and hit_7r and not reached_1r and not reached_3r:
                position["Max_Adverse_Pts"] = risk
                return finalize_trade(curr_sl, "LOSS", "SL_CONFLICT", -1.0), "TRADE", None

            if hit_sl:
                if not reached_1r and not reached_3r:
                    position["Max_Adverse_Pts"] = risk
                    return finalize_trade(curr_sl, "LOSS", "SL", -1.0), "TRADE", None
                elif not reached_3r:
                    res_lbl = "WIN" if be_r_val > 0 else ("BE" if be_r_val == 0 else "LOSS")
                    return finalize_trade(p_be_sl, res_lbl, "BE (po 1:1)", be_r_val), "TRADE", None
                else:
                    locked_r = cfg.partial_close_pct * tp1_r_val + (1.0 - cfg.partial_close_pct) * trail_r_val
                    return finalize_trade(p_2r, "WIN", "TP1 + Trail_SL", locked_r), "TRADE", None

            if hit_7r:
                position["Reached_1R"] = True
                if cfg.use_partial_tp:
                    position["Reached_3R"] = True
                    total_tp_r = cfg.partial_close_pct * tp1_r_val + (1.0 - cfg.partial_close_pct) * tp2_r_val
                    reason_tp = "TP1 + TP2(Max)"
                else:
                    total_tp_r = tp2_r_val
                    reason_tp = "TP"
                if detailed:
                    position["Max_Favorable_Pts"] = max(position["Max_Favorable_Pts"], abs(p_7r - entry_p))
                return finalize_trade(p_7r, "WIN", reason_tp, total_tp_r, hit_tp2=True), "TRADE", None

            if cfg.use_partial_tp and p_3r is not None:
                hit_3r = (l <= p_3r) if p_type == "SHORT" else (h >= p_3r)
                if not reached_3r and hit_3r:
                    position["Reached_3R"] = True
                    position["Reached_1R"] = True
                    position["Current_SL"] = p_2r
                    reached_3r = True
                    reached_1r = True

            if cfg.use_break_even:
                hit_1r = (l <= p_1r) if p_type == "SHORT" else (h >= p_1r)
                if not reached_1r and hit_1r:
                    position["Reached_1R"] = True
                    position["Current_SL"] = p_be_sl
                    reached_1r = True

            if cfg.use_1h_no_profit_exit and elapsed_min == cfg.no_profit_timeout_min and not reached_3r:
                curr_pnl_pts = (entry_p - c) if p_type == "SHORT" else (c - entry_p)
                if curr_pnl_pts <= 0:
                    pnl_r = curr_pnl_pts / risk
                    res_label = "LOSS" if pnl_r < 0 else "BE"
                    return finalize_trade(c, res_label, "TIME_1H_NO_PROFIT", pnl_r), "TRADE", None

            if cfg.use_max_duration_exit and elapsed_min >= cfg.max_trade_duration_min:
                curr_pnl_pts = (entry_p - c) if p_type == "SHORT" else (c - entry_p)
                rem_r = curr_pnl_pts / risk
                if reached_3r and cfg.use_partial_tp:
                    pnl_r = cfg.partial_close_pct * tp1_r_val + (1.0 - cfg.partial_close_pct) * rem_r
                    reason_str = "TP1 + TIME_MAX"
                else:
                    pnl_r = rem_r
                    reason_str = "TIME_MAX"
                res_label = "WIN" if pnl_r > 0 else ("BE" if pnl_r == 0 else "LOSS")
                return finalize_trade(c, res_label, reason_str, pnl_r), "TRADE", None

            if i == n_bars - 1:
                curr_pnl_pts = (entry_p - c) if p_type == "SHORT" else (c - entry_p)
                rem_r = curr_pnl_pts / risk
                if reached_3r and cfg.use_partial_tp:
                    pnl_r = cfg.partial_close_pct * tp1_r_val + (1.0 - cfg.partial_close_pct) * rem_r
                    reason_str = "TP1 + EOD"
                else:
                    pnl_r = rem_r
                    reason_str = "EOD"
                res_label = "WIN" if pnl_r > 0 else ("BE" if pnl_r == 0 else "LOSS")
                return finalize_trade(c, res_label, reason_str, pnl_r), "TRADE", None

    return None, "Brak sygnału", make_skip_record(n_bars - 1, "Brak sygnału")


def _compute_daily_moments_and_psr(daily_col: np.ndarray, nd: NormalDist) -> Tuple[float, float, float, float, float, float, float]:
    t_len = len(daily_col)
    if t_len < 3:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0

    mean_d = float(np.mean(daily_col))
    std_d = float(np.std(daily_col, ddof=1))
    if std_d <= 1e-12:
        return mean_d, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0

    sr_d = mean_d / std_d
    sr_ann = sr_d * math.sqrt(252.0)

    diff = daily_col - mean_d
    m2 = float(np.mean(diff * diff))
    if m2 <= 1e-18:
        skew = 0.0
        kurt_p = 3.0
    else:
        m3 = float(np.mean(diff ** 3))
        m4 = float(np.mean(diff ** 4))
        skew = m3 / (m2 ** 1.5)
        kurt_p = m4 / (m2 * m2)

    denom_sq = 1.0 - skew * sr_d + ((kurt_p - 1.0) / 4.0) * (sr_d * sr_d)
    if denom_sq <= 1e-12:
        denom_sq = 1e-12
    psr_z = (sr_d * math.sqrt(t_len - 1)) / math.sqrt(denom_sq)
    psr_pct = nd.cdf(psr_z) * 100.0
    return mean_d, std_d, sr_d, sr_ann, skew, kurt_p, psr_pct


def _compute_expected_max_sr(valid_srs: np.ndarray, nd: NormalDist) -> Tuple[float, float]:
    n_trials = len(valid_srs)
    if n_trials < 2:
        return 0.0, 0.0
    v_sr = float(np.var(valid_srs, ddof=1))
    if v_sr <= 1e-18:
        return 0.0, 0.0

    p1 = max(1e-12, min(1.0 - 1e-12, 1.0 - 1.0 / n_trials))
    p2 = max(1e-12, min(1.0 - 1e-12, 1.0 - 1.0 / (n_trials * math.e)))
    z1 = nd.inv_cdf(p1)
    z2 = nd.inv_cdf(p2)
    sr0_star = math.sqrt(v_sr) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    return v_sr, sr0_star


def _format_cell_compact(val: float) -> str:
    if val == 0.0:
        return "0"
    s = f"{val:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _clean_override_types(d: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = {}
    for k, v in d.items():
        if isinstance(v, (np.bool_, bool)):
            cleaned[k] = bool(v)
        elif isinstance(v, (np.integer, int)):
            cleaned[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            cleaned[k] = float(v)
        else:
            cleaned[k] = v
    return cleaned


def run_grid_optimization(fast_days: List[DayFast], all_dates: List, base_cfg: BacktestConfig) -> Tuple[BacktestConfig, pd.DataFrame]:
    keys = list(OPTIMIZATION_GRID.keys())
    value_lists = [OPTIMIZATION_GRID[k] for k in keys]
    combinations = list(itertools.product(*value_lists))
    total_combos = len(combinations)
    t_days = len(fast_days)

    date_strs = [str(d) for d in all_dates]
    all_dates_dt = pd.to_datetime(pd.Series(sorted(all_dates)))
    n_months = max(1, len(all_dates_dt.dt.to_period("M").unique()))
    nd = NormalDist(0.0, 1.0)

    returns_matrix = np.zeros((t_days, total_combos), dtype=np.float64)
    col_names = [f"C{i}" for i in range(1, total_combos + 1)]

    print(f"\n2. START OPTYMALIZACJI QUANT (WFO / PBO / DSR): {total_combos} strategii x {t_days} dni...")
    t0 = time.time()
    results = []

    for col_idx, combo in enumerate(combinations):
        combo_id = col_idx + 1
        override_dict = dict(zip(keys, combo))
        cand_cfg = apply_mgmt_mode(replace(base_cfg, **override_dict))

        pnls = []
        for day_idx, d in enumerate(fast_days):
            pnl_val, _, _ = simulate_day(d, cand_cfg, detailed=False)
            if pnl_val is not None:
                returns_matrix[day_idx, col_idx] = pnl_val
                pnls.append(pnl_val)

        n_trades = len(pnls)
        if n_trades > 0:
            arr = np.array(pnls, dtype=float)
            wins = int(np.sum(arr > 0))
            bes = int(np.sum(arr == 0))
            losses = int(np.sum(arr < 0))
            win_rate = (wins / n_trades) * 100.0
            net_r = float(np.sum(arr))
            gw = float(np.sum(arr[arr > 0])) if wins > 0 else 0.0
            gl = float(abs(np.sum(arr[arr < 0]))) if losses > 0 else 0.0
            pf = (gw / gl) if gl > 0 else (99.9 if gw > 0 else 0.0)
            ev = net_r / n_trades

            eq = np.cumsum(arr)
            peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
            max_dd = float(np.max(peak - eq)) if len(eq) > 0 else 0.0
            rf = (net_r / max_dd) if max_dd > 0 else (99.9 if net_r > 0 else 0.0)
        else:
            wins, bes, losses = 0, 0, 0
            win_rate, net_r, pf, ev, max_dd, rf = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        mean_d, std_d, sr_d, sr_ann, skew, kurt_p, psr_pct = _compute_daily_moments_and_psr(
            returns_matrix[:, col_idx], nd
        )

        results.append({
            "Combo_ID": combo_id,
            "Col_Name": col_names[col_idx],
            **override_dict,
            "T_Days": t_days,
            "Trades": n_trades,
            "Trades_M": round(n_trades / n_months, 2),
            "Wins": wins,
            "BE": bes,
            "Losses": losses,
            "WinRate_%": round(win_rate, 2),
            "Net_R": round(net_r, 2),
            "Max_DD_R": round(max_dd, 2),
            "PF": round(pf, 2),
            "EV_R": round(ev, 3),
            "Recovery": round(rf, 2),
            "Mean_Daily_R": round(mean_d, 6),
            "Std_Daily_R": round(std_d, 6),
            "SR_Daily": round(sr_d, 6),
            "SR_Annual": round(sr_ann, 3),
            "Skewness": round(skew, 4),
            "Kurtosis_Pearson": round(kurt_p, 4),
            "PSR_Pct": round(psr_pct, 2),
        })

        if combo_id % max(1, total_combos // 10) == 0 or combo_id == total_combos:
            elapsed = time.time() - t0
            speed = combo_id / elapsed if elapsed > 0 else 0
            print(f"   -> Postęp: {combo_id:>4}/{total_combos} ({combo_id/total_combos*100:>5.1f}%) | Czas: {elapsed:.1f}s ({speed:.0f} sym./s)")

    res_df = pd.DataFrame(results)

    valid_mask = (res_df["Trades"] >= base_cfg.min_trades_for_ranking) & (res_df["Std_Daily_R"] > 0)
    valid_srs = res_df.loc[valid_mask, "SR_Daily"].to_numpy(dtype=float)
    v_sr, sr0_star = _compute_expected_max_sr(valid_srs, nd)

    dsr_list = []
    for _, row in res_df.iterrows():
        sr_d = float(row["SR_Daily"])
        std_d = float(row["Std_Daily_R"])
        skew = float(row["Skewness"])
        kurt_p = float(row["Kurtosis_Pearson"])
        if std_d <= 1e-12 or t_days < 3:
            dsr_list.append(0.0)
            continue
        denom_sq = max(1e-12, 1.0 - skew * sr_d + ((kurt_p - 1.0) / 4.0) * (sr_d * sr_d))
        dsr_z = ((sr_d - sr0_star) * math.sqrt(t_days - 1)) / math.sqrt(denom_sq)
        dsr_list.append(round(nd.cdf(dsr_z) * 100.0, 2))

    res_df["DSR_Pct"] = dsr_list

    print("\n3. Eksport macierzy i metadanych pod Walk-Forward, PBO (CSCV) i DSR...")

    res_df_sorted = res_df.sort_values(by=["Net_R", "DSR_Pct", "PF"], ascending=[False, False, False]).reset_index(drop=True)
    res_df_sorted.to_csv(base_cfg.export_csv_path, index=False)
    opt_mb = os.path.getsize(base_cfg.export_csv_path) / (1024 * 1024)
    print(f"   -> [CSV] Statystyki i momenty DSR ({len(res_df_sorted)} strategii): '{base_cfg.export_csv_path}' ({opt_mb:.2f} MB)")

    if base_cfg.save_matrix_csv:
        with open(base_cfg.export_matrix_csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["NY_Date", *col_names])
            for t_idx in range(t_days):
                row_vals = [_format_cell_compact(v) for v in returns_matrix[t_idx]]
                writer.writerow([date_strs[t_idx], *row_vals])
        csv_mb = os.path.getsize(base_cfg.export_matrix_csv_path) / (1024 * 1024)
        print(f"   -> [CSV] Macierz dzienna T x N ({t_days} x {total_combos}): '{base_cfg.export_matrix_csv_path}' ({csv_mb:.2f} MB)")

    if base_cfg.save_matrix_npz:
        np.savez_compressed(
            base_cfg.export_matrix_npz_path,
            returns_matrix=returns_matrix.astype(np.float32),
            dates=np.array(date_strs),
            combo_ids=np.arange(1, total_combos + 1, dtype=np.int32),
            col_names=np.array(col_names),
        )
        npz_mb = os.path.getsize(base_cfg.export_matrix_npz_path) / (1024 * 1024)
        print(f"   -> [NPZ] Binarna macierz dzienna T x N (szybki odczyt): '{base_cfg.export_matrix_npz_path}' ({npz_mb:.2f} MB)")

    meta_payload = {
        "T_days": t_days,
        "date_start": date_strs[0] if date_strs else None,
        "date_end": date_strs[-1] if date_strs else None,
        "N_trials_total": total_combos,
        "N_trials_valid": int(len(valid_srs)),
        "min_trades_for_ranking": base_cfg.min_trades_for_ranking,
        "cross_sectional_sr_daily_variance": round(v_sr, 10),
        "expected_max_sr_daily_SR0_star": round(sr0_star, 6),
        "expected_max_sr_annual_SR0_star": round(sr0_star * math.sqrt(252.0), 4),
        "matrix_shape": [t_days, total_combos],
        "matrix_unit": "Daily PnL in R (0.0 on non-trade days)",
        "optimization_grid": OPTIMIZATION_GRID,
    }
    with open(base_cfg.export_meta_json_path, "w", encoding="utf-8") as jf:
        json.dump(meta_payload, jf, indent=2, ensure_ascii=False)
    print(f"   -> [JSON] Metadane próby (SR0* = {sr0_star * math.sqrt(252.0):.3f} ann.): '{base_cfg.export_meta_json_path}'")

    valid_df = res_df[valid_mask].copy()
    if valid_df.empty:
        valid_df = res_df.copy()

    display_cols = [
        "Combo_ID", "min_manip_pts", "fib_min", "fib_reject_level", "final_tp_r",
        "setup_end_min", "bias_filter_mode", "mgmt_mode",
        "Trades", "WinRate_%", "Net_R", "Max_DD_R", "PF", "SR_Annual", "PSR_Pct", "DSR_Pct", "Recovery"
    ]

    by_net_r = valid_df.sort_values(by=["Net_R", "DSR_Pct", "PF"], ascending=[False, False, False]).reset_index(drop=True)
    by_dsr = valid_df.sort_values(by=["DSR_Pct", "SR_Annual", "Net_R"], ascending=[False, False, False]).reset_index(drop=True)
    by_rf = valid_df[valid_df["Net_R"] > 0].sort_values(by=["Recovery", "DSR_Pct"], ascending=[False, False]).reset_index(drop=True)

    print("\n" + "=" * 125)
    print(f" RANKING TOP {base_cfg.top_n_results} WG ZYSKU NETTO R | Próg DSR (SR0* dla N={len(valid_srs)} prób): {sr0_star*math.sqrt(252):.3f} (annualized)")
    print("=" * 125)
    print(by_net_r[display_cols].head(base_cfg.top_n_results).to_string(index=True))

    print("\n" + "=" * 125)
    print(" RANKING TOP 10 WG DEFLATED SHARPE RATIO (DSR_Pct -> NAJMNIEJSZE RYZYKO OVERFITTINGU)")
    print("=" * 125)
    print(by_dsr[display_cols].head(10).to_string(index=True))

    if not by_rf.empty:
        print("\n" + "=" * 125)
        print(" RANKING TOP 10 WG RECOVERY FACTOR (ZYSK NETTO / MAX DD)")
        print("=" * 125)
        print(by_rf[display_cols].head(10).to_string(index=True))

    best_row = by_net_r.iloc[0]
    best_overrides = _clean_override_types({k: best_row[k] for k in keys})
    best_cfg = apply_mgmt_mode(replace(base_cfg, **best_overrides))
    return best_cfg, res_df_sorted


def _compute_streaks(bool_array: np.ndarray) -> Tuple[int, float]:
    streaks = []
    cur = 0
    for val in bool_array:
        if val:
            cur += 1
        else:
            if cur > 0:
                streaks.append(cur)
                cur = 0
    if cur > 0:
        streaks.append(cur)
    if not streaks:
        return 0, 0.0
    return int(max(streaks)), float(np.mean(streaks))


def print_daily_bias_6_patterns_breakdown(df: pd.DataFrame):
    if "Bias_Aligned" not in df.columns or df.empty:
        return

    print("\n--- [A] WPŁYW DAILY BIAS (ZGODNE vs PRZECIWNE vs AVOID) ---")
    print(f" {'Relacja do Daily Bias':<34} | {'Poz.':<5} | {'WIN %':<8} | {'Net R':<10} | {'PF':<6} | {'EV (R)':<8}")
    print("-" * 86)

    order_rel = [
        "ZGODNE Z BIAS (With Bias)",
        "PRZECIWNE DO BIAS (Counter-Bias)",
        "DNI 'AVOID' (Oba kierunki)",
        "NEUTRAL",
    ]
    for rel in order_rel:
        sub = df[df["Bias_Aligned"] == rel]
        if sub.empty:
            continue
        cnt = len(sub)
        wr = (sub["PnL_R"] > 0).mean() * 100.0
        net_r = sub["PnL_R"].sum()
        ev = net_r / cnt
        gw = sub[sub["PnL_R"] > 0]["PnL_R"].sum()
        gl = abs(sub[sub["PnL_R"] <= 0]["PnL_R"].sum())
        pf = (gw / gl) if gl > 0 else float("inf")
        print(f" {rel:<34} | {cnt:>5} | {wr:>6.1f}% | {net_r:>+8.2f} R | {pf:>6.2f} | {ev:>+7.3f} R")

    print("\n--- [B] ROZBICIE NA 6 POJEDYNCZYCH PATERNÓW 1D (WSZYSTKIE vs LONG vs SHORT) ---")
    print(
        f" {'Układ 1D (z 2 poprz. dni)':<28} | {'Ogółem (WR / Net R / EV)':<27} | {'Tylko LONG (Poz / Net R)':<24} | {'Tylko SHORT (Poz / Net R)':<24}"
    )
    print("-" * 112)

    patterns_order = [
        "BULLISH (Close > PDH)",
        "BULLISH (Sweep PDL)",
        "BEARISH (Close < PDL)",
        "BEARISH (Sweep PDH)",
        "AVOID (Inside Bar)",
        "AVOID (Outside Sweep Both)",
    ]

    for pat in patterns_order:
        sub = df[df["Bias_Pattern"] == pat]
        if sub.empty:
            print(f" {pat:<28} | {'0p (POMINIĘTY FILTREM)':<27} | {'0p ->   0.00R':<24} | {'0p ->   0.00R':<24}")
            continue
        cnt = len(sub)
        wr = (sub["PnL_R"] > 0).mean() * 100.0
        net_r = sub["PnL_R"].sum()
        ev = net_r / cnt

        sub_l = sub[sub["Type"] == "LONG"]
        l_cnt = len(sub_l)
        l_net = sub_l["PnL_R"].sum() if l_cnt > 0 else 0.0
        l_wr = (sub_l["PnL_R"] > 0).mean() * 100.0 if l_cnt > 0 else 0.0

        sub_s = sub[sub["Type"] == "SHORT"]
        s_cnt = len(sub_s)
        s_net = sub_s["PnL_R"].sum() if s_cnt > 0 else 0.0
        s_wr = (sub_s["PnL_R"] > 0).mean() * 100.0 if s_cnt > 0 else 0.0

        all_str = f"{cnt:>2}p | {wr:>4.1f}% | {net_r:>+6.2f}R ({ev:>+.2f})"
        long_str = f"{l_cnt:>2}p ({l_wr:>4.0f}%) -> {l_net:>+6.2f}R" if l_cnt > 0 else " 0p ->   0.00R"
        short_str = f"{s_cnt:>2}p ({s_wr:>4.0f}%) -> {s_net:>+6.2f}R" if s_cnt > 0 else " 0p ->   0.00R"

        print(f" {pat:<28} | {all_str:<27} | {long_str:<24} | {short_str:<24}")
    print("-" * 112)


def print_advanced_report(trades_df: pd.DataFrame, all_dates: List, skip_counts: Counter, cfg: BacktestConfig):
    df = trades_df.copy()
    df["Entry_DT"] = pd.to_datetime(df["Entry_Date"])
    all_dates_dt = pd.to_datetime(pd.Series(sorted(all_dates)))
    total_days = len(all_dates_dt)
    total_trades = len(df)

    all_months = all_dates_dt.dt.to_period("M").unique()
    all_weeks = all_dates_dt.dt.to_period("W").unique()

    df["Month"] = df["Entry_DT"].dt.to_period("M")
    df["Week"] = df["Entry_DT"].dt.to_period("W")

    trades_per_month = df.groupby("Month").size().reindex(all_months, fill_value=0)
    trades_per_week = df.groupby("Week").size().reindex(all_weeks, fill_value=0)
    pnl_per_month = df.groupby("Month")["PnL_R"].sum().reindex(all_months, fill_value=0.0)

    pnl = df["PnL_R"].to_numpy(dtype=float)
    wins_mask = pnl > 0
    loss_mask = pnl < 0
    wins = int(np.sum(wins_mask))
    losses = int(np.sum(loss_mask))
    win_rate = (wins / total_trades) * 100.0
    net_pnl = float(np.sum(pnl))
    gross_win = float(np.sum(pnl[wins_mask])) if wins > 0 else 0.0
    gross_loss = float(abs(np.sum(pnl[loss_mask]))) if losses > 0 else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else float("inf")
    ev = net_pnl / total_trades
    std_r = float(np.std(pnl, ddof=1)) if total_trades > 1 else 0.0

    eq = np.cumsum(pnl)
    peaks = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(peaks - eq)) if len(eq) > 0 else 0.0

    max_w_streak, _ = _compute_streaks(wins_mask)
    max_l_streak, _ = _compute_streaks(loss_mask)

    print("\n" + "=" * 92)
    print(f" PEŁNY RAPORT TOP #1: 10:00 AM | FIBO {cfg.fib_min*100:.0f}%-{cfg.fib_max*100:.0f}% | RRR 1:{cfg.final_tp_r} | BIAS: {cfg.bias_filter_mode} | MGMT: {cfg.mgmt_mode}")
    print("=" * 92)
    print(f" Dni sesyjne / Transakcje        : {total_days} dni / {total_trades} poz.")
    print(f" Średnia liczba tradów / MIESIĄC : {trades_per_month.mean():.2f} poz./mies. (Mediana: {trades_per_month.median():.1f} | Min: {trades_per_month.min()} | Max: {trades_per_month.max()})")
    print(f" Średnia liczba tradów / TYDZIEŃ : {trades_per_week.mean():.2f} poz./tydz. (Mediana: {trades_per_week.median():.1f} | Max: {trades_per_week.max()} | Aktywne tyg.: {(trades_per_week > 0).mean()*100:.1f}%)")
    print(f" Zyskowne miesiące               : {(pnl_per_month > 0).mean()*100:.1f}% wszystkich miesięcy")
    print(f" Win Rate / Net R / PF / EV      : WR: {win_rate:.2f}% | Net: {net_pnl:+.2f} R | PF: {pf:.2f} | EV: {ev:+.3f} R (Std: {std_r:.2f} R)")
    print(f" Max Drawdown / Serie            : Max DD: -{max_dd:.2f} R | Max WIN streak: {max_w_streak} | Max LOSS streak: {max_l_streak}")

    print_daily_bias_6_patterns_breakdown(df)

    print("\n--- DLACZEGO POMINIĘTO POZOSTAŁE DNI (DIAGNOSTYKA FILTRÓW) ---")
    for reason, count in skip_counts.most_common():
        if reason != "TRADE":
            print(f" - {reason:<60}: {count} dni")

    monthly = df.groupby("Month").agg(
        Trades=("Result", "count"),
        Wins=("PnL_R", lambda x: (x > 0).sum()),
        BE=("PnL_R", lambda x: (x == 0).sum()),
        Losses=("PnL_R", lambda x: (x < 0).sum()),
        Net_R=("PnL_R", "sum"),
        Avg_Manip=("Manip_Pts", "mean"),
    )
    monthly["WinRate_%"] = (monthly["Wins"] / monthly["Trades"] * 100).round(1)
    monthly["Avg_Manip"] = monthly["Avg_Manip"].round(1)
    print(f"\n--- TABELA MIESIĘCZNA (OSTATNIE {cfg.months_to_display} MIESIĘCY) ---")
    print(monthly.tail(cfg.months_to_display).to_string())


def run_all():
    cfg = BacktestConfig()
    df, fast_days, all_dates = load_and_prepare_data(cfg)

    opt_df = pd.DataFrame()
    if cfg.run_optimization:
        cfg, opt_df = run_grid_optimization(fast_days, all_dates, cfg)
    else:
        cfg = apply_mgmt_mode(cfg)

    trades = []
    skipped_days = []
    skip_counts = Counter()

    for d in fast_days:
        res, reason, skip_rec = simulate_day(d, cfg, detailed=True)
        skip_counts[reason] += 1
        if res is not None:
            trades.append(res)
        elif skip_rec is not None:
            skipped_days.append(skip_rec)

    if not trades:
        print("Brak transakcji spełniających kryteria.")
        return

    trades_df = pd.DataFrame(trades)
    skipped_df = pd.DataFrame(skipped_days)

    if cfg.export_best_trades_csv:
        trades_df.to_csv(cfg.best_trades_csv_path, index=False)
        print(f"[INFO]: Zapisano transakcje zwycięskiej konfiguracji TOP #1 -> '{cfg.best_trades_csv_path}'")

    with sqlite3.connect(cfg.db_path) as conn:
        trades_df.to_sql(cfg.target_table, conn, if_exists="replace", index=False)
        if not skipped_df.empty:
            skipped_df.to_sql(cfg.skipped_table, conn, if_exists="replace", index=False)
        if not opt_df.empty:
            opt_df.to_sql("powell_optimization", conn, if_exists="replace", index=False)
        df[["NY_Time_Str", "MT5_Time_Str", "Open", "High", "Low", "Close"]].to_sql(
            "session_candles_ny", conn, if_exists="replace", index=False
        )

    print_advanced_report(trades_df, all_dates, skip_counts, cfg)
    print(f"\nZapisano {len(trades_df)} transakcji do '{cfg.target_table}' oraz {len(skipped_df)} odrzuconych dni do '{cfg.skipped_table}'.")

if __name__ == "__main__":
    run_all()