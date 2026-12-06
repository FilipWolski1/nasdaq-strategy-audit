import sqlite3
import math
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple, Any
from collections import Counter


@dataclass
class BacktestConfig:
    # ==================================================================
    # 0. BAZA DANYCH I TRYB RAPORTOWANIA
    # ==================================================================
    db_path: str = "nasdaq_data.db"
    source_table: str = "intraday_1m"
    target_table: str = "powell_trades"
    skipped_table: str = "powell_skipped"

    show_advanced_stats: bool = True     # True = wyświetla pełny raport Quant + rozbicie 6 paternów 1D
    months_to_display: int = 24          # Ile ostatnich miesięcy pokazywać w tabeli miesięcznej

    # ==================================================================
    # 1. PARAMETRY BAZOWEGO MODELU (TOP #1: FIBO 40%-79% | RRR 1:3.5)
    # ==================================================================
    min_manip_pts: float = 12.0          # Minimalna manipulacja od 10:00 Open (12.0 pkt)
    max_manip_pts: float = 9999.0

    fib_min: float = 0.40                # Dolny próg strefy Fibo (40%)
    fib_max: float = 0.79                # Górny próg strefy Fibo (79%)
    use_fib_escape_filter: bool = True
    fib_touch_level: float = 0.50        # Poziom aktywacji śledzenia ucieczki (50% Fibo)
    fib_reject_level: float = 0.0        # Poziom anulowania po dotknięciu 50% Fibo (0% = wybicie rev_ext)

    use_dynamic_sl: bool = True
    min_sl_pts: float = 25.0             # Dolny próg dynamicznego SL (25 pkt)
    default_sl_pts: float = 30.0         # Domyślny sztywny SL (30 pkt), gdy poza widełkami 25-35 pkt
    max_sl_pts: float = 35.0             # Górny próg dynamicznego SL (35 pkt)
    sl_buffer_pts: float = 3.0           # Bufor 3 pkt za szczytem/dołkiem manipulacji

    final_tp_r: float = 3.5              # Docelowy Take Profit = 3.5 R
    setup_end_hour: int = 11             # Okno szukania wejścia do 11:30 NY
    setup_end_min: int = 30

    use_chop_filter: bool = False
    max_chop_bars: int = 8
    require_clean_prev_bar: bool = False

    # ==================================================================
    # 2. FILTR KNOTA ŚWIECY 10:00 ORAZ DAILY BIAS (6 PATERNÓW 1D)
    # ==================================================================
    require_true_manip_extremum: bool = True
    pre_10am_lookback_bars: int = 3

    # Domyślnie False -> nie blokuje transakcji, ale klasyfikuje i raportuje każdy z 6 paternów 1D!
    use_daily_bias: bool = False
    skip_avoid_bias_days: bool = False
    allow_neutral_bias: bool = True

    # ==================================================================
    # 3. POZOSTAŁE USTAWIENIA SESJI
    # ==================================================================
    anchor_hour: int = 10
    anchor_min: int = 0
    session_close_hour: int = 15
    session_close_min: int = 59

    # ==================================================================
    # 4. SYMULACJA KONTA $100K USD, SLIPPAGE, SPREAD I PROWIZJE
    # ==================================================================
    initial_balance: float = 100000.0    # Startowy kapitał (100 000 USD)
    risk_per_trade_pct: float = 1.0      # Ryzyko na transakcję (% kapitału, 1.0% = $1000 na starcie)
    compound_risk: bool = True           # True = % składany od bieżącego salda | False = stałe ryzyko od 100k

    # Specyfikacja instrumentu:
    # - Futures NQ : point_value_usd=20.0, allow_fractional_size=False, lot_step=1.0, commission_per_lot_rt=4.50
    # - Futures MNQ: point_value_usd=2.0,  allow_fractional_size=False, lot_step=1.0, commission_per_lot_rt=1.40
    # - CFD US100  : point_value_usd=1.0,  allow_fractional_size=True,  lot_step=0.01, spread_pts=0.80, commission_per_lot_rt=0.0
    point_value_usd: float = 20.0        # Wartość 1 punktu dla 1.0 lota / kontraktu w USD
    allow_fractional_size: bool = True   # True = ułamkowe loty (MT5/CFD) | False = pełne kontrakty (Futures)
    lot_step: float = 0.01               # Krok wielkości pozycji (0.01 dla CFD, 1.0 dla Futures)
    min_lot_size: float = 0.01           # Minimalny wolumen transakcji

    # Koszty egzekucji (w punktach indeksu + prowizja USD round-turn za 1.0 lot)
    spread_pts: float = 0.25             # Średni spread (pkt)
    slippage_entry_pts: float = 0.00     # Poślizg na wejściu Limit (pkt; dla zlecenia Limit zwykle 0.00)
    slippage_sl_pts: float = 0.50        # Poślizg na wyjściu SL / EOD (zlecenia Stop/Market)
    slippage_tp_pts: float = 0.00        # Poślizg na wyjściu TP (zlecenie Limit)
    commission_per_lot_rt: float = 4.50  # Prowizja w USD za 1.0 lot (Round-Turn: otwarcie + zamknięcie)


@dataclass
class DayFast:
    ny_date: Any
    valid: bool
    skip_reason: str = ""
    open_10am: float = 0.0
    pre_low: float = 0.0
    pre_high: float = 0.0
    daily_bias: str = "NEUTRAL"
    bias_pattern: str = "NEUTRAL"
    n_bars: int = 0
    opens: Optional[np.ndarray] = None
    highs: Optional[np.ndarray] = None
    lows: Optional[np.ndarray] = None
    closes: Optional[np.ndarray] = None
    hours: Optional[np.ndarray] = None
    minutes: Optional[np.ndarray] = None
    ny_times: Optional[np.ndarray] = None
    mt5_times: Optional[np.ndarray] = None


def classify_daily_bias_from_2_days(d2: Dict, d1: Dict) -> Tuple[str, str]:
    """
    Klasyfikuje dzień do jednego z 6 układów świec dziennych (D-2 vs D-1):
    1. BULLISH (Close > PDH)
    2. BULLISH (Sweep PDL)
    3. BEARISH (Close < PDL)
    4. BEARISH (Sweep PDH)
    5. AVOID (Inside Bar)
    6. AVOID (Outside Sweep Both)
    """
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

    # Budujemy świece dzienne 1D z sesji regularnej/pełnej dla wyznaczenia 6 paternów Daily Bias
    daily_bars = (
        df.groupby("NY_Date", sort=True)
        .agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"))
        .reset_index()
    )
    daily_records = daily_bars.to_dict(orient="records")
    bias_map: Dict[Any, Tuple[str, str]] = {}
    for idx in range(len(daily_records)):
        d_curr = daily_records[idx]["NY_Date"]
        if idx < 2:
            bias_map[d_curr] = ("NEUTRAL", "NEUTRAL (Brak 2 dni historii)")
        else:
            bias_map[d_curr] = classify_daily_bias_from_2_days(daily_records[idx - 2], daily_records[idx - 1])

    df_sess = df[(df["NY_Hour"] >= 9) & (df["NY_Hour"] <= 16)].copy()
    df_sess["NY_Time_Str"] = df_sess["NY_Time"].dt.strftime("%Y-%m-%d %H:%M:%S")

    fast_days: List[DayFast] = []
    all_dates = []

    for ny_date, day_df in df_sess.groupby("NY_Date", sort=True):
        all_dates.append(ny_date)
        d_bias, b_pat = bias_map.get(ny_date, ("NEUTRAL", "NEUTRAL"))

        pre_df = day_df[(day_df["NY_Hour"] < 10)].tail(cfg.pre_10am_lookback_bars)
        pre_low = float(pre_df["Low"].min()) if not pre_df.empty else float("inf")
        pre_high = float(pre_df["High"].max()) if not pre_df.empty else float("-inf")

        session_df = day_df[
            (day_df["NY_Hour"] >= 10)
            & (
                (day_df["NY_Hour"] < cfg.session_close_hour)
                | ((day_df["NY_Hour"] == cfg.session_close_hour) & (day_df["NY_Minute"] <= cfg.session_close_min))
            )
        ]

        if len(session_df) < 15:
            fast_days.append(DayFast(ny_date=ny_date, valid=False, skip_reason="Brak pełnych danych sesji", daily_bias=d_bias, bias_pattern=b_pat))
            continue

        first_row = session_df.iloc[0]
        if first_row["NY_Hour"] != 10 or first_row["NY_Minute"] > 5:
            fast_days.append(DayFast(ny_date=ny_date, valid=False, skip_reason="Brak świecy 10:00 Open", daily_bias=d_bias, bias_pattern=b_pat))
            continue

        fast_days.append(
            DayFast(
                ny_date=ny_date,
                valid=True,
                open_10am=round(float(first_row["Open"]), 2),
                pre_low=pre_low,
                pre_high=pre_high,
                daily_bias=d_bias,
                bias_pattern=b_pat,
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

    print(f"   -> Przygotowano {len(df_sess):,} świec sesyjnych M1 ({len(all_dates)} dni).")
    return df_sess, fast_days, all_dates


def calculate_dynamic_sl(open_10am: float, manip_ext: float, direction: str, cfg: BacktestConfig) -> Tuple[float, float, str]:
    manip_dist = abs(manip_ext - open_10am)
    candidate_sl_pts = round(manip_dist + cfg.sl_buffer_pts, 2)

    if cfg.use_dynamic_sl and (cfg.min_sl_pts <= candidate_sl_pts <= cfg.max_sl_pts):
        risk_pts = candidate_sl_pts
        sl_mode = f"PEAK+{cfg.sl_buffer_pts:.0f} ({risk_pts:.1f}p)"
    else:
        risk_pts = cfg.default_sl_pts
        sl_mode = f"FIXED {cfg.default_sl_pts:.0f}p"

    sl_price = round(open_10am + risk_pts, 2) if direction == "SHORT" else round(open_10am - risk_pts, 2)
    return sl_price, risk_pts, sl_mode


def get_bias_alignment_label(trade_dir: str, daily_bias: str) -> str:
    if daily_bias in ("BULLISH", "BEARISH"):
        if (daily_bias == "BULLISH" and trade_dir == "LONG") or (daily_bias == "BEARISH" and trade_dir == "SHORT"):
            return "ZGODNE Z BIAS (With Bias)"
        return "PRZECIWNE DO BIAS (Counter-Bias)"
    elif daily_bias == "AVOID":
        return "DNI 'AVOID' (Oba kierunki)"
    return "NEUTRAL"


def _calculate_position_size(risk_budget_usd: float, risk_pts: float, cfg: BacktestConfig) -> float:
    """Oblicza wielkość pozycji (loty / kontrakty) na podstawie ryzyka w USD i odległości SL."""
    if risk_budget_usd <= 0 or risk_pts <= 0 or cfg.point_value_usd <= 0:
        return 0.0
    raw_lots = risk_budget_usd / (risk_pts * cfg.point_value_usd)
    if cfg.allow_fractional_size:
        step = max(cfg.lot_step, 1e-6)
        lots = round(math.floor(raw_lots / step) * step, 4)
        return lots if lots >= cfg.min_lot_size else 0.0
    lots = float(math.floor(raw_lots))
    return lots if lots >= max(1.0, cfg.min_lot_size) else 0.0


def apply_account_simulation(trades_df: pd.DataFrame, cfg: BacktestConfig) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Przelicza wyniki transakcji na konto $100k USD z uwzględnieniem:
    - dynamicznego (% składany) lub stałego ryzyka na trade,
    - spreadu i poślizgu cenowego (slippage),
    - prowizji round-turn.
    """
    df = trades_df.copy().reset_index(drop=True)
    balance = float(cfg.initial_balance)
    peak_balance = balance

    lots_list = []
    risk_usd_list = []
    gross_r_list = []
    gross_usd_list = []
    slip_pts_list = []
    slip_usd_list = []
    comm_usd_list = []
    total_cost_usd_list = []
    net_usd_list = []
    net_r_list = []
    bal_before_list = []
    bal_after_list = []
    dd_usd_list = []
    dd_pct_list = []
    new_results = []

    max_dd_usd = 0.0
    max_dd_pct = 0.0

    for _, row in df.iterrows():
        gross_r = float(row["PnL_R"])
        risk_pts = float(row["Risk"])
        close_reason = str(row["Close_Reason"])

        bal_before = balance
        if balance <= 0:
            risk_budget_usd = 0.0
        elif cfg.compound_risk:
            risk_budget_usd = balance * (cfg.risk_per_trade_pct / 100.0)
        else:
            risk_budget_usd = cfg.initial_balance * (cfg.risk_per_trade_pct / 100.0)

        lots = _calculate_position_size(risk_budget_usd, risk_pts, cfg)
        actual_risk_usd = lots * risk_pts * cfg.point_value_usd

        gross_pnl_pts = gross_r * risk_pts
        exit_slip_pts = cfg.slippage_tp_pts if close_reason == "TP" else cfg.slippage_sl_pts
        total_slip_pts = cfg.spread_pts + cfg.slippage_entry_pts + exit_slip_pts

        gross_pnl_usd = gross_pnl_pts * lots * cfg.point_value_usd
        slip_cost_usd = total_slip_pts * lots * cfg.point_value_usd
        comm_cost_usd = lots * cfg.commission_per_lot_rt
        total_cost_usd = slip_cost_usd + comm_cost_usd

        net_pnl_usd = gross_pnl_usd - total_cost_usd
        denom_r = actual_risk_usd if actual_risk_usd > 0 else (risk_budget_usd if risk_budget_usd > 0 else 1.0)
        net_r = net_pnl_usd / denom_r

        balance = max(0.0, balance + net_pnl_usd)
        if balance > peak_balance:
            peak_balance = balance

        curr_dd_usd = peak_balance - balance
        curr_dd_pct = (curr_dd_usd / peak_balance * 100.0) if peak_balance > 0 else 0.0
        if curr_dd_usd > max_dd_usd:
            max_dd_usd = curr_dd_usd
        if curr_dd_pct > max_dd_pct:
            max_dd_pct = curr_dd_pct

        lots_list.append(round(lots, 2))
        risk_usd_list.append(round(actual_risk_usd, 2))
        gross_r_list.append(round(gross_r, 3))
        gross_usd_list.append(round(gross_pnl_usd, 2))
        slip_pts_list.append(round(total_slip_pts, 2))
        slip_usd_list.append(round(slip_cost_usd, 2))
        comm_usd_list.append(round(comm_cost_usd, 2))
        total_cost_usd_list.append(round(total_cost_usd, 2))
        net_usd_list.append(round(net_pnl_usd, 2))
        net_r_list.append(round(net_r, 3))
        bal_before_list.append(round(bal_before, 2))
        bal_after_list.append(round(balance, 2))
        dd_usd_list.append(round(curr_dd_usd, 2))
        dd_pct_list.append(round(curr_dd_pct, 2))
        new_results.append("WIN" if net_pnl_usd > 0 else ("BE" if net_pnl_usd == 0 else "LOSS"))

    df["Gross_PnL_R"] = gross_r_list
    df["PnL_R"] = net_r_list
    df["Result"] = new_results
    df["Lots"] = lots_list
    df["Risk_USD"] = risk_usd_list
    df["Gross_PnL_USD"] = gross_usd_list
    df["Slippage_Spread_Pts"] = slip_pts_list
    df["Slippage_Spread_USD"] = slip_usd_list
    df["Commission_USD"] = comm_usd_list
    df["Total_Cost_USD"] = total_cost_usd_list
    df["Net_PnL_USD"] = net_usd_list
    df["Balance_Before"] = bal_before_list
    df["Balance_USD"] = bal_after_list
    df["Drawdown_USD"] = dd_usd_list
    df["Drawdown_Pct"] = dd_pct_list

    summary = {
        "initial_balance": cfg.initial_balance,
        "final_balance": balance,
        "total_return_usd": balance - cfg.initial_balance,
        "total_return_pct": ((balance - cfg.initial_balance) / cfg.initial_balance * 100.0) if cfg.initial_balance > 0 else 0.0,
        "gross_pnl_usd": float(sum(gross_usd_list)),
        "gross_pnl_r": float(sum(gross_r_list)),
        "net_pnl_r": float(sum(net_r_list)),
        "total_slip_usd": float(sum(slip_usd_list)),
        "total_comm_usd": float(sum(comm_usd_list)),
        "total_cost_usd": float(sum(total_cost_usd_list)),
        "max_dd_usd": max_dd_usd,
        "max_dd_pct": max_dd_pct,
        "avg_lots": float(np.mean(lots_list)) if lots_list else 0.0,
        "best_trade_usd": float(max(net_usd_list)) if net_usd_list else 0.0,
        "worst_trade_usd": float(min(net_usd_list)) if net_usd_list else 0.0,
    }
    return df, summary


def simulate_day(day: DayFast, cfg: BacktestConfig) -> Tuple[Optional[Dict], str]:
    if not day.valid:
        return None, day.skip_reason

    open_10am = day.open_10am
    opens, highs, lows, closes = day.opens, day.highs, day.lows, day.closes
    hours, minutes = day.hours, day.minutes
    ny_times, mt5_times = day.ny_times, day.mt5_times
    n_bars = day.n_bars

    if cfg.use_daily_bias and cfg.skip_avoid_bias_days and day.daily_bias == "AVOID":
        return None, f"Daily Bias AVOID ({day.bias_pattern})"

    bar0_h, bar0_l, bar0_c = float(highs[0]), float(lows[0]), float(closes[0])
    if cfg.require_true_manip_extremum:
        valid_bar0_low = (bar0_l < day.pre_low) or (bar0_c < open_10am)
        valid_bar0_high = (bar0_h > day.pre_high) or (bar0_c > open_10am)
        run_low = bar0_l if valid_bar0_low else open_10am
        run_high = bar0_h if valid_bar0_high else open_10am
    else:
        run_low = bar0_l
        run_high = bar0_h

    state = "FIND_MANIPULATION"
    direction = None
    manip_ext = open_10am
    rev_ext = open_10am
    chop_count = 0
    touched_fib50 = False
    position: Optional[Dict] = None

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
        t_str = ny_times[i]
        mt5_str = mt5_times[i]

        in_entry_window = (hr == 10) or (hr == cfg.setup_end_hour and mn <= cfg.setup_end_min)

        if state == "FIND_MANIPULATION":
            if not in_entry_window:
                return None, f"Brak manipulacji >= {cfg.min_manip_pts:.0f} pkt i wybicia do 11:30"

            if h > run_high:
                run_high = h
            if l < run_low:
                run_low = l

            up_exc = run_high - open_10am
            down_exc = open_10am - run_low

            if direction is None and (l <= open_10am <= h):
                chop_count += 1
                if cfg.use_chop_filter and chop_count > cfg.max_chop_bars:
                    return None, "Konsolidacja na 10:00 Open (Chop)"

            if direction is None:
                if up_exc >= cfg.min_manip_pts and up_exc >= down_exc:
                    direction = "SHORT_CANDIDATE"
                    manip_ext = run_high
                elif down_exc >= cfg.min_manip_pts and down_exc > up_exc:
                    direction = "LONG_CANDIDATE"
                    manip_ext = run_low

            elif direction == "SHORT_CANDIDATE":
                if h > manip_ext:
                    manip_ext = h
                if c < open_10am and l < open_10am:
                    if cfg.use_daily_bias and day.daily_bias == "BULLISH":
                        return None, f"Niezgodność z Daily Bias (SHORT przy {day.bias_pattern})"
                    direction = "SHORT"
                    rev_ext = l
                    state = "TRACK_FIB_AND_LIMIT"
                elif down_exc >= cfg.min_manip_pts and down_exc > (manip_ext - open_10am):
                    direction = "LONG_CANDIDATE"
                    manip_ext = run_low

            elif direction == "LONG_CANDIDATE":
                if l < manip_ext:
                    manip_ext = l
                if c > open_10am and h > open_10am:
                    if cfg.use_daily_bias and day.daily_bias == "BEARISH":
                        return None, f"Niezgodność z Daily Bias (LONG przy {day.bias_pattern})"
                    direction = "LONG"
                    rev_ext = h
                    state = "TRACK_FIB_AND_LIMIT"
                elif up_exc >= cfg.min_manip_pts and up_exc > (open_10am - manip_ext):
                    direction = "SHORT_CANDIDATE"
                    manip_ext = run_high

        elif state == "TRACK_FIB_AND_LIMIT":
            if not in_entry_window:
                return None, "Cena nie wróciła do 10:00 Open przed 11:30"

            if direction == "SHORT":
                if not touched_fib50 and l < rev_ext:
                    rev_ext = l

                leg_range = manip_ext - rev_ext
                if leg_range <= 0:
                    return None, "Błąd zakresu Fibo"

                fib_10am = (open_10am - rev_ext) / leg_range
                fib_min_price = rev_ext + cfg.fib_min * leg_range
                fib_50_price = rev_ext + 0.50 * leg_range
                fib_79_price = rev_ext + cfg.fib_max * leg_range
                fib_reject_price = rev_ext + cfg.fib_reject_level * leg_range

                if fib_10am > cfg.fib_max:
                    return None, f"Zbyt głęboki impuls (10:00 Open > {cfg.fib_max*100:.0f}% Fibo)"

                if fib_10am < cfg.fib_min:
                    if h >= open_10am:
                        return None, f"Za płytkie wybicie (powrót przed {cfg.fib_min*100:.0f}% Fibo)"
                    continue

                if h >= fib_min_price:
                    if h >= open_10am:
                        entry_p = open_10am
                        sl_p, risk_pts, sl_mode = calculate_dynamic_sl(open_10am, manip_ext, "SHORT", cfg)
                        tp_p = round(entry_p - (risk_pts * cfg.final_tp_r), 2)
                        position = {
                            "Type": "SHORT",
                            "Daily_Bias": day.daily_bias,
                            "Bias_Pattern": day.bias_pattern,
                            "Bias_Aligned": get_bias_alignment_label("SHORT", day.daily_bias),
                            "Entry_Date": t_str,
                            "MT5_Entry_Date": mt5_str,
                            "Entry_Idx": i,
                            "Open_10AM": open_10am,
                            "Manip_Ext": round(manip_ext, 2),
                            "Manip_Pts": round(abs(manip_ext - open_10am), 2),
                            "Reversal_Ext": round(rev_ext, 2),
                            "Fib_50": round(fib_50_price, 2),
                            "Fib_79": round(fib_79_price, 2),
                            "Fib_10AM_Pct": round(fib_10am * 100, 1),
                            "Entry_Price": entry_p,
                            "SL": sl_p,
                            "TP": tp_p,
                            "Risk": risk_pts,
                            "SL_Mode": sl_mode,
                        }
                        state = "IN_POSITION"
                    elif h >= fib_50_price:
                        touched_fib50 = True

                if state != "IN_POSITION" and touched_fib50 and cfg.use_fib_escape_filter:
                    if l <= fib_reject_price or c < fib_reject_price:
                        return None, "Reakcja na 50% Fibo i ucieczka bez 10:00 Open"

            elif direction == "LONG":
                if not touched_fib50 and h > rev_ext:
                    rev_ext = h

                leg_range = rev_ext - manip_ext
                if leg_range <= 0:
                    return None, "Błąd zakresu Fibo"

                fib_10am = (rev_ext - open_10am) / leg_range
                fib_min_price = rev_ext - cfg.fib_min * leg_range
                fib_50_price = rev_ext - 0.50 * leg_range
                fib_79_price = rev_ext - cfg.fib_max * leg_range
                fib_reject_price = rev_ext - cfg.fib_reject_level * leg_range

                if fib_10am > cfg.fib_max:
                    return None, f"Zbyt głęboki impuls (10:00 Open > {cfg.fib_max*100:.0f}% Fibo)"

                if fib_10am < cfg.fib_min:
                    if l <= open_10am:
                        return None, f"Za płytkie wybicie (powrót przed {cfg.fib_min*100:.0f}% Fibo)"
                    continue

                if l <= fib_min_price:
                    if l <= open_10am:
                        entry_p = open_10am
                        sl_p, risk_pts, sl_mode = calculate_dynamic_sl(open_10am, manip_ext, "LONG", cfg)
                        tp_p = round(entry_p + (risk_pts * cfg.final_tp_r), 2)
                        position = {
                            "Type": "LONG",
                            "Daily_Bias": day.daily_bias,
                            "Bias_Pattern": day.bias_pattern,
                            "Bias_Aligned": get_bias_alignment_label("LONG", day.daily_bias),
                            "Entry_Date": t_str,
                            "MT5_Entry_Date": mt5_str,
                            "Entry_Idx": i,
                            "Open_10AM": open_10am,
                            "Manip_Ext": round(manip_ext, 2),
                            "Manip_Pts": round(abs(open_10am - manip_ext), 2),
                            "Reversal_Ext": round(rev_ext, 2),
                            "Fib_50": round(fib_50_price, 2),
                            "Fib_79": round(fib_79_price, 2),
                            "Fib_10AM_Pct": round(fib_10am * 100, 1),
                            "Entry_Price": entry_p,
                            "SL": sl_p,
                            "TP": tp_p,
                            "Risk": risk_pts,
                            "SL_Mode": sl_mode,
                        }
                        state = "IN_POSITION"
                    elif l <= fib_50_price:
                        touched_fib50 = True

                if state != "IN_POSITION" and touched_fib50 and cfg.use_fib_escape_filter:
                    if h >= fib_reject_price or c > fib_reject_price:
                        return None, "Reakcja na 50% Fibo i ucieczka bez 10:00 Open"

        if state == "IN_POSITION" and position is not None:
            p_type = position["Type"]
            sl = position["SL"]
            tp = position["TP"]
            entry_p = position["Entry_Price"]
            risk = position["Risk"]
            duration = max(1, i - position["Entry_Idx"] + 1)
            base_info = {k: v for k, v in position.items() if k != "Entry_Idx"}

            if i == position["Entry_Idx"]:
                if p_type == "SHORT" and h >= sl:
                    return {**base_info, "Exit_Date": t_str, "Exit_Price": sl, "Result": "LOSS", "Close_Reason": "SL", "PnL_R": -1.0, "Duration_Min": 1}, "TRADE"
                if p_type == "LONG" and l <= sl:
                    return {**base_info, "Exit_Date": t_str, "Exit_Price": sl, "Result": "LOSS", "Close_Reason": "SL", "PnL_R": -1.0, "Duration_Min": 1}, "TRADE"
                continue

            hit_sl = (h >= sl) if p_type == "SHORT" else (l <= sl)
            hit_tp = (l <= tp) if p_type == "SHORT" else (h >= tp)

            if hit_sl and hit_tp:
                return {**base_info, "Exit_Date": t_str, "Exit_Price": sl, "Result": "LOSS", "Close_Reason": "SL_CONFLICT", "PnL_R": -1.0, "Duration_Min": duration}, "TRADE"
            elif hit_sl:
                return {**base_info, "Exit_Date": t_str, "Exit_Price": sl, "Result": "LOSS", "Close_Reason": "SL", "PnL_R": -1.0, "Duration_Min": duration}, "TRADE"
            elif hit_tp:
                return {**base_info, "Exit_Date": t_str, "Exit_Price": tp, "Result": "WIN", "Close_Reason": "TP", "PnL_R": cfg.final_tp_r, "Duration_Min": duration}, "TRADE"

            if i == n_bars - 1:
                exit_p = c
                pnl_pts = (entry_p - exit_p) if p_type == "SHORT" else (exit_p - entry_p)
                pnl_r = round(pnl_pts / risk, 2)
                return {**base_info, "Exit_Date": t_str, "Exit_Price": round(exit_p, 2), "Result": "WIN" if pnl_r > 0 else "LOSS", "Close_Reason": "EOD", "PnL_R": pnl_r, "Duration_Min": duration}, "TRADE"

    return None, "Brak sygnału"


def _compute_max_streak(bool_series: pd.Series) -> int:
    max_s, cur = 0, 0
    for val in bool_series:
        if val:
            cur += 1
            if cur > max_s:
                max_s = cur
        else:
            cur = 0
    return max_s


def print_account_summary(acc: Dict[str, float], cfg: BacktestConfig, total_days: int):
    years = max(total_days / 252.0, 0.1)
    cagr = (((acc["final_balance"] / acc["initial_balance"]) ** (1.0 / years)) - 1.0) * 100.0 if acc["final_balance"] > 0 else -100.0
    risk_mode_str = f"{cfg.risk_per_trade_pct:.2f}% (% składany)" if cfg.compound_risk else f"{cfg.risk_per_trade_pct:.2f}% (stałe ${cfg.initial_balance * cfg.risk_per_trade_pct / 100.0:,.0f})"

    print("\n--- SYMULACJA KONTA $100K USD (SLIPPAGE + SPREAD + PROWIZJE) ---")
    print(f" Ustawienia konta i ryzyka       : Start: ${acc['initial_balance']:,.2f} | Ryzyko: {risk_mode_str} | Śr. loty: {acc['avg_lots']:.2f} (${cfg.point_value_usd:.0f}/pkt)")
    print(f" Parametry kosztów egzekucji     : Spread: {cfg.spread_pts:.2f}p | Slippage Entry/SL/TP: {cfg.slippage_entry_pts:.2f}p / {cfg.slippage_sl_pts:.2f}p / {cfg.slippage_tp_pts:.2f}p | Prowizja: ${cfg.commission_per_lot_rt:.2f}/lot RT")
    print(f" Saldo końcowe (Netto)           : ${acc['final_balance']:,.2f} ({acc['total_return_usd']:+,.2f} USD | {acc['total_return_pct']:+.2f}% | CAGR: {cagr:+.2f}%/rok)")
    print(f" Wynik BRUTTO (przed kosztami)   : {acc['gross_pnl_usd']:+,.2f} USD ({acc['gross_pnl_r']:+.2f} R)")
    print(f" Koszty razem (Slippage + Prow.) : -${acc['total_cost_usd']:,.2f} USD (Spread/Slippage: -${acc['total_slip_usd']:,.2f} | Prowizje: -${acc['total_comm_usd']:,.2f})")
    print(f" Wynik NETTO (po kosztach)       : {acc['total_return_usd']:+,.2f} USD ({acc['net_pnl_r']:+.2f} R)")
    print(f" Max Drawdown portfela (USD / %) : -${acc['max_dd_usd']:,.2f} USD (-{acc['max_dd_pct']:.2f}%)")
    print(f" Największy zysk / strata (USD)  : {acc['best_trade_usd']:+,.2f} USD / {acc['worst_trade_usd']:+,.2f} USD")


def print_daily_bias_6_patterns_breakdown(df: pd.DataFrame):
    print("\n--- [A] WPŁYW DAILY BIAS (NETTO PO KOSZTACH: ZGODNE vs PRZECIWNE vs AVOID) ---")
    print(f" {'Relacja do Daily Bias':<34} | {'Poz.':<5} | {'WIN %':<8} | {'Net R':<10} | {'Net USD':<13} | {'PF':<6} | {'EV (R)':<8}")
    print("-" * 102)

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
        wr = (sub["Net_PnL_USD"] > 0).mean() * 100.0
        net_r = sub["PnL_R"].sum()
        net_usd = sub["Net_PnL_USD"].sum()
        ev = net_r / cnt
        gw = sub[sub["PnL_R"] > 0]["PnL_R"].sum()
        gl = abs(sub[sub["PnL_R"] <= 0]["PnL_R"].sum())
        pf = (gw / gl) if gl > 0 else float("inf")
        print(f" {rel:<34} | {cnt:>5} | {wr:>6.1f}% | {net_r:>+8.2f} R | {net_usd:>+11,.0f} $ | {pf:>6.2f} | {ev:>+7.3f} R")

    print("\n--- [B] ROZBICIE NA 6 POJEDYNCZYCH PATERNÓW 1D (NETTO PO KOSZTACH) ---")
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
            continue
        cnt = len(sub)
        wr = (sub["Net_PnL_USD"] > 0).mean() * 100.0
        net_r = sub["PnL_R"].sum()
        ev = net_r / cnt

        sub_l = sub[sub["Type"] == "LONG"]
        l_cnt = len(sub_l)
        l_net = sub_l["PnL_R"].sum() if l_cnt > 0 else 0.0
        l_wr = (sub_l["Net_PnL_USD"] > 0).mean() * 100.0 if l_cnt > 0 else 0.0

        sub_s = sub[sub["Type"] == "SHORT"]
        s_cnt = len(sub_s)
        s_net = sub_s["PnL_R"].sum() if s_cnt > 0 else 0.0
        s_wr = (sub_s["Net_PnL_USD"] > 0).mean() * 100.0 if s_cnt > 0 else 0.0

        all_str = f"{cnt:>2}p | {wr:>4.1f}% | {net_r:>+6.2f}R ({ev:>+.2f})"
        long_str = f"{l_cnt:>2}p ({l_wr:>4.0f}%) -> {l_net:>+6.2f}R" if l_cnt > 0 else " 0p ->   0.00R"
        short_str = f"{s_cnt:>2}p ({s_wr:>4.0f}%) -> {s_net:>+6.2f}R" if s_cnt > 0 else " 0p ->   0.00R"

        print(f" {pat:<28} | {all_str:<27} | {long_str:<24} | {short_str:<24}")
    print("-" * 112)


def print_report(trades_df: pd.DataFrame, acc: Dict[str, float], all_dates: List, skip_counts: Counter, cfg: BacktestConfig):
    df = trades_df.copy()
    total_days = len(all_dates)
    total_trades = len(df)
    wins = len(df[df["Net_PnL_USD"] > 0])
    losses = total_trades - wins
    win_rate = (wins / total_trades) * 100.0 if total_trades > 0 else 0.0

    net_pnl = df["PnL_R"].sum()
    gross_win = df[df["PnL_R"] > 0]["PnL_R"].sum()
    gross_loss = abs(df[df["PnL_R"] <= 0]["PnL_R"].sum())
    pf = (gross_win / gross_loss) if gross_loss > 0 else 0.0
    ev = net_pnl / total_trades if total_trades > 0 else 0.0
    std_r = float(df["PnL_R"].std()) if total_trades > 1 else 0.0

    all_dates_dt = pd.to_datetime(pd.Series(sorted(all_dates)))
    all_months = all_dates_dt.dt.to_period("M").unique()
    all_weeks = all_dates_dt.dt.to_period("W").unique()

    df["Entry_DT"] = pd.to_datetime(df["Entry_Date"])
    df["Month"] = df["Entry_DT"].dt.to_period("M")
    df["Week"] = df["Entry_DT"].dt.to_period("W")

    m_counts = df.groupby("Month").size().reindex(all_months, fill_value=0)
    w_counts = df.groupby("Week").size().reindex(all_weeks, fill_value=0)
    m_pnl = df.groupby("Month")["Net_PnL_USD"].sum().reindex(all_months, fill_value=0.0)

    eq = df["PnL_R"].cumsum().to_numpy()
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(peak - eq)) if len(eq) > 0 else 0.0

    max_w_streak = _compute_max_streak(df["Net_PnL_USD"] > 0)
    max_l_streak = _compute_max_streak(df["Net_PnL_USD"] <= 0)

    bias_mode_str = "ON (Blokuje przeciwne)" if cfg.use_daily_bias else "OFF (Pełna analiza 6 paternów)"
    print("\n" + "=" * 98)
    print(f" PEŁNY RAPORT QUANT ($100K + KOSZTY): 10:00 AM | FIBO {cfg.fib_min*100:.0f}%-{cfg.fib_max*100:.0f}% | RRR 1:{cfg.final_tp_r} | BIAS: {bias_mode_str}")
    print("=" * 98)
    print(f" Dni sesyjne / Transakcje        : {total_days} dni / {total_trades} poz.")
    print(f" Średnia liczba tradów / MIESIĄC : {m_counts.mean():.2f} poz./mies. (Mediana: {m_counts.median():.1f} | Min: {m_counts.min()} | Max: {m_counts.max()})")
    print(f" Średnia liczba tradów / TYDZIEŃ : {w_counts.mean():.2f} poz./tydz. (Mediana: {w_counts.median():.1f} | Max: {w_counts.max()} | Aktywne tyg.: {(w_counts > 0).mean()*100:.1f}%)")
    print(f" Zyskowne miesiące               : {(m_pnl > 0).mean()*100:.1f}% wszystkich miesięcy")
    print(f" Win Rate / Net R / PF / EV      : WR: {win_rate:.2f}% | Net: {net_pnl:+.2f} R (Brutto: {acc['gross_pnl_r']:+.2f} R) | PF: {pf:.2f} | EV: {ev:+.3f} R (Std: {std_r:.2f} R)")
    print(f" Max Drawdown / Serie            : Max DD: -{max_dd:.2f} R (-{acc['max_dd_pct']:.2f}%) | Max WIN streak: {max_w_streak} | Max LOSS streak: {max_l_streak}")

    print_account_summary(acc, cfg, total_days)
    print_daily_bias_6_patterns_breakdown(df)

    print("\n--- DLACZEGO POMINIĘTO POZOSTAŁE DNI (DIAGNOSTYKA FILTRÓW) ---")
    for reason, count in skip_counts.most_common():
        if reason != "TRADE":
            print(f" - {reason:<58}: {count} dni")

    monthly = df.groupby("Month").agg(
        Trades=("Result", "count"),
        Wins=("Net_PnL_USD", lambda x: (x > 0).sum()),
        Losses=("Net_PnL_USD", lambda x: (x < 0).sum()),
        Net_R=("PnL_R", "sum"),
        Net_USD=("Net_PnL_USD", "sum"),
        Costs_USD=("Total_Cost_USD", "sum"),
        End_Bal=("Balance_USD", "last"),
        Avg_Manip=("Manip_Pts", "mean"),
    )
    monthly["WinRate_%"] = (monthly["Wins"] / monthly["Trades"] * 100).round(1)
    monthly["Net_R"] = monthly["Net_R"].round(2)
    monthly["Net_USD"] = monthly["Net_USD"].round(0)
    monthly["Costs_USD"] = monthly["Costs_USD"].round(0)
    monthly["End_Bal"] = monthly["End_Bal"].round(0)
    monthly["Avg_Manip"] = monthly["Avg_Manip"].round(1)
    print(f"\n--- TABELA MIESIĘCZNA (OSTATNIE {cfg.months_to_display} MIESIĘCY) ---")
    print(monthly.tail(cfg.months_to_display).to_string())


def run_all():
    cfg = BacktestConfig()
    df_sess, fast_days, all_dates = load_and_prepare_data(cfg)

    trades = []
    skip_counts = Counter()

    for d in fast_days:
        res, reason = simulate_day(d, cfg)
        skip_counts[reason] += 1
        if res is not None:
            trades.append(res)

    if not trades:
        print("Brak transakcji spełniających kryteria.")
        return

    raw_trades_df = pd.DataFrame(trades)
    trades_df, acc_summary = apply_account_simulation(raw_trades_df, cfg)
    print_report(trades_df, acc_summary, all_dates, skip_counts, cfg)

    with sqlite3.connect(cfg.db_path) as conn:
        trades_df.to_sql(cfg.target_table, conn, if_exists="replace", index=False)
        df_sess[["NY_Time_Str", "MT5_Time_Str", "Open", "High", "Low", "Close"]].to_sql(
            "session_candles_ny", conn, if_exists="replace", index=False
        )
    print(f"\nZapisano {len(trades_df)} transakcji (z symulacją $100k USD i kosztami) do tabeli '{cfg.target_table}'.")


if __name__ == "__main__":
    run_all()