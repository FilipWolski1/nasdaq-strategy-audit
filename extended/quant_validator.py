import os
import json
import math
import time
import itertools
from dataclasses import dataclass
from statistics import NormalDist
from collections import Counter
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd


EULER_GAMMA = 0.5772156649015329


@dataclass
class ValidatorConfig:
    # Pliki wejściowe wygenerowane przez backtester.py
    matrix_npz_path: str = "quant_daily_returns_matrix.npz"
    matrix_csv_path: str = "quant_daily_returns_matrix.csv"
    results_csv_path: str = "optimization_results_quant.csv"
    meta_json_path: str = "quant_metadata.json"

    # Filtrowanie puli strategii przed CSCV / WFO
    min_trades_global: int = 25          # Odrzuca strategie z mniejszą liczbą transakcji w całym okresie

    # Parametry CSCV / PBO (S musi być parzyste: 12 -> 924 podziały, 14 -> 3432, 16 -> 12870)
    cscv_blocks_s: int = 12

    # Parametry Walk-Forward (w dniach sesyjnych: ~252 = 12 mies., ~63 = 3 mies.)
    wfo_is_days: int = 252
    wfo_oos_days: int = 63
    wfo_min_last_fold_days: int = 20     # Minimalna długość ostatniego (niepełnego) okna OOS
    wfo_min_is_trades: int = 10          # Min. liczba transakcji strategii w oknie IS, by mogła wygrać
    wfo_select_metric: str = "SHARPE"    # Kryterium wyboru w IS: "SHARPE" lub "NET_R"
    wfo_ensemble_top_k: int = 5          # Porównanie z portfelem równorzędnym TOP-K zwycięzców IS

    # Eksport raportów z walidacji
    export_wfo_folds_csv: str = "wfo_folds_report.csv"
    export_wfo_equity_csv: str = "wfo_oos_equity.csv"


def load_quant_artifacts(cfg: ValidatorConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, Dict]:
    if not os.path.exists(cfg.results_csv_path):
        raise FileNotFoundError(
            f"Nie znaleziono '{cfg.results_csv_path}'. Uruchom najpierw backtester.py z run_optimization=True."
        )

    opt_df = pd.read_csv(cfg.results_csv_path)
    meta: Dict = {}
    if os.path.exists(cfg.meta_json_path):
        with open(cfg.meta_json_path, "r", encoding="utf-8") as jf:
            meta = json.load(jf)

    if os.path.exists(cfg.matrix_npz_path):
        data = np.load(cfg.matrix_npz_path, allow_pickle=False)
        matrix = data["returns_matrix"].astype(np.float64)
        dates = data["dates"].astype(str)
        combo_ids = data["combo_ids"].astype(np.int32)
        src_label = cfg.matrix_npz_path
    elif os.path.exists(cfg.matrix_csv_path):
        df_m = pd.read_csv(cfg.matrix_csv_path)
        dates = df_m["NY_Date"].astype(str).to_numpy()
        val_cols = [c for c in df_m.columns if c != "NY_Date"]
        matrix = df_m[val_cols].to_numpy(dtype=np.float64)
        combo_ids = np.array([int(c.lstrip("C")) for c in val_cols], dtype=np.int32)
        src_label = cfg.matrix_csv_path
    else:
        raise FileNotFoundError(
            f"Nie znaleziono macierzy '{cfg.matrix_npz_path}' ani '{cfg.matrix_csv_path}'."
        )

    print(f"1. Wczytano macierz zwrotów: '{src_label}' -> kształt {matrix.shape[0]} dni x {matrix.shape[1]} strategii")
    print(f"   Zakres dat: {dates[0]} -> {dates[-1]} (~{len(dates)/252.0:.2f} roku)")
    return matrix, dates, combo_ids, opt_df, meta


def compute_avg_pairwise_correlation(matrix: np.ndarray) -> float:
    """
    Dokładna średnia korelacja Pearsona między wszystkimi parami strategii (O(T * M)).
    """
    t_len, m_cols = matrix.shape
    if m_cols < 2 or t_len < 3:
        return 0.0
    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    valid = norms > 1e-12
    z = centered[:, valid] / norms[valid]
    m_eff = z.shape[1]
    if m_eff < 2:
        return 0.0
    col_sum = np.sum(z, axis=1)
    total_corr_sum = float(np.dot(col_sum, col_sum))
    avg_rho = (total_corr_sum - m_eff) / (m_eff * (m_eff - 1))
    return max(-1.0, min(1.0, avg_rho))


def _expected_max_sr(v_sr: float, n_trials: float, nd: NormalDist) -> float:
    if n_trials < 2.0 or v_sr <= 1e-18:
        return 0.0
    p1 = max(1e-12, min(1.0 - 1e-12, 1.0 - 1.0 / n_trials))
    p2 = max(1e-12, min(1.0 - 1e-12, 1.0 - 1.0 / (n_trials * math.e)))
    return math.sqrt(v_sr) * ((1.0 - EULER_GAMMA) * nd.inv_cdf(p1) + EULER_GAMMA * nd.inv_cdf(p2))


def run_dsr_audit(valid_matrix: np.ndarray, valid_opt_df: pd.DataFrame) -> Dict[str, float]:
    nd = NormalDist(0.0, 1.0)
    t_days, n_valid = valid_matrix.shape

    avg_rho = compute_avg_pairwise_correlation(valid_matrix)
    n_eff = max(2.0, 1.0 + (n_valid - 1.0) * max(0.0, 1.0 - avg_rho))

    valid_srs = valid_opt_df["SR_Daily"].to_numpy(dtype=float)
    v_sr = float(np.var(valid_srs, ddof=1)) if len(valid_srs) > 1 else 0.0

    sr0_raw = _expected_max_sr(v_sr, float(n_valid), nd)
    sr0_eff = _expected_max_sr(v_sr, n_eff, nd)

    # Przeliczenie DSR dla N surowego oraz N efektywnego (skorygowanego o korelację siatki)
    dsr_eff_list = []
    for _, row in valid_opt_df.iterrows():
        sr_d = float(row["SR_Daily"])
        std_d = float(row["Std_Daily_R"])
        skew = float(row["Skewness"])
        kurt_p = float(row["Kurtosis_Pearson"])
        if std_d <= 1e-12 or t_days < 3:
            dsr_eff_list.append(0.0)
            continue
        denom_sq = max(1e-12, 1.0 - skew * sr_d + ((kurt_p - 1.0) / 4.0) * (sr_d * sr_d))
        z_eff = ((sr_d - sr0_eff) * math.sqrt(t_days - 1)) / math.sqrt(denom_sq)
        dsr_eff_list.append(round(nd.cdf(z_eff) * 100.0, 2))

    df_d = valid_opt_df.copy()
    df_d["DSR_Eff_Pct"] = dsr_eff_list

    best_dsr_row = df_d.sort_values(by=["DSR_Pct", "SR_Annual"], ascending=[False, False]).iloc[0]
    best_net_row = df_d.sort_values(by=["Net_R", "DSR_Pct"], ascending=[False, False]).iloc[0]

    cnt_dsr95 = int((df_d["DSR_Pct"] >= 95.0).sum())
    cnt_dsr80 = int((df_d["DSR_Pct"] >= 80.0).sum())
    cnt_dsr_eff95 = int((df_d["DSR_Eff_Pct"] >= 95.0).sum())

    print("\n" + "=" * 96)
    print(" [1] AUDYT DEFLATED SHARPE RATIO (DSR) I WIELOKROTNEGO TESTOWANIA")
    print("=" * 96)
    print(f" Liczba ważnych strategii (N)       : {n_valid} (średnia korelacja siatki rho = {avg_rho:.3f})")
    print(f" Efektywna liczba niezależnych prób : N_eff = {n_eff:.1f}")
    print(f" Próg losowego maksimum SR0* (N)    : {sr0_raw * math.sqrt(252):.3f} (annualized) | Dla N_eff: {sr0_eff * math.sqrt(252):.3f}")
    print(f" Strategie z DSR >= 95% (surowe N)  : {cnt_dsr95} ({cnt_dsr95/n_valid*100:.1f}%) | DSR >= 80%: {cnt_dsr80}")
    print(f" Strategie z DSR >= 95% (N_eff)     : {cnt_dsr_eff95} ({cnt_dsr_eff95/n_valid*100:.1f}%)")
    print(f" Lider DSR (Combo #{int(best_dsr_row['Combo_ID']):<4})           : SR_Ann={best_dsr_row['SR_Annual']:.3f} | Net={best_dsr_row['Net_R']:+.2f}R | PSR={best_dsr_row['PSR_Pct']:.1f}% | DSR(N)={best_dsr_row['DSR_Pct']:.1f}% | DSR(N_eff)={best_dsr_row['DSR_Eff_Pct']:.1f}%")
    print(f" Lider Net_R (Combo #{int(best_net_row['Combo_ID']):<4})         : SR_Ann={best_net_row['SR_Annual']:.3f} | Net={best_net_row['Net_R']:+.2f}R | PSR={best_net_row['PSR_Pct']:.1f}% | DSR(N)={best_net_row['DSR_Pct']:.1f}% | DSR(N_eff)={best_net_row['DSR_Eff_Pct']:.1f}%")

    return {
        "avg_rho": avg_rho,
        "n_eff": n_eff,
        "best_dsr_raw": float(best_dsr_row["DSR_Pct"]),
        "best_dsr_eff": float(best_dsr_row["DSR_Eff_Pct"]),
        "top_net_dsr_raw": float(best_net_row["DSR_Pct"]),
        "top_net_dsr_eff": float(best_net_row["DSR_Eff_Pct"]),
        "best_dsr_combo_id": int(best_dsr_row["Combo_ID"]),
        "cnt_dsr95": cnt_dsr95,
    }


def run_cscv_pbo(
    valid_matrix: np.ndarray,
    valid_combo_ids: np.ndarray,
    s_blocks: int = 12,
    metric: str = "SHARPE",
) -> Dict[str, float]:
    """
    Dokładna, zwektoryzowana implementacja CSCV (Combinatorially Symmetric Cross-Validation)
    wg Bailey, Borwein, Lopez de Prado, Zhu (2015).
    """
    if s_blocks < 4 or s_blocks % 2 != 0:
        raise ValueError("Parametr cscv_blocks_s musi być liczbą parzystą >= 4.")

    t_total, m_strats = valid_matrix.shape
    block_len = t_total // s_blocks
    usable_t = block_len * s_blocks
    # Przycinamy najstarsze (T mod S) dni, aby każdy z S bloków miał dokładnie tyle samo sesji
    mat = valid_matrix[t_total - usable_t :, :]

    # Pre-agregacja blokowa: suma zwrotów i suma kwadratów dla każdego bloku
    reshaped = mat.reshape(s_blocks, block_len, m_strats)
    block_sums = np.sum(reshaped, axis=1)           # (S, M)
    block_sumsq = np.sum(reshaped * reshaped, axis=1)  # (S, M)

    total_sums = np.sum(block_sums, axis=0)         # (M,)
    total_sumsq = np.sum(block_sumsq, axis=0)       # (M,)

    half_s = s_blocks // 2
    half_t = half_s * block_len
    sqrt_252 = math.sqrt(252.0)

    splits = list(itertools.combinations(range(s_blocks), half_s))
    n_splits = len(splits)

    logits = np.empty(n_splits, dtype=np.float64)
    rel_ranks = np.empty(n_splits, dtype=np.float64)
    is_best_scores = np.empty(n_splits, dtype=np.float64)
    oos_scores_of_winner = np.empty(n_splits, dtype=np.float64)
    oos_net_r_of_winner = np.empty(n_splits, dtype=np.float64)
    winner_counter: Counter = Counter()

    for idx_s, train_blocks in enumerate(splits):
        tb = list(train_blocks)
        is_sum = np.sum(block_sums[tb], axis=0)
        oos_sum = total_sums - is_sum

        if metric == "SHARPE":
            is_sumsq = np.sum(block_sumsq[tb], axis=0)
            oos_sumsq = total_sumsq - is_sumsq

            is_mean = is_sum / half_t
            is_var = np.maximum(0.0, (is_sumsq - half_t * is_mean * is_mean) / (half_t - 1))
            is_std = np.sqrt(is_var)
            is_score = np.where(is_std > 1e-12, (is_mean / is_std) * sqrt_252, 0.0)

            oos_mean = oos_sum / half_t
            oos_var = np.maximum(0.0, (oos_sumsq - half_t * oos_mean * oos_mean) / (half_t - 1))
            oos_std = np.sqrt(oos_var)
            oos_score = np.where(oos_std > 1e-12, (oos_mean / oos_std) * sqrt_252, 0.0)
        else:
            is_score = is_sum
            oos_score = oos_sum

        best_idx = int(np.argmax(is_score))
        winner_counter[int(valid_combo_ids[best_idx])] += 1

        is_best_scores[idx_s] = is_score[best_idx]
        w_oos = oos_score[best_idx]
        oos_scores_of_winner[idx_s] = w_oos
        oos_net_r_of_winner[idx_s] = oos_sum[best_idx]

        # Dokładna ranga (średnia przy remisach) z przedziału (0, 1)
        n_less = float(np.sum(oos_score < w_oos))
        n_eq = float(np.sum(oos_score == w_oos))
        avg_rank = n_less + (n_eq + 1.0) / 2.0
        w_bar = avg_rank / (m_strats + 1.0)

        rel_ranks[idx_s] = w_bar
        logits[idx_s] = math.log(w_bar / (1.0 - w_bar))

    pbo_pct = float(np.mean(logits <= 0.0) * 100.0)
    prob_oos_loss_pct = float(np.mean(oos_net_r_of_winner <= 0.0) * 100.0)
    med_rank_pct = float(np.median(rel_ranks) * 100.0)
    med_logit = float(np.median(logits))
    mean_is = float(np.mean(is_best_scores))
    mean_oos = float(np.mean(oos_scores_of_winner))
    degradation_pct = ((mean_is - mean_oos) / abs(mean_is) * 100.0) if abs(mean_is) > 1e-9 else 0.0

    # Nachylenie regresji OOS względem IS
    var_is = float(np.var(is_best_scores))
    slope = float(np.cov(is_best_scores, oos_scores_of_winner)[0, 1] / var_is) if var_is > 1e-12 else 0.0

    unit = "SR_Ann" if metric == "SHARPE" else "Net_R (połowa próby)"
    print(f"\n--- CSCV / PBO [Kryterium wyboru IS: {metric} | S={s_blocks} bloków po {block_len} dni | {n_splits} podziałów] ---")
    print(f" PBO (Prawdopodobieństwo przeuczenia, logit <= 0) : {pbo_pct:.2f}%")
    print(f" Prawdopodobieństwo straty OOS (OOS Net_R <= 0)   : {prob_oos_loss_pct:.2f}%")
    print(f" Mediana rangi OOS zwycięzcy z IS                 : {med_rank_pct:.1f} percentyl (Mediana logit = {med_logit:+.3f})")
    print(f" Degradacja wyniku ({unit:<20}) : IS śr. = {mean_is:+.3f} -> OOS śr. = {mean_oos:+.3f} (spadek: {degradation_pct:.1f}%)")
    print(f" Średni OOS Net_R zwycięzcy (w połowie próby)     : {np.mean(oos_net_r_of_winner):+.2f} R (Mediana: {np.median(oos_net_r_of_winner):+.2f} R)")
    print(f" Nachylenie regresji OOS vs IS (slope)            : {slope:+.3f}")

    top_winners = ", ".join([f"C{cid} ({cnt}x / {cnt/n_splits*100:.1f}%)" for cid, cnt in winner_counter.most_common(5)])
    print(f" TOP-5 najczęstszych zwycięzców IS                : {top_winners}")

    return {
        "metric": metric,
        "n_splits": n_splits,
        "pbo_pct": pbo_pct,
        "prob_oos_loss_pct": prob_oos_loss_pct,
        "med_rank_pct": med_rank_pct,
        "med_logit": med_logit,
        "mean_is": mean_is,
        "mean_oos": mean_oos,
        "degradation_pct": degradation_pct,
        "mean_oos_net_r": float(np.mean(oos_net_r_of_winner)),
    }


def _score_matrix_window(window_mat: np.ndarray, metric: str, min_trades: int) -> Tuple[np.ndarray, np.ndarray]:
    """Oblicza wektor metryki (SHARPE lub NET_R) dla wszystkich kolumn w danym oknie IS."""
    n_days = window_mat.shape[0]
    trade_counts = np.sum(window_mat != 0.0, axis=0)
    sums = np.sum(window_mat, axis=0)

    if metric == "SHARPE":
        means = sums / n_days
        stds = np.std(window_mat, axis=0, ddof=1)
        scores = np.where(stds > 1e-12, (means / stds) * math.sqrt(252.0), 0.0)
    else:
        scores = sums.copy()

    eligible = trade_counts >= min_trades
    if np.any(eligible):
        scores = np.where(eligible, scores, -1e9)
    return scores, trade_counts


def _summarize_oos_series(daily_oos: np.ndarray, total_is_r_ann: float) -> Dict[str, float]:
    n_days = len(daily_oos)
    if n_days == 0:
        return {"net_r": 0.0, "sr_ann": 0.0, "max_dd_r": 0.0, "pf": 0.0, "trades": 0, "wfe_pct": 0.0}

    net_r = float(np.sum(daily_oos))
    trades_mask = daily_oos != 0.0
    n_trades = int(np.sum(trades_mask))
    mean_d = float(np.mean(daily_oos))
    std_d = float(np.std(daily_oos, ddof=1)) if n_days > 1 else 0.0
    sr_ann = (mean_d / std_d) * math.sqrt(252.0) if std_d > 1e-12 else 0.0

    eq = np.cumsum(daily_oos)
    peaks = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(peaks - eq)) if len(eq) > 0 else 0.0

    gw = float(np.sum(daily_oos[daily_oos > 0.0]))
    gl = float(abs(np.sum(daily_oos[daily_oos < 0.0])))
    pf = (gw / gl) if gl > 1e-12 else (99.9 if gw > 0 else 0.0)

    oos_r_ann = net_r * (252.0 / n_days)
    wfe_pct = (oos_r_ann / total_is_r_ann * 100.0) if total_is_r_ann > 1e-9 else 0.0

    return {
        "net_r": net_r,
        "oos_r_ann": oos_r_ann,
        "sr_ann": sr_ann,
        "max_dd_r": max_dd,
        "pf": pf,
        "trades": n_trades,
        "wfe_pct": wfe_pct,
    }


def run_walk_forward(
    valid_matrix: np.ndarray,
    dates: np.ndarray,
    valid_combo_ids: np.ndarray,
    opt_lookup: Dict[int, Dict],
    cfg: ValidatorConfig,
    mode: str = "ROLLING",
) -> Tuple[Dict[str, float], pd.DataFrame, pd.Series, pd.Series]:
    """
    Przeprowadza Walk-Forward Optimization w trybie ROLLING (przesuwne okno IS)
    lub ANCHORED (rozszerzające się okno IS od początku historii).
    Zwraca statystyki dla TOP-1 oraz dla portfela równorzędnego TOP-K.
    """
    t_total = valid_matrix.shape[0]
    is_len = cfg.wfo_is_days
    oos_len = cfg.wfo_oos_days

    if t_total < is_len + cfg.wfo_min_last_fold_days:
        raise ValueError(
            f"Za mało dni ({t_total}) na WFO przy wfo_is_days={is_len}. Zmniejsz wfo_is_days w ValidatorConfig."
        )

    folds = []
    oos_top1_list = []
    oos_ens_list = []
    oos_dates_list = []
    is_r_ann_list = []

    fold_num = 0
    oos_start = is_len
    while oos_start < t_total:
        oos_end = min(t_total, oos_start + oos_len)
        if (oos_end - oos_start) < cfg.wfo_min_last_fold_days:
            break

        fold_num += 1
        is_start = 0 if mode == "ANCHORED" else (oos_start - is_len)
        is_end = oos_start

        is_mat = valid_matrix[is_start:is_end, :]
        oos_mat = valid_matrix[oos_start:oos_end, :]

        scores, is_trade_cnts = _score_matrix_window(is_mat, cfg.wfo_select_metric, cfg.wfo_min_is_trades)
        order_desc = np.argsort(-scores)
        best_col = int(order_desc[0])
        top_k = min(cfg.wfo_ensemble_top_k, len(order_desc))
        top_k_cols = order_desc[:top_k]

        best_cid = int(valid_combo_ids[best_col])
        is_net_r = float(np.sum(is_mat[:, best_col]))
        is_days_actual = is_end - is_start
        is_r_ann = is_net_r * (252.0 / is_days_actual)
        is_r_ann_list.append(is_r_ann)

        oos_col_top1 = oos_mat[:, best_col]
        oos_col_ens = np.mean(oos_mat[:, top_k_cols], axis=1)

        oos_net_r = float(np.sum(oos_col_top1))
        oos_ens_net_r = float(np.sum(oos_col_ens))
        oos_trades = int(np.sum(oos_col_top1 != 0.0))

        oos_top1_list.append(oos_col_top1)
        oos_ens_list.append(oos_col_ens)
        oos_dates_list.append(dates[oos_start:oos_end])

        p = opt_lookup.get(best_cid, {})
        param_str = (
            f"M>={p.get('min_manip_pts', '?')} F={p.get('fib_min', '?')} "
            f"RRR={p.get('final_tp_r', '?')} {p.get('bias_filter_mode', '?')} {p.get('mgmt_mode', '?')}"
        )

        folds.append({
            "Mode": mode,
            "Fold": fold_num,
            "IS_Period": f"{dates[is_start]}..{dates[is_end-1]}",
            "OOS_Period": f"{dates[oos_start]}..{dates[oos_end-1]}",
            "Best_Combo": best_cid,
            "IS_Trades": int(is_trade_cnts[best_col]),
            "IS_Net_R": round(is_net_r, 2),
            "OOS_Trades": oos_trades,
            "OOS_Net_R": round(oos_net_r, 2),
            f"OOS_Top{top_k}_R": round(oos_ens_net_r, 2),
            "Params": param_str,
        })

        oos_start = oos_end

    oos_top1_all = np.concatenate(oos_top1_list) if oos_top1_list else np.array([], dtype=np.float64)
    oos_ens_all = np.concatenate(oos_ens_list) if oos_ens_list else np.array([], dtype=np.float64)
    oos_dates_all = np.concatenate(oos_dates_list) if oos_dates_list else np.array([], dtype=str)

    avg_is_r_ann = float(np.mean(is_r_ann_list)) if is_r_ann_list else 0.0
    stats_top1 = _summarize_oos_series(oos_top1_all, avg_is_r_ann)
    stats_ens = _summarize_oos_series(oos_ens_all, avg_is_r_ann)

    folds_df = pd.DataFrame(folds)
    prof_folds_pct = float((folds_df["OOS_Net_R"] > 0).mean() * 100.0) if not folds_df.empty else 0.0
    prof_ens_folds_pct = float((folds_df[f"OOS_Top{cfg.wfo_ensemble_top_k}_R"] > 0).mean() * 100.0) if not folds_df.empty else 0.0

    stats_top1["profitable_folds_pct"] = prof_folds_pct
    stats_top1["n_folds"] = len(folds_df)
    stats_top1["ens_net_r"] = stats_ens["net_r"]
    stats_top1["ens_sr_ann"] = stats_ens["sr_ann"]
    stats_top1["ens_max_dd_r"] = stats_ens["max_dd_r"]
    stats_top1["ens_wfe_pct"] = stats_ens["wfe_pct"]
    stats_top1["ens_prof_folds_pct"] = prof_ens_folds_pct

    print(f"\n--- WALK-FORWARD [{mode}] (IS={is_len}d | OOS={oos_len}d | Metryka IS: {cfg.wfo_select_metric} | Okien: {len(folds_df)}) ---")
    print(
        f" WFO TOP-1 OOS : Net = {stats_top1['net_r']:+.2f} R ({stats_top1['oos_r_ann']:+.2f} R/rok) | "
        f"SR_Ann = {stats_top1['sr_ann']:.2f} | Max DD = -{stats_top1['max_dd_r']:.2f} R | "
        f"PF = {stats_top1['pf']:.2f} | WFE = {stats_top1['wfe_pct']:.1f}% | Zyskowne okna: {prof_folds_pct:.1f}%"
    )
    print(
        f" WFO TOP-{cfg.wfo_ensemble_top_k} ENS : Net = {stats_ens['net_r']:+.2f} R ({stats_ens['oos_r_ann']:+.2f} R/rok) | "
        f"SR_Ann = {stats_ens['sr_ann']:.2f} | Max DD = -{stats_ens['max_dd_r']:.2f} R | "
        f"PF = {stats_ens['pf']:.2f} | WFE = {stats_ens['wfe_pct']:.1f}% | Zyskowne okna: {prof_ens_folds_pct:.1f}%"
    )
    print(folds_df.drop(columns=["Mode"]).to_string(index=False))

    s_top1 = pd.Series(oos_top1_all, index=oos_dates_all, name=f"WFO_{mode}_Top1_R")
    s_ens = pd.Series(oos_ens_all, index=oos_dates_all, name=f"WFO_{mode}_Top{cfg.wfo_ensemble_top_k}_R")
    return stats_top1, folds_df, s_top1, s_ens


def print_final_verdict(dsr_res: Dict, pbo_sr: Dict, pbo_net: Dict, wfo_roll: Dict, wfo_anch: Dict):
    def grade(val: float, pass_cond: bool, warn_cond: bool) -> str:
        if pass_cond:
            return "PASS"
        if warn_cond:
            return "WARN"
        return "FAIL"

    g_dsr_raw = grade(dsr_res["best_dsr_raw"], dsr_res["best_dsr_raw"] >= 95.0, dsr_res["best_dsr_raw"] >= 70.0)
    g_dsr_eff = grade(dsr_res["best_dsr_eff"], dsr_res["best_dsr_eff"] >= 95.0, dsr_res["best_dsr_eff"] >= 75.0)
    g_pbo_sr = grade(pbo_sr["pbo_pct"], pbo_sr["pbo_pct"] < 25.0, pbo_sr["pbo_pct"] < 50.0)
    g_pbo_loss = grade(pbo_sr["prob_oos_loss_pct"], pbo_sr["prob_oos_loss_pct"] < 15.0, pbo_sr["prob_oos_loss_pct"] < 35.0)
    g_wfo_roll = grade(wfo_roll["wfe_pct"], wfo_roll["net_r"] > 0 and wfo_roll["wfe_pct"] >= 50.0, wfo_roll["net_r"] > 0)
    g_wfo_anch = grade(wfo_anch["wfe_pct"], wfo_anch["net_r"] > 0 and wfo_anch["wfe_pct"] >= 50.0, wfo_anch["net_r"] > 0)

    grades = [g_dsr_raw, g_pbo_sr, g_pbo_loss, g_wfo_roll, g_wfo_anch]
    n_pass = grades.count("PASS")
    n_fail = grades.count("FAIL")

    print("\n" + "=" * 96)
    print(" [4] KARTA OCENY QUANT — CZY STRATEGIA PRZECHODZI TEST NA PRZEUCZENIE?")
    print("=" * 96)
    print(f" {'Test / Kryterium':<46} | {'Wynik':<24} | {'Próg PASS':<14} | {'Status'}")
    print("-" * 96)
    print(f" {'1. Deflated Sharpe Ratio (DSR, surowe N)':<46} | {dsr_res['best_dsr_raw']:>6.2f}% {'':<16} | {'>= 95%':<14} | [{g_dsr_raw}]")
    print(f" {'   (DSR po korekcie na korelację N_eff)':<46} | {dsr_res['best_dsr_eff']:>6.2f}% (rho={dsr_res['avg_rho']:.2f}) {'':<4} | {'>= 95%':<14} | [{g_dsr_eff}]")
    print(f" {'2. CSCV PBO (selekcja po Sharpe Ratio)':<46} | {pbo_sr['pbo_pct']:>6.2f}% {'':<16} | {'< 25%':<14} | [{g_pbo_sr}]")
    print(f" {'   CSCV PBO (selekcja po Net R - info)':<46} | {pbo_net['pbo_pct']:>6.2f}% {'':<16} | {'< 25%':<14} | [INFO]")
    print(f" {'3. Ryzyko straty OOS w CSCV (Net_R <= 0)':<46} | {pbo_sr['prob_oos_loss_pct']:>6.2f}% {'':<16} | {'< 15%':<14} | [{g_pbo_loss}]")
    print(f" {'4. Walk-Forward ROLLING (OOS Net R / WFE)':<46} | {wfo_roll['net_r']:>+6.2f}R / WFE {wfo_roll['wfe_pct']:>5.1f}% {'':<2} | {'R>0, WFE>=50%':<14} | [{g_wfo_roll}]")
    print(f" {'5. Walk-Forward ANCHORED (OOS Net R / WFE)':<46} | {wfo_anch['net_r']:>+6.2f}R / WFE {wfo_anch['wfe_pct']:>5.1f}% {'':<2} | {'R>0, WFE>=50%':<14} | [{g_wfo_anch}]")
    print("-" * 96)

    if n_fail == 0 and n_pass >= 4:
        verdict = "WERDYKT: PASS — Silna, statystycznie odporna przewaga (niskie ryzyko overfittingu)."
    elif n_fail <= 1 and (wfo_roll["net_r"] > 0 or wfo_anch["net_r"] > 0) and pbo_sr["pbo_pct"] < 50.0:
        verdict = "WERDYKT: WARUNKOWY PASS (WARN) — Przewaga istnieje, ale siatka ma ślady dopasowania. Ogranicz liczbę filtrów lub graj stabilny klaster / Ensemble."
    else:
        verdict = "WERDYKT: FAIL — Wysokie ryzyko przeuczenia parametrów pod historię (overfitting). Nie wdrażaj TOP #1 bez uproszczenia reguł i szerszej próby."

    print(f" {verdict}")
    print("=" * 96)


def main():
    t0 = time.time()
    cfg = ValidatorConfig()

    matrix, dates, combo_ids, opt_df, _ = load_quant_artifacts(cfg)

    # Dopasowanie i filtrowanie ważnych kolumn (min_trades_global oraz niezerowa zmienność)
    opt_by_id = opt_df.set_index("Combo_ID")
    valid_col_indices = []
    valid_cids = []

    for col_i, cid in enumerate(combo_ids):
        if cid in opt_by_id.index:
            tr_cnt = int(opt_by_id.loc[cid, "Trades"])
            std_d = float(np.std(matrix[:, col_i]))
            if tr_cnt >= cfg.min_trades_global and std_d > 1e-12:
                valid_col_indices.append(col_i)
                valid_cids.append(cid)

    if len(valid_col_indices) < 2:
        raise ValueError("Za mało ważnych strategii spełniających min_trades_global do uruchomienia PBO/WFO.")

    valid_matrix = matrix[:, valid_col_indices]
    valid_combo_ids = np.array(valid_cids, dtype=np.int32)
    valid_opt_df = opt_df[opt_df["Combo_ID"].isin(valid_cids)].copy().reset_index(drop=True)
    opt_lookup = valid_opt_df.set_index("Combo_ID").to_dict(orient="index")

    print(f"   Zakwalifikowano {len(valid_cids)} / {len(combo_ids)} strategii (Trades >= {cfg.min_trades_global}).")

    # 1. AUDYT DSR
    dsr_res = run_dsr_audit(valid_matrix, valid_opt_df)

    # 2. AUDYT PBO (CSCV)
    print("\n" + "=" * 96)
    print(" [2] ANALIZA PBO — PROBABILITY OF BACKTEST OVERFITTING (CSCV)")
    print("=" * 96)
    pbo_sr = run_cscv_pbo(valid_matrix, valid_combo_ids, s_blocks=cfg.cscv_blocks_s, metric="SHARPE")
    pbo_net = run_cscv_pbo(valid_matrix, valid_combo_ids, s_blocks=cfg.cscv_blocks_s, metric="NET_R")

    # 3. AUDYT WALK-FORWARD (ROLLING & ANCHORED)
    print("\n" + "=" * 96)
    print(" [3] ANALIZA WALK-FORWARD (ROLLING & ANCHORED OUT-OF-SAMPLE)")
    print("=" * 96)
    wfo_roll, folds_roll, s_roll_1, s_roll_k = run_walk_forward(
        valid_matrix, dates, valid_combo_ids, opt_lookup, cfg, mode="ROLLING"
    )
    wfo_anch, folds_anch, s_anch_1, s_anch_k = run_walk_forward(
        valid_matrix, dates, valid_combo_ids, opt_lookup, cfg, mode="ANCHORED"
    )

    # Eksport raportów WFO do CSV
    all_folds_df = pd.concat([folds_roll, folds_anch], ignore_index=True)
    all_folds_df.to_csv(cfg.export_wfo_folds_csv, index=False)

    eq_df = pd.concat([s_roll_1, s_roll_k, s_anch_1, s_anch_k], axis=1)
    eq_df.index.name = "NY_Date"
    for col in list(eq_df.columns):
        eq_df[f"Cum_{col}"] = eq_df[col].cumsum().round(3)
    eq_df.to_csv(cfg.export_wfo_equity_csv)

    # 4. KOŃCOWY WERDYKT
    print_final_verdict(dsr_res, pbo_sr, pbo_net, wfo_roll, wfo_anch)
    print(f"\n[INFO]: Zapisano raporty WFO -> '{cfg.export_wfo_folds_csv}' oraz '{cfg.export_wfo_equity_csv}' (czas: {time.time() - t0:.2f}s).")


if __name__ == "__main__":
    main()