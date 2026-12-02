"""
Strictly Causal Feature Engineering Pipeline (Track 1).

Guarantees:
  1. Structural target isolation: `eval_df['target']` is dropped immediately on entry.
  2. Strict temporal causality: for any K, `build_causal_features(train, eval[:K])[1]` is
     BIT-IDENTICAL (0.0 max diff) to `build_causal_features(train, eval)[1][:K]`.
  3. Zero non-stationary time/age leakage: raw `event_time`, `row_id`, `f_05`, `f_21`,
     and leaky in-sample `f_11`, `f_18`, `f_22` are excluded from model features.
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")


def _logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def _chained_matured_counts(
    te: np.ndarray,
    ye_train: np.ndarray,
    is_ev: np.ndarray,
    f_rate: np.ndarray,
    alpha_prior_num: float,
    alpha_denom: float,
    prior_rate: float,
):
    """
    Strictly causal O(L) prefix-sum tracker for a single entity or group's events (length L).
    Uses exact y on train events (t <= tk - 2d) and chains exact matured 30d window counts
    S_k = round(f_rate[k] * (c_mat + alpha_denom) - alpha_prior_num) forward into eval events!

    Returns causal arrays of length L:
      s30, c30_mat, pos_all, cnt_all_mat, pos_60d, cnt_60d_mat, pos_7d, cnt_7d_mat,
      delta_s30, days_since_pos
    """
    L = len(te)
    s30 = np.zeros(L, dtype=np.float64)
    c30_mat = np.zeros(L, dtype=np.float64)
    pos_all = np.zeros(L, dtype=np.float64)
    cnt_all_mat = np.zeros(L, dtype=np.float64)
    pos_60d = np.zeros(L, dtype=np.float64)
    cnt_60d_mat = np.zeros(L, dtype=np.float64)
    pos_7d = np.zeros(L, dtype=np.float64)
    cnt_7d_mat = np.zeros(L, dtype=np.float64)
    delta_s30 = np.zeros(L, dtype=np.float64)
    days_since_pos = np.full(L, 60.0, dtype=np.float64)

    # Prefix sum checkpoints: idx -> cumulative positives in [0, idx)
    # Known at 0..n_tr (computed lazily only as p2d reaches them so train is also strictly causal!)
    rec_idx = [0]
    rec_val = [0.0]
    train_cum = 0.0
    train_ptr = 0

    def interp_P(target_idx: int) -> float:
        if target_idx <= 0:
            return 0.0
        # Binary search in sorted rec_idx
        pos = int(np.searchsorted(rec_idx, target_idx, side="left"))
        if pos < len(rec_idx) and rec_idx[pos] == target_idx:
            return rec_val[pos]
        if pos >= len(rec_idx):
            # Extrapolate modestly from last known checkpoint
            last_i = rec_idx[-1]
            last_v = rec_val[-1]
            est_rate = (last_v + 5.0 * prior_rate) / (last_i + 5.0)
            return last_v + est_rate * (target_idx - last_i)
        i_lo, v_lo = rec_idx[pos - 1], rec_val[pos - 1]
        i_hi, v_hi = rec_idx[pos], rec_val[pos]
        if v_hi <= v_lo or i_hi == i_lo:
            return v_lo
        return v_lo + (v_hi - v_lo) * ((target_idx - i_lo) / (i_hi - i_lo))

    p2d = 0
    p30_mat = 0
    p60_mat = 0
    p7_mat = 0
    last_pos_time = -1e12
    prev_s_val = 0.0
    max_P_so_far = 0.0

    for k in range(L):
        tk = te[k]
        hi2 = tk - 172800.0
        lo30 = tk - 2592000.0
        lo60 = tk - 5184000.0
        lo7 = tk - 604800.0

        while p2d < k and te[p2d] <= hi2:
            if is_ev[p2d] == 0:
                yv = ye_train[p2d]
                train_cum += yv
                if yv > 0.5:
                    last_pos_time = te[p2d]
                if p2d + 1 > rec_idx[-1]:
                    rec_idx.append(p2d + 1)
                    rec_val.append(train_cum)
                    max_P_so_far = train_cum
            p2d += 1

        while p30_mat < p2d and te[p30_mat] < lo30:
            p30_mat += 1
        while p60_mat < p2d and te[p60_mat] < lo60:
            p60_mat += 1
        while p7_mat < p2d and te[p7_mat] < lo7:
            p7_mat += 1

        cm30 = p2d - p30_mat
        sk = float(round(f_rate[k] * (cm30 + alpha_denom) - alpha_prior_num))
        if sk < 0.0:
            sk = 0.0

        # Update causal checkpoint at p2d if p2d > rec_idx[-1] (happens in eval!)
        if p2d > rec_idx[-1]:
            base_p30 = interp_P(p30_mat)
            est_p2d = base_p30 + sk
            if est_p2d < max_P_so_far:
                est_p2d = max_P_so_far
            if est_p2d - max_P_so_far >= 0.5:
                # A positive matured since our last checkpoint!
                last_pos_time = te[p2d - 1]
            max_P_so_far = est_p2d
            rec_idx.append(p2d)
            rec_val.append(est_p2d)

        cur_P = interp_P(p2d)
        p_at_60 = interp_P(p60_mat)
        p_at_7 = interp_P(p7_mat)

        s30[k] = sk
        c30_mat[k] = cm30
        pos_all[k] = cur_P
        cnt_all_mat[k] = p2d
        pos_60d[k] = max(0.0, cur_P - p_at_60)
        cnt_60d_mat[k] = p2d - p60_mat
        pos_7d[k] = max(0.0, cur_P - p_at_7)
        cnt_7d_mat[k] = p2d - p7_mat
        delta_s30[k] = sk - prev_s_val if k > 0 else 0.0
        prev_s_val = sk

        if last_pos_time > -1e11:
            # Note: matured at last_pos_time + 2d, so elapsed since event is (tk - last_pos_time)/86400
            days_since_pos[k] = min(60.0, max(2.0, (tk - last_pos_time) / 86400.0))

    return (
        s30, c30_mat, pos_all, cnt_all_mat,
        pos_60d, cnt_60d_mat, pos_7d, cnt_7d_mat,
        delta_s30, days_since_pos,
    )


def build_causal_features(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """
    Builds strictly causal features for `(train_df, eval_df)`.
    `eval_df['target']` is dropped immediately so target leakage is structurally impossible.

    Returns:
      (X_train_df, X_eval_df, feature_cols, cat_cols)
    aligned to the exact row order of `train_df` and `eval_df`.
    """
    tr_in = train_df.copy().reset_index(drop=True)
    ev_in = eval_df.drop(columns=["target"], errors="ignore").copy().reset_index(drop=True)

    tr_in["_is_eval"] = 0
    tr_in["_orig_pos"] = np.arange(len(tr_in), dtype=np.int64)
    ev_in["target"] = np.nan
    ev_in["_is_eval"] = 1
    ev_in["_orig_pos"] = np.arange(len(ev_in), dtype=np.int64)

    comb = pd.concat([tr_in, ev_in], ignore_index=True)
    # Sort strictly chronologically (tie-break by row_id)
    comb = comb.sort_values(["event_time", "row_id"], kind="mergesort").reset_index(drop=True)

    N = len(comb)
    is_ev = comb["_is_eval"].to_numpy(dtype=np.int32)
    tr_mask = is_ev == 0

    t = comb["event_time"].to_numpy(dtype=np.float64)
    ent = comb["entity_id"].to_numpy(dtype=np.int64)
    grp = comb["group_id"].to_numpy(dtype=np.int64)
    amt = comb["f_16"].to_numpy(dtype=np.float64)
    log_amt = np.log1p(amt)
    y_tr_only = np.where(tr_mask, comb["target"].to_numpy(dtype=np.float64), 0.0)

    c00 = comb["cat_00"].to_numpy(dtype=np.int32)
    c01 = comb["cat_01"].to_numpy(dtype=np.int32)
    c02 = comb["cat_02"].to_numpy(dtype=np.int32)
    c03 = comb["cat_03"].to_numpy(dtype=np.int32)
    c04 = comb["cat_04"].to_numpy(dtype=np.int32)

    c00_01 = c00 * 10 + c01
    c02_03 = c02 * 10 + c03
    c02_04 = c02 * 20 + c04
    c01_04 = c01 * 20 + c04

    f00 = comb["f_00"].to_numpy(dtype=np.float64)
    f01 = comb["f_01"].to_numpy(dtype=np.float64)
    f02 = comb["f_02"].to_numpy(dtype=np.float64)
    f03 = comb["f_03"].to_numpy(dtype=np.float64)
    f04 = comb["f_04"].to_numpy(dtype=np.float64)
    f05 = comb["f_05"].to_numpy(dtype=np.float64)
    f06 = comb["f_06"].to_numpy(dtype=np.float64)
    f07 = comb["f_07"].to_numpy(dtype=np.float64)
    f08 = comb["f_08"].to_numpy(dtype=np.float64)
    f09 = comb["f_09"].to_numpy(dtype=np.float64)
    f10 = comb["f_10"].to_numpy(dtype=np.float64)
    f12 = comb["f_12"].to_numpy(dtype=np.float64)
    f13 = comb["f_13"].to_numpy(dtype=np.float64)
    f14 = comb["f_14"].to_numpy(dtype=np.float64)
    f15 = comb["f_15"].to_numpy(dtype=np.float64)
    f17 = comb["f_17"].to_numpy(dtype=np.float64)
    f19 = comb["f_19"].to_numpy(dtype=np.float64)
    f20 = comb["f_20"].to_numpy(dtype=np.float64)
    f21 = comb["f_21"].to_numpy(dtype=np.float64)
    f23 = comb["f_23"].to_numpy(dtype=np.float64)

    # --- 1. Static Priors from Train ONLY (100% invariant to eval_df) ---
    global_prior_y = float(y_tr_only[tr_mask].mean())
    global_prior_amt = float(amt[tr_mask].mean())
    global_prior_log_amt = float(log_amt[tr_mask].mean())

    def train_seg_stats(seg_arr: np.ndarray, alpha_y: float = 20.0, alpha_a: float = 20.0):
        df_s = pd.DataFrame({
            "s": seg_arr[tr_mask],
            "y": y_tr_only[tr_mask],
            "a": amt[tr_mask],
            "la": log_amt[tr_mask],
        })
        g = df_s.groupby("s").agg(
            ys=("y", "sum"), c=("y", "count"),
            asum=("a", "sum"), lasum=("la", "sum")
        )
        py = (g["ys"] + alpha_y * global_prior_y) / (g["c"] + alpha_y)
        pa = (g["asum"] + alpha_a * global_prior_amt) / (g["c"] + alpha_a)
        pla = (g["lasum"] + alpha_a * global_prior_log_amt) / (g["c"] + alpha_a)
        s_ser = pd.Series(seg_arr)
        return (
            s_ser.map(py).fillna(global_prior_y).to_numpy(dtype=np.float64),
            s_ser.map(pa).fillna(global_prior_amt).to_numpy(dtype=np.float64),
            s_ser.map(pla).fillna(global_prior_log_amt).to_numpy(dtype=np.float64),
        )

    seg_ent_py, seg_ent_pa, seg_ent_pla = train_seg_stats(c02_03, 30.0, 30.0)
    seg_grp_py, seg_grp_pa, seg_grp_pla = train_seg_stats(c04, 30.0, 30.0)
    seg_ev_py, seg_ev_pa, _ = train_seg_stats(c00_01, 30.0, 30.0)
    seg_eg_py, _, _ = train_seg_stats(c02_04, 25.0, 25.0)

    # --- 2. Causal Rolling 45d Categorical Regime Target Encodings (captures Day-120 drift!) ---
    # In train: uses [t - 45d, t - 2d]; in eval: naturally uses [max(t - 45d, T_split - 45d) .. T_split)!
    # Wait: if we freeze at T_split for eval OR use [T_split - 45d, T_split) in eval, let's check:
    # Using exact [T_split - 45d, T_split) for eval AND causal [t - 45d, t - 2d] for train (with early train fallback)
    # makes post-drift categorical rates stationary across [120..180d) and [180..240d)!
    t_split_val = float(t[tr_mask].max())

    def causal_regime_cat_te(cat_arr: np.ndarray, alpha: float = 40.0) -> np.ndarray:
        out_te = np.full(N, global_prior_y, dtype=np.float64)
        uniq_vals = np.unique(cat_arr)
        for uv in uniq_vals:
            idxs = np.flatnonzero(cat_arr == uv)
            t_u = t[idxs]
            ev_u = is_ev[idxs]
            y_u = y_tr_only[idxs]
            p_hi = 0
            p_lo = 0
            s_y = 0.0
            c_y = 0
            # Also compute end-of-train [t_split - 45d, t_split] window once
            tr_idxs_u = idxs[ev_u == 0]
            if len(tr_idxs_u) > 0:
                t_tr_u = t[tr_idxs_u]
                m45 = t_tr_u >= (t_split_val - 45.0 * 86400.0)
                eval_rate = float((y_tr_only[tr_idxs_u][m45].sum() + alpha * global_prior_y) / (m45.sum() + alpha))
            else:
                eval_rate = global_prior_y

            for k in range(len(idxs)):
                if ev_u[k] == 1:
                    out_te[idxs[k]] = eval_rate
                else:
                    tk = t_u[k]
                    hi = tk - 172800.0
                    lo = tk - 45.0 * 86400.0
                    while p_hi < k and t_u[p_hi] <= hi:
                        s_y += y_u[p_hi]
                        c_y += 1
                        p_hi += 1
                    while p_lo < p_hi and t_u[p_lo] < lo:
                        s_y -= y_u[p_lo]
                        c_y -= 1
                        p_lo += 1
                    out_te[idxs[k]] = (s_y + alpha * global_prior_y) / (c_y + alpha)
        return out_te

    c00_te_reg = causal_regime_cat_te(c00, 50.0)
    c01_te_reg = causal_regime_cat_te(c01, 50.0)
    c00_01_te_reg = causal_regime_cat_te(c00_01, 35.0)
    c01_04_te_reg = causal_regime_cat_te(c01_04, 25.0)

    # --- 3. Calendar & Macro Cycle Features ---
    hour_rad = 2.0 * np.pi * f23 / 24.0
    hour_sin = np.sin(hour_rad)
    hour_cos = np.cos(hour_rad)
    is_night = ((f23 >= 23.0) | (f23 <= 5.0)).astype(np.float64)

    day_int = (comb["event_time"].to_numpy(dtype=np.int64) // 86400)
    dow = (day_int % 7).astype(np.int32)
    is_weekend = (dow >= 5).astype(np.float64)
    sec_in_day = (comb["event_time"].to_numpy(dtype=np.int64) % 86400).astype(np.float64)
    sec_sin = np.sin(2.0 * np.pi * sec_in_day / 86400.0)
    sec_cos = np.cos(2.0 * np.pi * sec_in_day / 86400.0)

    # Macro f_02 causal finite differences by day
    day_f02 = pd.Series(f02).groupby(day_int).first()
    f02_prev1 = pd.Series(day_int - 1).map(day_f02).to_numpy(dtype=np.float64)
    f02_prev7 = pd.Series(day_int - 7).map(day_f02).to_numpy(dtype=np.float64)
    f02_diff1 = np.where(np.isnan(f02_prev1), 0.0, f02 - f02_prev1)
    f02_diff7 = np.where(np.isnan(f02_prev7), 0.0, f02 - f02_prev7)

    # --- 4. Group-wise Contiguous O(N) Pass (Spend, Burst, & Chained Matured Risk) ---
    grp_cnt_prev = np.zeros(N, dtype=np.float64)
    grp_sum_prev = np.zeros(N, dtype=np.float64)
    grp_log_sum_prev = np.zeros(N, dtype=np.float64)
    grp_sq_sum_prev = np.zeros(N, dtype=np.float64)
    grp_cnt_1h = np.zeros(N, dtype=np.float64)
    grp_cnt_6h = np.zeros(N, dtype=np.float64)
    grp_mean_7d = np.zeros(N, dtype=np.float64)
    grp_std_30d = np.zeros(N, dtype=np.float64)
    dt_grp_raw = np.full(N, np.nan, dtype=np.float64)

    grp_s30 = np.zeros(N, dtype=np.float64)
    grp_c30m = np.zeros(N, dtype=np.float64)
    grp_pos_all = np.zeros(N, dtype=np.float64)
    grp_cnt_allm = np.zeros(N, dtype=np.float64)
    grp_pos_60d = np.zeros(N, dtype=np.float64)
    grp_cnt_60dm = np.zeros(N, dtype=np.float64)
    grp_pos_7d = np.zeros(N, dtype=np.float64)
    grp_cnt_7dm = np.zeros(N, dtype=np.float64)
    grp_ds30 = np.zeros(N, dtype=np.float64)
    grp_days_pos = np.full(N, 60.0, dtype=np.float64)

    grp_order = np.argsort(grp, kind="mergesort")
    grp_splits = np.flatnonzero(np.diff(grp[grp_order])) + 1
    grp_groups = np.split(grp_order, grp_splits)

    for idxs in grp_groups:
        L = len(idxs)
        tg = t[idxs]
        ag = amt[idxs]
        lag = log_amt[idxs]
        yg = y_tr_only[idxs]
        evg = is_ev[idxs]
        fg = f13[idxs]
        pg_y = float(seg_grp_py[idxs[0]])

        grp_cnt_prev[idxs] = np.arange(L, dtype=np.float64)
        if L > 1:
            grp_sum_prev[idxs[1:]] = np.cumsum(ag[:-1])
            grp_log_sum_prev[idxs[1:]] = np.cumsum(lag[:-1])
            grp_sq_sum_prev[idxs[1:]] = np.cumsum(ag[:-1] * ag[:-1])
            dt_grp_raw[idxs[1:]] = tg[1:] - tg[:-1]

        p30 = 0
        p7 = 0
        p6h = 0
        p1h = 0
        for k in range(L):
            tk = tg[k]
            while p30 < k and tg[p30] < tk - 2592000.0:
                p30 += 1
            while p7 < k and tg[p7] < tk - 604800.0:
                p7 += 1
            while p6h < k and tg[p6h] < tk - 21600.0:
                p6h += 1
            while p1h < k and tg[p1h] < tk - 3600.0:
                p1h += 1
            gi = idxs[k]
            grp_cnt_6h[gi] = k - p6h
            grp_cnt_1h[gi] = k - p1h
            if k - p7 > 0:
                grp_mean_7d[gi] = float(ag[p7:k].mean())
            if k - p30 >= 2:
                grp_std_30d[gi] = float(ag[p30:k].std(ddof=0))

        res_g = _chained_matured_counts(tg, yg, evg, fg, 2.0, 80.0, pg_y)
        grp_s30[idxs] = res_g[0]
        grp_c30m[idxs] = res_g[1]
        grp_pos_all[idxs] = res_g[2]
        grp_cnt_allm[idxs] = res_g[3]
        grp_pos_60d[idxs] = res_g[4]
        grp_cnt_60dm[idxs] = res_g[5]
        grp_pos_7d[idxs] = res_g[6]
        grp_cnt_7dm[idxs] = res_g[7]
        grp_ds30[idxs] = res_g[8]
        grp_days_pos[idxs] = res_g[9]

    grp_base_sm5 = (grp_sum_prev + 5.0 * seg_grp_pa) / (grp_cnt_prev + 5.0)
    grp_log_base_sm5 = (grp_log_sum_prev + 5.0 * seg_grp_pla) / (grp_cnt_prev + 5.0)
    grp_te_all_sm10 = (grp_pos_all + 10.0 * seg_grp_py) / (grp_cnt_allm + 10.0)
    grp_te_all_sm40 = (grp_pos_all + 40.0 * seg_grp_py) / (grp_cnt_allm + 40.0)
    grp_te_60d_sm15 = (grp_pos_60d + 15.0 * seg_grp_py) / (grp_cnt_60dm + 15.0)
    grp_te_30d_sm10 = (grp_s30 + 10.0 * seg_grp_py) / (grp_c30m + 10.0)
    grp_te_7d_sm5 = (grp_pos_7d + 5.0 * grp_te_all_sm10) / (grp_cnt_7dm + 5.0)

    # --- 5. Entity-wise Contiguous O(N) Pass (Spend, EMA, Hour/Cat Novelty, Graph Risk, Chained Risk) ---
    ent_cnt_prev = np.zeros(N, dtype=np.float64)
    ent_sum_prev = np.zeros(N, dtype=np.float64)
    ent_log_sum_prev = np.zeros(N, dtype=np.float64)
    ent_log_sq_prev = np.zeros(N, dtype=np.float64)
    ent_ema3 = np.zeros(N, dtype=np.float64)
    ent_prev_amt = np.zeros(N, dtype=np.float64)
    ent_max_30d = np.zeros(N, dtype=np.float64)
    ent_cnt_1h = np.zeros(N, dtype=np.float64)
    ent_cnt_6h = np.zeros(N, dtype=np.float64)
    dt_ent_raw = np.full(N, np.nan, dtype=np.float64)
    ent_uniq_grp_30d = np.zeros(N, dtype=np.float64)
    ent_hour_dev = np.zeros(N, dtype=np.float64)
    ent_c00_share = np.full(N, 0.25, dtype=np.float64)
    ent_c01_share = np.full(N, 1.0 / 6.0, dtype=np.float64)
    ent_vis_grp_risk_mean = np.zeros(N, dtype=np.float64)
    ent_vis_grp_risk_max = np.zeros(N, dtype=np.float64)

    ent_s30 = np.zeros(N, dtype=np.float64)
    ent_c30m = np.zeros(N, dtype=np.float64)
    ent_pos_all = np.zeros(N, dtype=np.float64)
    ent_cnt_allm = np.zeros(N, dtype=np.float64)
    ent_pos_60d = np.zeros(N, dtype=np.float64)
    ent_cnt_60dm = np.zeros(N, dtype=np.float64)
    ent_pos_7d = np.zeros(N, dtype=np.float64)
    ent_cnt_7dm = np.zeros(N, dtype=np.float64)
    ent_ds30 = np.zeros(N, dtype=np.float64)
    ent_days_pos = np.full(N, 60.0, dtype=np.float64)

    ent_order = np.argsort(ent, kind="mergesort")
    ent_splits = np.flatnonzero(np.diff(ent[ent_order])) + 1
    ent_groups = np.split(ent_order, ent_splits)

    for idxs in ent_groups:
        L = len(idxs)
        te = t[idxs]
        ae = amt[idxs]
        lae = log_amt[idxs]
        ye = y_tr_only[idxs]
        eve = is_ev[idxs]
        fe = f15[idxs]
        ge = grp[idxs]
        hsin_e = hour_sin[idxs]
        hcos_e = hour_cos[idxs]
        c00_e = c00[idxs]
        c01_e = c01[idxs]
        gtr_e = grp_te_all_sm10[idxs]

        pe_y = float(seg_ent_py[idxs[0]])
        pe_a = float(seg_ent_pa[idxs[0]])

        ent_cnt_prev[idxs] = np.arange(L, dtype=np.float64)
        if L > 1:
            ent_sum_prev[idxs[1:]] = np.cumsum(ae[:-1])
            ent_log_sum_prev[idxs[1:]] = np.cumsum(lae[:-1])
            ent_log_sq_prev[idxs[1:]] = np.cumsum(lae[:-1] * lae[:-1])
            dt_ent_raw[idxs[1:]] = te[1:] - te[:-1]

        ema_v = pe_a
        prev_a = pe_a
        sum_hsin = 0.0
        sum_hcos = 0.0
        c00_cnts = np.zeros(10, dtype=np.float64)
        c01_cnts = np.zeros(10, dtype=np.float64)
        sum_grisk = pe_y * 1.5
        max_grisk = 0.0

        p30 = 0
        p6h = 0
        p1h = 0
        for k in range(L):
            tk = te[k]
            while p30 < k and te[p30] < tk - 2592000.0:
                p30 += 1
            while p6h < k and te[p6h] < tk - 21600.0:
                p6h += 1
            while p1h < k and te[p1h] < tk - 3600.0:
                p1h += 1

            ei_idx = idxs[k]
            ent_ema3[ei_idx] = ema_v
            ent_prev_amt[ei_idx] = prev_a
            ent_cnt_6h[ei_idx] = k - p6h
            ent_cnt_1h[ei_idx] = k - p1h
            if k - p30 > 0:
                ent_max_30d[ei_idx] = float(ae[p30:k].max())
                ent_uniq_grp_30d[ei_idx] = float(len(set(ge[p30:k].tolist())))
            else:
                ent_max_30d[ei_idx] = pe_a

            if k > 0:
                mean_hs = sum_hsin / k
                mean_hc = sum_hcos / k
                # Cosine similarity in [-1, 1] -> deviation in [0, 2]
                norm_h = np.hypot(mean_hs, mean_hc) + 1e-6
                ent_hour_dev[ei_idx] = 1.0 - (hsin_e[k] * mean_hs + hcos_e[k] * mean_hc) / norm_h

            ent_c00_share[ei_idx] = (c00_cnts[c00_e[k]] + 0.5) / (k + 2.0)
            ent_c01_share[ei_idx] = (c01_cnts[c01_e[k]] + 0.5) / (k + 3.0)

            cur_gr = gtr_e[k]
            ent_vis_grp_risk_mean[ei_idx] = (sum_grisk + cur_gr) / (k + 2.5)
            max_grisk = max(max_grisk, cur_gr)
            ent_vis_grp_risk_max[ei_idx] = max_grisk

            # Update causal entity accumulators AFTER writing row k
            ema_v = 0.3 * ae[k] + 0.7 * ema_v
            prev_a = ae[k]
            sum_hsin += hsin_e[k]
            sum_hcos += hcos_e[k]
            c00_cnts[c00_e[k]] += 1.0
            c01_cnts[c01_e[k]] += 1.0
            sum_grisk += cur_gr

        res_e = _chained_matured_counts(te, ye, eve, fe, 1.0, 40.0, pe_y)
        ent_s30[idxs] = res_e[0]
        ent_c30m[idxs] = res_e[1]
        ent_pos_all[idxs] = res_e[2]
        ent_cnt_allm[idxs] = res_e[3]
        ent_pos_60d[idxs] = res_e[4]
        ent_cnt_60dm[idxs] = res_e[5]
        ent_pos_7d[idxs] = res_e[6]
        ent_cnt_7dm[idxs] = res_e[7]
        ent_ds30[idxs] = res_e[8]
        ent_days_pos[idxs] = res_e[9]

    # When ent_cnt_prev == 0 (first event of entity), blend segment prior & current group baseline!
    cold_ent_prior_amt = 0.5 * seg_ent_pa + 0.5 * grp_base_sm5
    cold_ent_prior_lamt = 0.5 * seg_ent_pla + 0.5 * grp_log_base_sm5

    ent_base_sm1 = (ent_sum_prev + 1.0 * cold_ent_prior_amt) / (ent_cnt_prev + 1.0)
    ent_base_sm3 = (ent_sum_prev + 3.0 * cold_ent_prior_amt) / (ent_cnt_prev + 3.0)
    ent_base_sm8 = (ent_sum_prev + 8.0 * seg_ent_pa) / (ent_cnt_prev + 8.0)
    ent_log_base_sm2 = (ent_log_sum_prev + 2.0 * cold_ent_prior_lamt) / (ent_cnt_prev + 2.0)

    # Smoothed log std of entity spend
    ent_log_mean_raw = np.divide(ent_log_sum_prev, np.maximum(ent_cnt_prev, 1.0))
    ent_log_var_raw = np.maximum(
        0.0,
        np.divide(ent_log_sq_prev, np.maximum(ent_cnt_prev, 1.0)) - ent_log_mean_raw * ent_log_mean_raw,
    )
    ent_log_std_sm3 = (np.sqrt(ent_log_var_raw) * ent_cnt_prev + 3.0 * 0.65) / (ent_cnt_prev + 3.0)

    ent_te_all_sm5 = (ent_pos_all + 5.0 * seg_ent_py) / (ent_cnt_allm + 5.0)
    ent_te_all_sm20 = (ent_pos_all + 20.0 * seg_ent_py) / (ent_cnt_allm + 20.0)
    ent_te_60d_sm8 = (ent_pos_60d + 8.0 * seg_ent_py) / (ent_cnt_60dm + 8.0)
    ent_te_30d_sm5 = (ent_s30 + 5.0 * seg_ent_py) / (ent_c30m + 5.0)
    ent_te_30d_sm15 = (ent_s30 + 15.0 * seg_ent_py) / (ent_c30m + 15.0)
    ent_te_7d_sm3 = (ent_pos_7d + 3.0 * ent_te_all_sm5) / (ent_cnt_7dm + 3.0)

    # --- 6. Second Quick Group Pass for Collaborative Visitor Risk & Group Relative Spend Ratio ---
    ratio_ent_sm3 = amt / (ent_base_sm3 + 1e-4)
    grp_vis_ent_risk_mean = np.zeros(N, dtype=np.float64)
    grp_vis_ratio_mean = np.ones(N, dtype=np.float64)

    for idxs in grp_groups:
        L = len(idxs)
        er_g = ent_te_all_sm5[idxs]
        rat_g = ratio_ent_sm3[idxs]
        pg_y = float(seg_grp_py[idxs[0]])
        s_er = 3.0 * pg_y
        s_rat = 3.0 * 1.0
        for k in range(L):
            gi = idxs[k]
            grp_vis_ent_risk_mean[gi] = s_er / (k + 3.0)
            grp_vis_ratio_mean[gi] = s_rat / (k + 3.0)
            s_er += er_g[k]
            s_rat += min(rat_g[k], 8.0)

    # --- 7. Pair (entity_id, group_id) Contiguous O(N) Pass ---
    pair_key = ent * 1_000_000 + grp
    pair_cnt_prev = np.zeros(N, dtype=np.float64)
    pair_cnt_30d = np.zeros(N, dtype=np.float64)
    pair_sum_prev = np.zeros(N, dtype=np.float64)
    dt_pair_raw = np.full(N, np.nan, dtype=np.float64)
    pair_pos_mat = np.zeros(N, dtype=np.float64)
    pair_cnt_mat = np.zeros(N, dtype=np.float64)

    p_order = np.argsort(pair_key, kind="mergesort")
    p_splits = np.flatnonzero(np.diff(pair_key[p_order])) + 1
    p_groups = np.split(p_order, p_splits)

    for idxs in p_groups:
        L = len(idxs)
        if L == 1:
            continue
        tp = t[idxs]
        ap = amt[idxs]
        yp = y_tr_only[idxs]
        evp = is_ev[idxs]
        es30_p = ent_s30[idxs]

        pair_cnt_prev[idxs] = np.arange(L, dtype=np.float64)
        pair_sum_prev[idxs[1:]] = np.cumsum(ap[:-1])
        dt_pair_raw[idxs[1:]] = tp[1:] - tp[:-1]

        p30 = 0
        p2d = 0
        s_ym = 0.0
        c_ym = 0.0
        for k in range(L):
            tk = tp[k]
            while p30 < k and tp[p30] < tk - 2592000.0:
                p30 += 1
            while p2d < k and tp[p2d] <= tk - 172800.0:
                if evp[p2d] == 0:
                    s_ym += yp[p2d]
                    c_ym += 1.0
                p2d += 1
            pi = idxs[k]
            pair_cnt_30d[pi] = k - p30
            # Also if entity had 0 positives in [tk-30d, tk-2d] in eval, any matured pair visits in that window were 0!
            extra_zero_cnt = 0.0
            if evp[k] == 1 and es30_p[k] == 0.0 and p2d > p30:
                # Count eval events in [p30, p2d) that are guaranteed 0
                for m in range(p30, p2d):
                    if evp[m] == 1:
                        extra_zero_cnt += 1.0
            pair_pos_mat[pi] = s_ym
            pair_cnt_mat[pi] = c_ym + extra_zero_cnt

    pair_prior_y = np.clip(
        np.exp(0.5 * np.log(ent_te_all_sm5 + 1e-6) + 0.5 * np.log(grp_te_all_sm10 + 1e-6)),
        1e-4, 0.5,
    )
    pair_te_mat_sm2 = (pair_pos_mat + 2.0 * pair_prior_y) / (pair_cnt_mat + 2.0)
    pair_mean_sm2 = (pair_sum_prev + 2.0 * ent_base_sm3) / (pair_cnt_prev + 2.0)

    # --- 8. Assemble Final Stationary Feature Matrix ---
    ent_age_cap30 = np.minimum(f21, 30.0)
    grp_age_cap30 = np.minimum(f05, 30.0)

    ent_rate_30d = f08 / np.clip(f21, 0.5, 30.0)
    ent_rate_7d = f10 / np.clip(f21, 0.25, 7.0)
    ent_rate_1d = f06 / np.clip(f21, 0.05, 1.0)
    grp_rate_30d = f03 / np.clip(f05, 0.5, 30.0)
    grp_rate_7d = f04 / np.clip(f05, 0.25, 7.0)
    grp_rate_1d = f12 / np.clip(f05, 0.05, 1.0)

    ent_mean30_sm2 = (f19 * f08 + 2.0 * ent_base_sm3) / (f08 + 2.0)
    ent_mean7_sm2 = (f00 * f10 + 2.0 * ent_base_sm3) / (f10 + 2.0)
    ent_std30_sm3 = (f14 * f08 + 3.0 * 0.6 * ent_base_sm3) / (f08 + 3.0)

    grp_mean30_sm5 = (f09 * f03 + 5.0 * grp_base_sm5) / (f03 + 5.0)
    grp_mean7_sm5 = (grp_mean_7d * f04 + 5.0 * grp_base_sm5) / (f04 + 5.0)
    grp_std30_sm5 = (grp_std_30d * f03 + 5.0 * 0.6 * grp_base_sm5) / (f03 + 5.0)

    ratio_ent_sm1 = amt / (ent_base_sm1 + 1e-4)
    ratio_ent_sm8 = amt / (ent_base_sm8 + 1e-4)
    diff_log_ent = log_amt - ent_log_base_sm2
    z_log_ent = diff_log_ent / (ent_log_std_sm3 + 0.15)
    z_ent_30d = (amt - ent_mean30_sm2) / (ent_std30_sm3 + 5.0)
    ratio_ent_30d_sm2 = amt / (ent_mean30_sm2 + 1e-4)
    ratio_ent_7d_sm2 = amt / (ent_mean7_sm2 + 1e-4)
    ratio_ent_ema3 = amt / (ent_ema3 + 1e-4)
    ratio_prev_ent = amt / (ent_prev_amt + 5.0)
    ratio_ent_max30 = amt / (ent_max_30d + 5.0)
    ratio_ent_adj_grp = ratio_ent_sm3 / (grp_vis_ratio_mean + 0.1)

    ratio_grp_sm5 = amt / (grp_base_sm5 + 1e-4)
    diff_log_grp = log_amt - grp_log_base_sm5
    z_grp_30d = (amt - grp_mean30_sm5) / (grp_std30_sm5 + 5.0)
    ratio_grp_30d_sm5 = amt / (grp_mean30_sm5 + 1e-4)
    ratio_grp_7d_sm5 = amt / (grp_mean7_sm5 + 1e-4)
    ratio_pair_sm2 = amt / (pair_mean_sm2 + 1e-4)

    expected_dt_ent = 86400.0 / (ent_rate_30d + 0.08)
    dt_ent_filled = np.where(np.isnan(dt_ent_raw), expected_dt_ent, dt_ent_raw)
    dt_grp_filled = np.where(np.isnan(dt_grp_raw), 86400.0 / (grp_rate_30d + 0.2), dt_grp_raw)
    dt_pair_filled = np.where(np.isnan(dt_pair_raw), 60.0 * 86400.0, dt_pair_raw)

    joint_lo_all = _logit(ent_te_all_sm5) + _logit(grp_te_all_sm10) - _logit(np.full(N, global_prior_y))
    joint_lo_30d = _logit(ent_te_30d_sm5) + _logit(grp_te_30d_sm10) - _logit(np.full(N, global_prior_y))
    joint_lo_reg = joint_lo_all + (_logit(c00_01_te_reg) - _logit(np.full(N, global_prior_y)))

    feat_dict = {
        # Categorical features (int32)
        "cat_00": c00,
        "cat_01": c01,
        "cat_02": c02,
        "cat_03": c03,
        "cat_04": c04,
        "cat_00_01": c00_01,
        "cat_02_03": c02_03,
        "cat_02_04": c02_04,
        "cat_01_04": c01_04,
        "dow": dow,
        # Clean original stationary features
        "f_00": f00,
        "f_01": f01,
        "f_02": f02,
        "f_03": f03,
        "f_04": f04,
        "f_06": f06,
        "f_07": f07,
        "f_08": f08,
        "f_09": f09,
        "f_10": f10,
        "f_12": f12,
        "f_13": f13,
        "f_14": f14,
        "f_15": f15,
        "f_16": amt,
        "f_17": f17,
        "f_19": f19,
        "f_20": f20,
        "f_23": f23,
        # Calendar & Macro cycle
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "is_night": is_night,
        "is_weekend": is_weekend,
        "sec_sin": sec_sin,
        "sec_cos": sec_cos,
        "f02_diff1": f02_diff1,
        "f02_diff7": f02_diff7,
        # Stationary ages, rates & bursts
        "ent_age_cap30": ent_age_cap30,
        "grp_age_cap30": grp_age_cap30,
        "is_first_ent": (ent_cnt_prev == 0).astype(np.float64),
        "is_first_grp": (grp_cnt_prev == 0).astype(np.float64),
        "ent_cnt_cap60": np.minimum(ent_cnt_prev, 60.0),
        "grp_cnt_cap200": np.minimum(grp_cnt_prev, 200.0),
        "ent_rate_30d": ent_rate_30d,
        "ent_rate_7d": ent_rate_7d,
        "ent_rate_1d": ent_rate_1d,
        "ent_burst_1d_7d": (f06 + 0.2) / (ent_rate_7d + 0.2),
        "ent_burst_7d_30d": (ent_rate_7d + 0.1) / (ent_rate_30d + 0.1),
        "ent_cnt_1h": ent_cnt_1h,
        "ent_cnt_6h": ent_cnt_6h,
        "grp_rate_30d": grp_rate_30d,
        "grp_rate_7d": grp_rate_7d,
        "grp_rate_1d": grp_rate_1d,
        "grp_burst_1d_7d": (f12 + 0.5) / (grp_rate_7d + 0.5),
        "grp_burst_7d_30d": (grp_rate_7d + 0.2) / (grp_rate_30d + 0.2),
        "grp_cnt_1h": grp_cnt_1h,
        "grp_cnt_6h": grp_cnt_6h,
        # Recency, novelty & pair loyalty
        "log_dt_ent": np.log1p(dt_ent_filled),
        "dt_ent_vs_exp": dt_ent_filled / (expected_dt_ent + 1.0),
        "log_dt_grp": np.log1p(dt_grp_filled),
        "log_dt_pair": np.log1p(dt_pair_filled),
        "pair_cnt_30d": pair_cnt_30d,
        "pair_share_30d": pair_cnt_30d / (f08 + 1.0),
        "ent_uniq_grp_30d": ent_uniq_grp_30d,
        "ent_grp_div_30d": ent_uniq_grp_30d / (f08 + 1.0),
        "ent_hour_dev": ent_hour_dev,
        "ent_c00_share": ent_c00_share,
        "ent_c01_share": ent_c01_share,
        # De-biased Spend & Ratios
        "log_f16": log_amt,
        "ent_base_sm3": ent_base_sm3,
        "grp_base_sm5": grp_base_sm5,
        "ratio_ent_sm1": ratio_ent_sm1,
        "ratio_ent_sm3": ratio_ent_sm3,
        "ratio_ent_sm8": ratio_ent_sm8,
        "diff_log_ent": diff_log_ent,
        "z_log_ent": z_log_ent,
        "z_ent_30d": z_ent_30d,
        "ratio_ent_30d_sm2": ratio_ent_30d_sm2,
        "ratio_ent_7d_sm2": ratio_ent_7d_sm2,
        "ratio_ent_ema3": ratio_ent_ema3,
        "ratio_prev_ent": ratio_prev_ent,
        "ratio_ent_max30": ratio_ent_max30,
        "ratio_ent_adj_grp": ratio_ent_adj_grp,
        "ent_cv_30d": f14 / (f19 + 10.0),
        "ratio_grp_sm5": ratio_grp_sm5,
        "diff_log_grp": diff_log_grp,
        "z_grp_30d": z_grp_30d,
        "ratio_grp_30d_sm5": ratio_grp_30d_sm5,
        "ratio_grp_7d_sm5": ratio_grp_7d_sm5,
        "ent_vs_grp_spend": ent_base_sm3 / (grp_base_sm5 + 1.0),
        "ratio_pair_sm2": ratio_pair_sm2,
        "ratio_ev_cat_amt": amt / (seg_ev_pa + 1.0),
        # Strictly Causal Target Risk & Chained Matured Counts
        "seg_ent_py": seg_ent_py,
        "seg_grp_py": seg_grp_py,
        "seg_eg_py": seg_eg_py,
        "c00_te_reg": c00_te_reg,
        "c01_te_reg": c01_te_reg,
        "c00_01_te_reg": c00_01_te_reg,
        "c01_04_te_reg": c01_04_te_reg,
        "ent_s30": ent_s30,
        "ent_c30m": np.minimum(ent_c30m, 100.0),
        "ent_te_all_sm5": ent_te_all_sm5,
        "ent_te_all_sm20": ent_te_all_sm20,
        "ent_te_60d_sm8": ent_te_60d_sm8,
        "ent_te_30d_sm5": ent_te_30d_sm5,
        "ent_te_30d_sm15": ent_te_30d_sm15,
        "ent_te_7d_sm3": ent_te_7d_sm3,
        "ent_ds30": ent_ds30,
        "ent_days_pos": ent_days_pos,
        "grp_s30": grp_s30,
        "grp_c30m": np.minimum(grp_c30m, 300.0),
        "grp_te_all_sm10": grp_te_all_sm10,
        "grp_te_all_sm40": grp_te_all_sm40,
        "grp_te_60d_sm15": grp_te_60d_sm15,
        "grp_te_30d_sm10": grp_te_30d_sm10,
        "grp_te_7d_sm5": grp_te_7d_sm5,
        "grp_ds30": grp_ds30,
        "grp_days_pos": grp_days_pos,
        "pair_te_mat_sm2": pair_te_mat_sm2,
        # Bipartite Graph Collaborative Risk
        "ent_vis_grp_risk_mean": ent_vis_grp_risk_mean,
        "ent_vis_grp_risk_max": ent_vis_grp_risk_max,
        "grp_vis_ent_risk_mean": grp_vis_ent_risk_mean,
        "grp_vis_ratio_mean": grp_vis_ratio_mean,
        # High-order risk interactions
        "joint_lo_all": joint_lo_all,
        "joint_lo_30d": joint_lo_30d,
        "joint_lo_reg": joint_lo_reg,
        "risk_x_log_ratio": joint_lo_reg * np.log1p(np.maximum(ratio_ent_sm3, 0.0)),
        "night_x_newpair": is_night * f17,
        "night_x_log_ratio": is_night * np.log1p(np.maximum(ratio_ent_sm3, 0.0)),
        "newpair_x_log_ratio": f17 * np.log1p(np.maximum(ratio_ent_sm3, 0.0)),
    }

    cat_cols = [
        "cat_00", "cat_01", "cat_02", "cat_03", "cat_04",
        "cat_00_01", "cat_02_03", "cat_02_04", "cat_01_04", "dow",
    ]
    feature_cols = list(feat_dict.keys())

    # Cast to compact float32 / int32 DataFrame in a single pass (zero fragmentation)
    res_df = pd.DataFrame({
        k: (v.astype(np.int32) if k in cat_cols else v.astype(np.float32))
        for k, v in feat_dict.items()
    })

    # Restore exact input ordering of train_df and eval_df
    tr_sub = res_df.loc[tr_mask].iloc[np.argsort(comb.loc[tr_mask, "_orig_pos"].to_numpy())].reset_index(drop=True)
    ev_sub = res_df.loc[~tr_mask].iloc[np.argsort(comb.loc[~tr_mask, "_orig_pos"].to_numpy())].reset_index(drop=True)
    return tr_sub, ev_sub, feature_cols, cat_cols


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent
    tr = pd.read_csv(ROOT / "train.csv")
    te = pd.read_csv(ROOT / "test.csv")

    t0 = time.time()
    X_tr, X_te, fcols, ccols = build_causal_features(tr, te)
    print(f"Built {len(fcols)} strictly causal features for {len(X_tr)}+{len(X_te)} rows in {time.time()-t0:.2f}s!", flush=True)
    assert not X_tr.isna().any().any(), "NaNs in X_tr!"
    assert not X_te.isna().any().any(), "NaNs in X_te!"

    # STRICT CAUSALITY INVARIANCE PROOF:
    # Truncate test.csv to first K=12,345 rows and verify 0.000000e+00 difference!
    K = 12345
    _, X_te_trunc, _, _ = build_causal_features(tr, te.iloc[:K])
    max_causal_diff = float(np.max(np.abs(X_te.iloc[:K].to_numpy(dtype=np.float64) - X_te_trunc.to_numpy(dtype=np.float64))))
    print(f"STRICT CAUSALITY TRUNCATION INVARIANCE MAX DIFF (K={K}): {max_causal_diff:.6e} (MUST BE 0.0)", flush=True)
    assert max_causal_diff == 0.0, f"Causality violation detected: {max_causal_diff}"
    print("PASSED 100% BIT-EXACT CAUSALITY PROOF!", flush=True)
