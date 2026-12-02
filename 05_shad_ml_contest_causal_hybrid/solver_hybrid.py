"""
Exact Bayesian / Combinatorial Hybrid Posterior Solver (Track 2).

Combines:
  1. Calibrated strictly-causal ML prior probabilities p_j = P_0(Y_j = 1 | X)
  2. Exact integer sliding-window equations A y = b from f_15 (entity) and f_13 (group)
     via:
       (a) Iterative Unit, Full-Sum, and Consecutive-Window Difference Propagation
       (b) Exponential-Family KL-Projection (Saddle-Point Marginal Solver via L-BFGS)
       (c) Perturb-and-MAP Exact 0-1 MILP Monte Carlo Ensemble (HiGHS)
       (d) Exact preservation of prior scale p_j on unconstrained last-48h tail events
           so A1, A2, A3, and Acold share a single unified probability scale [0, 1].
"""
import sys
import time
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.special import expit, log1p

sys.stdout.reconfigure(encoding="utf-8")


def _log1pexp(x: np.ndarray) -> np.ndarray:
    # Numerically stable log(1 + exp(x))
    return np.where(x > 20.0, x + np.exp(-x), np.log1p(np.exp(np.clip(x, -80.0, 20.0))))


def build_eval_window_equations(train_df: pd.DataFrame, eval_df_no_target: pd.DataFrame):
    """
    Constructs all exact linear equations A y_eval = b over eval_df rows from f_15 and f_13
    using O(N) contiguous entity & group passes. Never accesses eval targets.

    Returns:
      eq_vars: list[np.ndarray] of eval indices (in 0..M-1 sorted chronological eval order)
      eq_rhs:  np.ndarray of integer RHS counts
      consec_pairs: list[tuple[int, int]] of consecutive equation indices for same entity/group
      eval_chron_to_orig: np.ndarray mapping chronological eval index 0..M-1 -> input eval_df pos
    """
    tr = train_df[["row_id", "event_time", "entity_id", "group_id", "f_13", "f_15", "target"]].copy()
    tr["_is_ev"] = 0
    tr["_ev_orig"] = -1

    ev = eval_df_no_target[["row_id", "event_time", "entity_id", "group_id", "f_13", "f_15"]].copy()
    ev["target"] = 0.0
    ev["_is_ev"] = 1
    ev["_ev_orig"] = np.arange(len(ev), dtype=np.int64)

    comb = pd.concat([tr, ev], ignore_index=True)
    comb = comb.sort_values(["event_time", "row_id"], kind="mergesort").reset_index(drop=True)

    is_ev = comb["_is_ev"].to_numpy(dtype=np.int32)
    ev_chron_global = np.flatnonzero(is_ev == 1)
    M = len(ev_chron_global)
    eval_chron_to_orig = comb.loc[ev_chron_global, "_ev_orig"].to_numpy(dtype=np.int64)

    global_to_ev_idx = np.full(len(comb), -1, dtype=np.int64)
    global_to_ev_idx[ev_chron_global] = np.arange(M, dtype=np.int64)

    t = comb["event_time"].to_numpy(dtype=np.float64)
    ent = comb["entity_id"].to_numpy(dtype=np.int64)
    grp = comb["group_id"].to_numpy(dtype=np.int64)
    f15 = comb["f_15"].to_numpy(dtype=np.float64)
    f13 = comb["f_13"].to_numpy(dtype=np.float64)
    y_tr = np.where(is_ev == 0, np.round(comb["target"].to_numpy(dtype=np.float64)).astype(np.int64), 0)

    eq_vars: list[np.ndarray] = []
    eq_rhs_list: list[int] = []
    consec_pairs: list[tuple[int, int]] = []

    def extract_for_stream(key_arr: np.ndarray, f_arr: np.ndarray, alpha_num: float, alpha_den: float):
        order = np.argsort(key_arr, kind="mergesort")
        splits = np.flatnonzero(np.diff(key_arr[order])) + 1
        groups = np.split(order, splits)

        for idxs in groups:
            L = len(idxs)
            ev_fl = is_ev[idxs]
            if not np.any(ev_fl == 1):
                continue
            tk_arr = t[idxs]
            yk_tr = y_tr[idxs]
            fk_arr = f_arr[idxs]
            ev_id_arr = global_to_ev_idx[idxs]

            p2d = 0
            p30 = 0
            known_tr_sum = 0
            prev_eq_id = -1
            prev_sig = None

            for k in range(L):
                tk = tk_arr[k]
                hi2 = tk - 172800.0
                lo30 = tk - 2592000.0
                while p2d < k and tk_arr[p2d] <= hi2:
                    if ev_fl[p2d] == 0:
                        known_tr_sum += int(yk_tr[p2d])
                    p2d += 1
                while p30 < p2d and tk_arr[p30] < lo30:
                    if ev_fl[p30] == 0:
                        known_tr_sum -= int(yk_tr[p30])
                    p30 += 1

                if ev_fl[k] == 1:
                    c_mat = p2d - p30
                    if c_mat == 0:
                        continue
                    unk_slice = ev_id_arr[p30:p2d]
                    unk = unk_slice[unk_slice >= 0]
                    if len(unk) == 0:
                        continue
                    s_tot = int(round(fk_arr[k] * (c_mat + alpha_den) - alpha_num))
                    rem = s_tot - known_tr_sum
                    rem = max(0, min(len(unk), rem))

                    sig = (int(unk[0]), int(unk[-1]), len(unk), rem)
                    if sig == prev_sig:
                        continue
                    cur_eq_id = len(eq_vars)
                    eq_vars.append(unk.copy())
                    eq_rhs_list.append(rem)
                    if prev_eq_id >= 0:
                        consec_pairs.append((prev_eq_id, cur_eq_id))
                    prev_eq_id = cur_eq_id
                    prev_sig = sig

    extract_for_stream(ent, f15, 1.0, 40.0)
    extract_for_stream(grp, f13, 2.0, 80.0)

    return eq_vars, np.array(eq_rhs_list, dtype=np.int64), consec_pairs, eval_chron_to_orig


def solve_hybrid_posterior(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    prior_probs: np.ndarray,
    n_milp_samples: int = 24,
    tau_milp: float = 0.70,
    alpha_kl: float = 0.55,
    seed: int = 42,
    verbose: bool = True,
) -> np.ndarray:
    """
    Computes unified-scale Bayesian posterior probabilities in (0, 1) aligned to `eval_df`.
    Structurally drops `eval_df['target']` on entry.
    """
    t0 = time.time()
    ev_clean = eval_df.drop(columns=["target"], errors="ignore")
    eq_vars, eq_rhs, consec_pairs, chron_to_orig = build_eval_window_equations(train_df, ev_clean)

    M = len(ev_clean)
    # Map prior_probs from input eval_df order -> chronological 0..M-1 order
    orig_to_chron = np.empty(M, dtype=np.int64)
    orig_to_chron[chron_to_orig] = np.arange(M, dtype=np.int64)
    p_chron = np.clip(np.asarray(prior_probs, dtype=np.float64)[chron_to_orig], 1e-6, 1.0 - 1e-6)
    w_chron = np.log(p_chron / (1.0 - p_chron))

    E = len(eq_vars)
    fixed = np.full(M, -1, dtype=np.int8)  # -1=free, 0=zero, 1=one
    eq_rem_cnt = np.array([len(v) for v in eq_vars], dtype=np.int32)
    eq_rem_rhs = eq_rhs.astype(np.int32).copy()

    var_to_eqs: list[list[int]] = [[] for _ in range(M)]
    for eid, vs in enumerate(eq_vars):
        for v in vs:
            var_to_eqs[int(v)].append(eid)

    # Precompute small consecutive-window symmetric differences:
    # sum_{v in A} y_v - sum_{v in B} y_v == rhs1 - rhs2
    diff_A: list[np.ndarray] = []
    diff_B: list[np.ndarray] = []
    diff_delta: list[int] = []
    var_to_diffs: list[list[int]] = [[] for _ in range(M)]

    for e1, e2 in consec_pairs:
        s1 = eq_vars[e1]
        s2 = eq_vars[e2]
        # Both s1 and s2 are sorted ascending!
        a_only = np.setdiff1d(s1, s2, assume_unique=True)
        b_only = np.setdiff1d(s2, s1, assume_unique=True)
        if len(a_only) == 0 and len(b_only) == 0:
            continue
        if len(a_only) + len(b_only) <= 16:
            did = len(diff_A)
            diff_A.append(a_only)
            diff_B.append(b_only)
            diff_delta.append(int(eq_rhs[e1] - eq_rhs[e2]))
            for v in a_only:
                var_to_diffs[int(v)].append(did)
            for v in b_only:
                var_to_diffs[int(v)].append(did)

    q_eq = deque(range(E))
    q_diff = deque(range(len(diff_A)))
    in_q_eq = np.ones(E, dtype=bool)
    in_q_diff = np.ones(len(diff_A), dtype=bool)

    def fix_variable(v: int, val: int):
        if fixed[v] != -1:
            return
        fixed[v] = val
        for eid in var_to_eqs[v]:
            eq_rem_cnt[eid] -= 1
            if val == 1:
                eq_rem_rhs[eid] -= 1
            if not in_q_eq[eid]:
                in_q_eq[eid] = True
                q_eq.append(eid)
        for did in var_to_diffs[v]:
            if not in_q_diff[did]:
                in_q_diff[did] = True
                q_diff.append(did)

    # Run Iterative Bound + Difference Propagation to fixpoint
    while q_eq or q_diff:
        while q_eq:
            eid = q_eq.popleft()
            in_q_eq[eid] = False
            rc = eq_rem_cnt[eid]
            if rc <= 0:
                continue
            rr = eq_rem_rhs[eid]
            if rr <= 0:
                for v in eq_vars[eid]:
                    if fixed[v] == -1:
                        fix_variable(int(v), 0)
            elif rr >= rc:
                for v in eq_vars[eid]:
                    if fixed[v] == -1:
                        fix_variable(int(v), 1)

        if q_diff:
            did = q_diff.popleft()
            in_q_diff[did] = False
            a_arr = diff_A[did]
            b_arr = diff_B[did]
            rem_d = diff_delta[did]
            free_a = []
            free_b = []
            for v in a_arr:
                fv = fixed[v]
                if fv == -1:
                    free_a.append(int(v))
                elif fv == 1:
                    rem_d -= 1
            for v in b_arr:
                fv = fixed[v]
                if fv == -1:
                    free_b.append(int(v))
                elif fv == 1:
                    rem_d += 1
            if not free_a and not free_b:
                continue
            if rem_d == len(free_a):
                for v in free_a:
                    fix_variable(v, 1)
                for v in free_b:
                    fix_variable(v, 0)
            elif rem_d == -len(free_b):
                for v in free_a:
                    fix_variable(v, 0)
                for v in free_b:
                    fix_variable(v, 1)

    # Identify active equations and ambiguous constrained variables C
    active_eq_rows = []
    active_eq_cols = []
    active_rhs = []
    free_in_eq = np.zeros(M, dtype=bool)
    act_eid = 0

    for eid in range(E):
        if eq_rem_cnt[eid] <= 0:
            continue
        fvars = [int(v) for v in eq_vars[eid] if fixed[v] == -1]
        if not fvars:
            continue
        rr = int(eq_rem_rhs[eid])
        rr = max(0, min(len(fvars), rr))
        for v in fvars:
            free_in_eq[v] = True
            active_eq_rows.append(act_eid)
            active_eq_cols.append(v)
        active_rhs.append(float(rr))
        act_eid += 1

    ambig_vars = np.flatnonzero((fixed == -1) & free_in_eq)
    unconstrained_vars = np.flatnonzero((fixed == -1) & (~free_in_eq))
    K = len(ambig_vars)

    if verbose:
        print(
            f"[HybridSolver] M={M}: fixed_0={(fixed==0).sum()} ({(fixed==0).mean():.3f}), "
            f"fixed_1={(fixed==1).sum()}, ambig_constrained={K}, unconstrained_tail={len(unconstrained_vars)} "
            f"| reduced eqs={act_eid} ({time.time()-t0:.2f}s)",
            flush=True,
        )

    post_chron = p_chron.copy()
    # Forced 0 and forced 1 keep tiny tie-breaking offset strictly inside (0, 1)
    z_mask = fixed == 0
    o_mask = fixed == 1
    post_chron[z_mask] = 1e-7 * p_chron[z_mask]
    post_chron[o_mask] = 1.0 - 1e-7 * (1.0 - p_chron[o_mask])
    # Unconstrained tail keeps exact calibrated prior p_chron!

    if K > 0 and act_eid > 0:
        var_remap = np.full(M, -1, dtype=np.int64)
        var_remap[ambig_vars] = np.arange(K, dtype=np.int64)
        remapped_cols = var_remap[np.array(active_eq_cols, dtype=np.int64)]
        A_sp = sparse.csr_matrix(
            (np.ones(len(remapped_cols), dtype=np.float64), (active_eq_rows, remapped_cols)),
            shape=(act_eid, K),
        )
        A_sp_T = A_sp.T.tocsr()
        b_vec = np.array(active_rhs, dtype=np.float64)
        w_sub = w_chron[ambig_vars]

        # (A) Exponential-Family Saddle-Point KL-Projection:
        #     min_lam sum_k log(1 + exp(w_k + (A^T lam)_k)) - b^T lam + 0.5 * reg * ||lam||^2
        reg_lam = 1e-4

        def dual_obj_grad(lam: np.ndarray):
            eta = w_sub + A_sp_T.dot(lam)
            mu = expit(eta)
            val = float(np.sum(_log1pexp(eta)) - np.dot(b_vec, lam) + 0.5 * reg_lam * np.dot(lam, lam))
            grad = A_sp.dot(mu) - b_vec + reg_lam * lam
            return val, grad

        res_kl = minimize(
            dual_obj_grad,
            x0=np.zeros(act_eid, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 350, "ftol": 1e-10, "gtol": 1e-6},
        )
        mu_kl = expit(w_sub + A_sp_T.dot(res_kl.x))
        max_eq_viol = float(np.max(np.abs(A_sp.dot(mu_kl) - b_vec)))

        # (B) Perturb-and-MAP Exact 0-1 MILP Ensemble (HiGHS)
        rng = np.random.default_rng(seed)
        lin_con = LinearConstraint(A_sp, b_vec, b_vec)
        bnds = Bounds(0.0, 1.0)
        integ = np.ones(K, dtype=int)

        milp_sum = np.zeros(K, dtype=np.float64)
        milp_valid = 0

        for s in range(n_milp_samples):
            if s == 0:
                obj_w = w_sub
            else:
                u = rng.uniform(1e-6, 1.0 - 1e-6, size=K)
                logistic_noise = np.log(u / (1.0 - u))
                obj_w = w_sub + tau_milp * logistic_noise

            # milp minimizes c^T y => pass -obj_w
            res_m = milp(
                c=-obj_w,
                integrality=integ,
                bounds=bnds,
                constraints=lin_con,
                options={"time_limit": 5.0},
            )
            if res_m.x is not None and res_m.status in (0, 1):
                milp_sum += np.clip(res_m.x, 0.0, 1.0)
                milp_valid += 1

        if milp_valid > 0:
            mu_milp = milp_sum / float(milp_valid)
            # Notice: if mu_kl is very close to 0 or 1 (<1e-4 or >1-1e-4), or mu_milp is 0/1 across all samples,
            # blending smooth mu_kl with integer mu_milp preserves smooth ranking AND integer combinatorics!
            mu_blend = alpha_kl * mu_kl + (1.0 - alpha_kl) * mu_milp
        else:
            mu_blend = mu_kl

        if verbose:
            print(
                f"[HybridSolver] KL converged={res_kl.success} (nit={res_kl.nit}, max_viol={max_eq_viol:.4f}), "
                f"MILP samples={milp_valid}/{n_milp_samples}, sum(mu_blend)={mu_blend.sum():.1f}",
                flush=True,
            )

        post_chron[ambig_vars] = np.clip(mu_blend, 1e-6, 1.0 - 1e-6)

    # Return aligned to exact input order of `eval_df`
    return post_chron[orig_to_chron]
