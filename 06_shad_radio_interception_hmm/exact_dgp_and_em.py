import sys
import os
import itertools
from collections import Counter
import numpy as np
import pandas as pd
from scipy.special import logsumexp

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
train = pd.read_csv(os.path.join(DATA_DIR, "train_signals.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test_signals.csv"))

def get_runs(s: str):
    runs = []
    cur = s[0]
    cnt = 1
    for ch in s[1:]:
        if ch == cur:
            cnt += 1
        else:
            runs.append((cur, cnt))
            cur = ch
            cnt = 1
    runs.append((cur, cnt))
    return runs

# 1. Check skeleton unique symbol count GIVEN n_runs across sources 0, 1, 2!
print("=== 1. UNIQUE SYMBOLS CONDITIONAL ON N_RUNS ===")
for k_runs in [10, 11, 12, 13, 14]:
    line = f"n_runs={k_runs:2d}:"
    for src in [0, 1, 2]:
        sub = [s for s in train[train["source"] == src]["string"] if len(get_runs(s)) == k_runs]
        if len(sub) >= 15:
            mean_u = np.mean([len(set(s)) for s in sub])
            line += f" | S{src}(n={len(sub):3d}): mean_uniq={mean_u:.3f}"
    # Monte Carlo exact uniform 1/5 skeleton of length k_runs
    rng = np.random.default_rng(42)
    mc_u = []
    for _ in range(10000):
        cur = 0
        seen = {0}
        for _ in range(k_runs - 1):
            cur = (cur + rng.integers(1, 6)) % 6
            seen.add(cur)
        mc_u.append(len(seen))
    line += f" | Uniform_MC: {np.mean(mc_u):.3f}"
    print(line)

# 2. In Source 2: when there are 2 or 3 runs >= 6, how often do they use the SAME symbol?
print("\n=== 2. SOURCE 2 LONG-RUN SYMBOL REUSE ===")
sub2 = train[train["source"] == 2]["string"].tolist()
for n_long in [2, 3]:
    cases = []
    mc_cases = []
    rng = np.random.default_rng(42)
    for s in sub2:
        runs = get_runs(s)
        long_idx = [i for i, r in enumerate(runs) if r[1] >= 6]
        if len(long_idx) == n_long:
            long_syms = [runs[i][0] for i in long_idx]
            cases.append(len(set(long_syms)))
            # Simulate uniform 1/5 skeleton of same length and check long_idx unique syms
            for _ in range(20):
                skel = [0]
                for _ in range(len(runs) - 1):
                    skel.append((skel[-1] + rng.integers(1, 6)) % 6)
                mc_cases.append(len(set(skel[i] for i in long_idx)))
    print(f"  n_long={n_long} (n={len(cases)}): observed mean distinct long syms = {np.mean(cases):.4f}, uniform_skeleton_MC = {np.mean(mc_cases):.4f}")

# 3. Exact S6 x Z2 EM test for 6x6 character transition matrix & 6x6 skeleton transition matrix!
print("\n=== 3. EXACT S6 x Z2 EM TEST FOR HIDDEN ASYMMETRIC/NON-UNIFORM SYMBOL GRAPH ===")
ALL_PERMS = np.array(list(itertools.permutations(range(6))), dtype=np.int64)  # (720, 6)

def str_to_ints(s: str) -> np.ndarray:
    return np.array([ord(c) - ord('A') for c in s], dtype=np.int64)

def compute_trans_counts_1440(strings):
    # Returns array of shape (N, 1440, 6, 6) or flattened (N, 1440, 36) of transition counts!
    N = len(strings)
    counts = np.zeros((N, 1440, 36), dtype=np.float32)
    for idx, s in enumerate(strings):
        arr_f = str_to_ints(s)
        arr_r = arr_f[::-1]
        # Base 6x6 count matrix for forward and reverse
        C_f = np.zeros((6, 6), dtype=np.float32)
        np.add.at(C_f, (arr_f[:-1], arr_f[1:]), 1.0)
        C_r = C_f.T  # exact property of reversal!
        # Apply all 720 permutations: C_perm[p, u, v] = C[perm[u], perm[v]] -> wait:
        # if latent x is mapped by perm to observed y = perm[x], or x = perm[y]:
        # sum over all perms is a group, so C[perm[:, None], perm[None, :]] covers all 720!
        Cf_720 = C_f[ALL_PERMS[:, :, None], ALL_PERMS[:, None, :]].reshape(720, 36)
        Cr_720 = C_r[ALL_PERMS[:, :, None], ALL_PERMS[:, None, :]].reshape(720, 36)
        counts[idx, :720] = Cf_720
        counts[idx, 720:] = Cr_720
    return counts

for src in [0, 1, 2]:
    sub = train[train["source"] == src]["string"].tolist()
    tr_sub, va_sub = sub[:1000], sub[1000:]
    C_tr = compute_trans_counts_1440(tr_sub)
    C_va = compute_trans_counts_1440(va_sub)

    # Baseline symmetric homogeneous Markov matrix: self-loop p_stay, off-diag (1-p_stay)/5
    tot_tr = C_tr[:, 0, :].sum(axis=0).reshape(6, 6)
    p_stay = np.trace(tot_tr) / tot_tr.sum()
    T_sym = np.full((6, 6), (1.0 - p_stay) / 5.0)
    np.fill_diagonal(T_sym, p_stay)
    log_T_sym = np.log(np.clip(T_sym, 1e-12, 1.0)).reshape(36)
    ll_sym_va = (C_va[:, 0, :] @ log_T_sym).mean()  # symmetric so all 1440 are identical!

    # Initialize asymmetric T slightly perturbed from T_sym and run 25 steps of exact S6 x Z2 EM!
    rng = np.random.default_rng(123 + src)
    T = T_sym + rng.uniform(-0.03, 0.03, size=(6, 6))
    T = np.clip(T, 1e-4, None)
    T /= T.sum(axis=1, keepdims=True)

    for it in range(25):
        log_T = np.log(np.clip(T, 1e-12, 1.0)).reshape(36)
        # (N, 1440) log-likelihoods
        ll_1440 = C_tr @ log_T  # (N, 1440)
        log_norm = logsumexp(ll_1440, axis=1, keepdims=True)
        weights = np.exp(ll_1440 - log_norm)  # (N, 1440), sums to 1
        # Expected sufficient statistics: sum_{i, g} weights[i, g] * C_tr[i, g]
        expected_C = np.einsum("ng,ngk->k", weights, C_tr).reshape(6, 6)
        T = np.clip(expected_C, 1e-6, None)
        T /= T.sum(axis=1, keepdims=True)

    log_T = np.log(np.clip(T, 1e-12, 1.0)).reshape(36)
    ll_em_tr = (logsumexp(C_tr @ log_T, axis=1) - np.log(1440.0)).mean()
    ll_em_va = (logsumexp(C_va @ log_T, axis=1) - np.log(1440.0)).mean()
    ll_sym_tr = (C_tr[:, 0, :] @ log_T_sym).mean()
    print(f"\nSource {src}: p_stay={p_stay:.4f}")
    print(f"  Train LL: sym={ll_sym_tr:.4f} -> EM={ll_em_tr:.4f} (diff={ll_em_tr - ll_sym_tr:+.4f})")
    print(f"  Valid LL: sym={ll_sym_va:.4f} -> EM={ll_em_va:.4f} (diff={ll_em_va - ll_sym_va:+.4f})")
    print("  EM learned T rounded:")
    print(np.round(T, 3))
