import sys
import os
from collections import Counter
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
train = pd.read_csv(os.path.join(DATA_DIR, "train_signals.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test_signals.csv"))

def get_run_lens(s: str):
    lens = []
    cur = s[0]
    cnt = 1
    for ch in s[1:]:
        if ch == cur:
            cnt += 1
        else:
            lens.append(cnt)
            cur = ch
            cnt = 1
    lens.append(cnt)
    return lens

def exact_renewal_loglik(lens_list, q):
    """
    q: array of length MAX_L+1 where q[l] = P(L = l) for l >= 1, q[0] = 0, sum(q) = 1.
    tail[l] = P(L >= l) = sum_{k >= l} q[k].
    """
    tail = np.zeros_like(q)
    tail[1:] = np.cumsum(q[1:][::-1])[::-1]
    out = np.empty(len(lens_list), dtype=np.float64)
    log_q = np.where(q > 0, np.log(np.maximum(q, 1e-300)), -1e100)
    log_tail = np.where(tail > 0, np.log(np.maximum(tail, 1e-300)), -1e100)

    for i, lens in enumerate(lens_list):
        m = len(lens)
        base = -np.log(6.0) - (m - 1) * np.log(5.0)
        if m == 1:
            out[i] = base + log_tail[lens[0]]
        else:
            # forward: prod_{0..m-2} q[l] * tail[lens[-1]]
            ll_f = sum(log_q[x] for x in lens[:-1]) + log_tail[lens[-1]]
            ll_r = sum(log_q[x] for x in lens[1:]) + log_tail[lens[0]]
            mx = max(ll_f, ll_r)
            if mx <= -1e90:
                out[i] = -1e100
            else:
                out[i] = base + mx + np.log(0.5 * (np.exp(ll_f - mx) + np.exp(ll_r - mx)))
    return out

# Fit exact MLE of q for Source 0, Source 1, Source 2!
train_lens = [get_run_lens(s) for s in train["string"]]
test_lens = [get_run_lens(s) for s in test["string"]]

# 1. Source 0: compare Geometric(p) MLE vs unconstrained nonparametric q[1..28]!
s0_lens = [train_lens[i] for i in range(len(train)) if train["source"].iloc[i] == 0]
s1_lens = [train_lens[i] for i in range(len(train)) if train["source"].iloc[i] == 1]
s2_lens = [train_lens[i] for i in range(len(train)) if train["source"].iloc[i] == 2]

def make_q_geom(p_switch):
    # q[l] = (1 - p_switch)^(l-1) * p_switch for l=1..60
    q = np.zeros(61)
    for l in range(1, 60):
        q[l] = ((1.0 - p_switch) ** (l - 1)) * p_switch
    q[60] = (1.0 - p_switch) ** 59
    return q

res0 = minimize(lambda x: -exact_renewal_loglik(s0_lens, make_q_geom(x[0])).sum(), [0.5], bounds=[(0.01, 0.99)])
print(f"Source 0 Geometric MLE: p_switch = {res0.x[0]:.6f}, total LL = {-res0.fun:.4f}, LL(0.5) = {exact_renewal_loglik(s0_lens, make_q_geom(0.5)).sum():.4f}")

# Fit unconstrained q[1..20] on Source 0 via EM / L-BFGS to check if q deviates from Geometric(0.5)!
def softmax_q(logits, support):
    q = np.zeros(61)
    ex = np.exp(logits - np.max(logits))
    probs = ex / ex.sum()
    for idx, l in enumerate(support):
        q[l] = probs[idx]
    return q

sup0 = list(range(1, 29))
init0 = np.array([-l * np.log(2.0) for l in sup0])
res0_free = minimize(lambda z: -exact_renewal_loglik(s0_lens, softmax_q(z, sup0)).sum(), init0, method="BFGS")
q0_free = softmax_q(res0_free.x, sup0)
print(f"Source 0 Free 28-param LL = {-res0_free.fun:.4f} (diff vs Geom(0.5) = {-res0_free.fun - exact_renewal_loglik(s0_lens, make_q_geom(0.5)).sum():+.4f} for +27 params!)")
print("  q0_free[1..10]:", np.round(q0_free[1:11], 4))
print("  Geom(0.5)[1..10]:", np.round(make_q_geom(0.5)[1:11], 4))

# 2. Source 1: fit q on {2, 3}
sup1 = [2, 3]
res1 = minimize(lambda z: -exact_renewal_loglik(s1_lens, softmax_q(z, sup1)).sum(), np.zeros(2), method="BFGS")
q1_free = softmax_q(res1.x, sup1)
q1_exact = np.zeros(61); q1_exact[2] = 0.5; q1_exact[3] = 0.5
print(f"\nSource 1 MLE on {{2, 3}}: q[2]={q1_free[2]:.6f}, q[3]={q1_free[3]:.6f}")
print(f"  LL(MLE) = {-res1.fun:.4f} vs LL(0.5, 0.5) = {exact_renewal_loglik(s1_lens, q1_exact).sum():.4f}")

# 3. Source 2: fit q on {1, 6, 7, 8, 9, 10}
sup2 = [1, 6, 7, 8, 9, 10]
res2 = minimize(lambda z: -exact_renewal_loglik(s2_lens, softmax_q(z, sup2)).sum(), np.zeros(6), method="BFGS")
q2_free = softmax_q(res2.x, sup2)
print(f"\nSource 2 Free MLE on {{1, 6..10}}: q[1]={q2_free[1]:.6f}, q[6..10]={np.round(q2_free[6:11], 5)} (sum_long={q2_free[6:11].sum():.6f})")

# Check nice round candidates for Source 2: p_1 = 0.75 vs 0.80 vs MLE!
for p1_cand in [0.70, 0.75, 0.78, 0.80, q2_free[1]]:
    q_c = np.zeros(61)
    q_c[1] = p1_cand
    for l in [6, 7, 8, 9, 10]:
        q_c[l] = (1.0 - p1_cand) / 5.0
    print(f"  Candidate p1={p1_cand:.5f} (long={(1-p1_cand)/5:.5f} each): LL = {exact_renewal_loglik(s2_lens, q_c).sum():.4f}")
print(f"  Unconstrained 6-param {sup2}: LL = {-res2.fun:.4f}")

# 4. Evaluate Exact Bayes Classifier on ALL 4500 Train rows and inspect EVERY error / uncertain point!
q0 = make_q_geom(0.5)
q1 = q1_exact
q2 = np.zeros(61); q2[1] = q2_free[1]; q2[6:11] = (1.0 - q2_free[1]) / 5.0

ll0_tr = exact_renewal_loglik(train_lens, q0)
ll1_tr = exact_renewal_loglik(train_lens, q1)
ll2_tr = exact_renewal_loglik(train_lens, q2)
lls_tr = np.vstack([ll0_tr, ll1_tr, ll2_tr]).T  # (4500, 3)
# Equal class priors (1/3, 1/3, 1/3)
lls_shift = lls_tr - lls_tr.max(axis=1, keepdims=True)
probs_tr = np.exp(lls_shift) / np.exp(lls_shift).sum(axis=1, keepdims=True)
preds_tr = probs_tr.argmax(axis=1)
acc_tr = (preds_tr == train["source"].values).mean()
n_err = (preds_tr != train["source"].values).sum()
print(f"\n=== TRAIN EXACT BAYES ACCURACY: {acc_tr:.6f} ({len(train) - n_err}/{len(train)}, errors={n_err}) ===")

print("\nAll train rows where max_prob < 0.999 or misclassified:")
for i in range(len(train)):
    if probs_tr[i].max() < 0.999 or preds_tr[i] != train["source"].iloc[i]:
        print(f"  Train idx={i:4d}: true={train['source'].iloc[i]} pred={preds_tr[i]} probs={np.round(probs_tr[i], 6)} | {train['string'].iloc[i]} | lens={train_lens[i]}")

# 5. Evaluate on ALL 3500 Test rows and inspect EVERY row where max_prob < 0.999!
ll0_te = exact_renewal_loglik(test_lens, q0)
ll1_te = exact_renewal_loglik(test_lens, q1)
ll2_te = exact_renewal_loglik(test_lens, q2)
lls_te = np.vstack([ll0_te, ll1_te, ll2_te]).T
lls_te_shift = lls_te - lls_te.max(axis=1, keepdims=True)
probs_te = np.exp(lls_te_shift) / np.exp(lls_te_shift).sum(axis=1, keepdims=True)
preds_te = probs_te.argmax(axis=1)

print(f"\n=== TEST PREDICTION COUNTS (n={len(test)}) ===")
print(pd.Series(preds_te).value_counts().sort_index())
print(f"Expected Bayes accuracy on Test (mean max posterior prob): {probs_te.max(axis=1).mean():.7f} (expected errors out of 3500: {(1.0 - probs_te.max(axis=1)).sum():.4f})")

print("\nAll test rows where max_prob < 0.999:")
for i in range(len(test)):
    if probs_te[i].max() < 0.999:
        print(f"  Test idx={i:4d}: pred={preds_te[i]} probs={np.round(probs_te[i], 6)} | {test['string'].iloc[i]} | lens={test_lens[i]}")
