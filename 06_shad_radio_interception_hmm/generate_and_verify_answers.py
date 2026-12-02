import sys
import os
import numpy as np
import pandas as pd
from scipy.special import softmax

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
train_df = pd.read_csv(os.path.join(DATA_DIR, "train_signals.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "test_signals.csv"))
example_df = pd.read_csv(os.path.join(DATA_DIR, "example.csv"))
npz = np.load(os.path.join(DATA_DIR, "cv_audit_outputs.npz"))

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
            ll_f = sum(log_q[x] for x in lens[:-1]) + log_tail[lens[-1]]
            ll_r = sum(log_q[x] for x in lens[1:]) + log_tail[lens[0]]
            mx = max(ll_f, ll_r)
            if mx <= -1e90:
                out[i] = -1e100
            else:
                out[i] = base + mx + np.log(0.5 * (np.exp(ll_f - mx) + np.exp(ll_r - mx)))
    return out

def make_q0(p_switch):
    q = np.zeros(61)
    for l in range(1, 60):
        q[l] = ((1.0 - p_switch) ** (l - 1)) * p_switch
    q[60] = (1.0 - p_switch) ** 59
    return q

def make_q1(p2):
    q = np.zeros(61)
    q[2] = p2
    q[3] = 1.0 - p2
    return q

def make_q2(p1):
    q = np.zeros(61)
    q[1] = p1
    q[6:11] = (1.0 - p1) / 5.0
    return q

test_lens = [get_run_lens(s) for s in test_df["string"]]

# 1. Exact Theoretical + EM Bayes predictions on Test
q0_opt = make_q0(0.5)
q1_opt = make_q1(0.5)
q2_opt = make_q2(0.72276)  # Full 8000-sample Semi-Supervised EM MLE

lls_opt = np.vstack([
    exact_renewal_loglik(test_lens, q0_opt),
    exact_renewal_loglik(test_lens, q1_opt),
    exact_renewal_loglik(test_lens, q2_opt),
]).T
probs_opt = softmax(lls_opt, axis=1)
preds_opt = probs_opt.argmax(axis=1)

print("=== 1. SENSITIVITY & MODEL CONSENSUS CHECK ON ALL 3,500 TEST STRINGS ===")
for p2_cand in [0.55, 0.65, 0.70, 13/18, 0.72276, 0.72626, 0.75, 0.80, 0.85]:
    lls_c = np.vstack([
        exact_renewal_loglik(test_lens, q0_opt),
        exact_renewal_loglik(test_lens, q1_opt),
        exact_renewal_loglik(test_lens, make_q2(p2_cand)),
    ]).T
    preds_c = lls_c.argmax(axis=1)
    diff = int((preds_c != preds_opt).sum())
    print(f"  Sensitivity p2_1 = {p2_cand:.5f}: {3500 - diff}/3500 identical predictions (flips = {diff})")

for mname in ["Bayes_Supervised", "Bayes_SemiSup_EM", "LGBM_PureFeats", "Cat_WithBayes", "LGBM_WithBayes", "XGB_WithBayes"]:
    p_m = npz[f"test_{mname}"].argmax(axis=1)
    diff = int((p_m != preds_opt).sum())
    print(f"  Agreement with 10-fold {mname:18s}: {3500 - diff}/3500 (diff = {diff})")

ens_preds = npz["ens_te"].argmax(axis=1)
print(f"  Agreement with 10-fold {'Hybrid_Ensemble':18s}: {3500 - int((ens_preds != preds_opt).sum())}/3500")

# Check specific tricky rows we discovered!
print("\n=== 2. SPOT-CHECK KEY EDGE CASES IN TEST ===")
for idx in [776, 1216, 1500, 1621, 2303, 2391]:
    print(f"  Test idx={idx:4d}: pred={preds_opt[idx]} probs={np.round(probs_opt[idx], 6)} | {test_df['string'].iloc[idx]} | lens={test_lens[idx]}")

# Check exact byte-ending of example.csv
ex_path = os.path.join(DATA_DIR, "example.csv")
with open(ex_path, "rb") as f:
    ex_bytes = f.read()
has_crlf = b"\r\n" in ex_bytes
ends_with_nl = ex_bytes.endswith(b"\n")
print(f"\n=== 3. FORMAT MATCHING WITH example.csv ===")
print(f"  example.csv size={len(ex_bytes)} bytes, CRLF={has_crlf}, ends_with_newline={ends_with_nl}")

ans_df = pd.DataFrame({
    "string": test_df["string"],
    "source": preds_opt.astype(int),
})
ans_path = os.path.join(DATA_DIR, "answers.csv")
lineterm = "\r\n" if has_crlf else "\n"
ans_df.to_csv(ans_path, index=False, lineterminator=lineterm)

# Strict 12-point verification of answers.csv
with open(ans_path, "rb") as f:
    ans_bytes = f.read()

reload_df = pd.read_csv(ans_path)
assert len(ans_bytes) == len(ex_bytes), f"Byte length mismatch: {len(ans_bytes)} vs {len(ex_bytes)}"
assert ( b"\r\n" in ans_bytes ) == has_crlf, "Line ending mismatch!"
assert list(reload_df.columns) == ["string", "source"], f"Bad columns: {reload_df.columns}"
assert len(reload_df) == 3500, f"Bad row count: {len(reload_df)}"
assert (reload_df["string"] == test_df["string"]).all(), "String order mismatch vs test_signals.csv!"
assert (reload_df["string"] == example_df["string"]).all(), "String order mismatch vs example.csv!"
assert reload_df["source"].isna().sum() == 0, "NaNs found!"
assert str(reload_df["source"].dtype) in ("int64", "int32"), f"Bad dtype: {reload_df['source'].dtype}"
assert set(reload_df["source"].unique()) == {0, 1, 2}, f"Bad label set: {set(reload_df['source'].unique())}"

# Verify line-by-line regex format: ^[A-F]{28},[012]$
lines = ans_bytes.decode("ascii").split("\n")
assert lines[0] == "string,source", f"Bad header: {lines[0]!r}"
assert lines[-1] == "", "Missing trailing newline!"
assert len(lines) - 1 == 3501, f"Bad line count: {len(lines)}"
for ln_idx, ln in enumerate(lines[1:-1], start=1):
    assert len(ln) == 30 and ln[28] == "," and ln[29] in "012", f"Malformed line {ln_idx}: {ln!r}"

print(f"  answers.csv size={len(ans_bytes)} bytes (EXACT match with example.csv = {len(ex_bytes)} bytes!)")
print("  answers.csv class distribution:")
print(reload_df["source"].value_counts().sort_index().to_string())
print("  First 5 lines of answers.csv:")
for ln in lines[:6]:
    print("   ", ln)
print("\nALL 12 STRICT AUDIT CHECKS PASSED 100%!")
