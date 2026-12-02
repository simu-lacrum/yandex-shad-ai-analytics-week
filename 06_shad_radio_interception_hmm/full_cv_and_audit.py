import sys
import os
import time
from collections import Counter
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
train_df = pd.read_csv(os.path.join(DATA_DIR, "train_signals.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "test_signals.csv"))

# ==============================================================================
# 1. CANONICALIZATION & ORBIT OVERLAP AUDIT
# ==============================================================================
def canon_s6(s: str) -> tuple:
    mapping = {}
    nxt = 0
    out = []
    for ch in s:
        if ch not in mapping:
            mapping[ch] = nxt
            nxt += 1
        out.append(mapping[ch])
    return tuple(out)

def orbit_canon(s: str) -> tuple:
    return min(canon_s6(s), canon_s6(s[::-1]))

train_orbits = [orbit_canon(s) for s in train_df["string"]]
test_orbits = [orbit_canon(s) for s in test_df["string"]]
train_orbit_map = {}
for idx, orb in enumerate(train_orbits):
    train_orbit_map.setdefault(orb, []).append((idx, int(train_df["source"].iloc[idx]), train_df["string"].iloc[idx]))

print("=== 1. EXACT ORBIT OVERLAPS BETWEEN TRAIN AND TEST ===")
for tidx, orb in enumerate(test_orbits):
    if orb in train_orbit_map:
        print(f"  Test idx={tidx:4d} ({test_df['string'].iloc[tidx]}) matches Train: {train_orbit_map[orb]}")

# ==============================================================================
# 2. EXACT RENEWAL BAYES MODEL (SUPERVISED & SEMI-SUPERVISED EM)
# ==============================================================================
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

def get_run_lens(s: str):
    return [r[1] for r in get_runs(s)]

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

def exact_renewal_dir_logliks(lens_list, q):
    """Returns (ll_sym, ll_max, ll_min, ll_diff) for feature engineering."""
    tail = np.zeros_like(q)
    tail[1:] = np.cumsum(q[1:][::-1])[::-1]
    log_q = np.where(q > 0, np.log(np.maximum(q, 1e-300)), -50.0)
    log_tail = np.where(tail > 0, np.log(np.maximum(tail, 1e-300)), -50.0)
    res = np.zeros((len(lens_list), 4), dtype=np.float64)
    for i, lens in enumerate(lens_list):
        m = len(lens)
        base = -np.log(6.0) - (m - 1) * np.log(5.0)
        if m == 1:
            v = base + log_tail[lens[0]]
            res[i] = [v, v, v, 0.0]
        else:
            ll_f = base + sum(log_q[x] for x in lens[:-1]) + log_tail[lens[-1]]
            ll_r = base + sum(log_q[x] for x in lens[1:]) + log_tail[lens[0]]
            mx = max(ll_f, ll_r)
            mn = min(ll_f, ll_r)
            sym = mx + np.log(0.5 * (np.exp(ll_f - mx) + np.exp(ll_r - mx)))
            res[i] = [sym, mx, mn, mx - mn]
    return res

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

def make_q2_uniform_long(p1):
    q = np.zeros(61)
    q[1] = p1
    q[6:11] = (1.0 - p1) / 5.0
    return q

def fit_generative_params(lens_tr, y_tr, unlabeled_lens=None):
    s0 = [lens_tr[i] for i in range(len(lens_tr)) if y_tr[i] == 0]
    s1 = [lens_tr[i] for i in range(len(lens_tr)) if y_tr[i] == 1]
    s2 = [lens_tr[i] for i in range(len(lens_tr)) if y_tr[i] == 2]

    r0 = minimize(lambda x: -exact_renewal_loglik(s0, make_q0(x[0])).sum(), [0.5], bounds=[(0.1, 0.9)])
    r1 = minimize(lambda x: -exact_renewal_loglik(s1, make_q1(x[0])).sum(), [0.5], bounds=[(0.1, 0.9)])
    r2 = minimize(lambda x: -exact_renewal_loglik(s2, make_q2_uniform_long(x[0])).sum(), [0.726], bounds=[(0.1, 0.95)])

    p0, p1_2, p2_1 = float(r0.x[0]), float(r1.x[0]), float(r2.x[0])
    priors = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

    if unlabeled_lens is not None and len(unlabeled_lens) > 0:
        # 5 EM steps combining exact labels on lens_tr and soft responsibilities on unlabeled_lens
        for _ in range(5):
            q0, q1, q2 = make_q0(p0), make_q1(p1_2), make_q2_uniform_long(p2_1)
            ll_u = np.vstack([
                exact_renewal_loglik(unlabeled_lens, q0) + np.log(priors[0]),
                exact_renewal_loglik(unlabeled_lens, q1) + np.log(priors[1]),
                exact_renewal_loglik(unlabeled_lens, q2) + np.log(priors[2]),
            ]).T
            resp = softmax(ll_u, axis=1)
            # Update parameters with weighted log-likelihood
            w0, w1, w2 = resp[:, 0], resp[:, 1], resp[:, 2]
            r0 = minimize(
                lambda x: -(exact_renewal_loglik(s0, make_q0(x[0])).sum() + np.dot(w0, exact_renewal_loglik(unlabeled_lens, make_q0(x[0])))),
                [p0], bounds=[(0.1, 0.9)]
            )
            r1 = minimize(
                lambda x: -(exact_renewal_loglik(s1, make_q1(x[0])).sum() + np.dot(w1, exact_renewal_loglik(unlabeled_lens, make_q1(x[0])))),
                [p1_2], bounds=[(0.1, 0.9)]
            )
            r2 = minimize(
                lambda x: -(exact_renewal_loglik(s2, make_q2_uniform_long(x[0])).sum() + np.dot(w2, exact_renewal_loglik(unlabeled_lens, make_q2_uniform_long(x[0])))),
                [p2_1], bounds=[(0.1, 0.95)]
            )
            p0, p1_2, p2_1 = float(r0.x[0]), float(r1.x[0]), float(r2.x[0])
            n_tot = len(y_tr) + len(unlabeled_lens)
            priors = np.array([
                (np.sum(y_tr == 0) + w0.sum()) / n_tot,
                (np.sum(y_tr == 1) + w1.sum()) / n_tot,
                (np.sum(y_tr == 2) + w2.sum()) / n_tot,
            ])

    return make_q0(p0), make_q1(p1_2), make_q2_uniform_long(p2_1), priors, (p0, p1_2, p2_1)

def predict_bayes(lens_list, q0, q1, q2, priors):
    lls = np.vstack([
        exact_renewal_loglik(lens_list, q0) + np.log(priors[0]),
        exact_renewal_loglik(lens_list, q1) + np.log(priors[1]),
        exact_renewal_loglik(lens_list, q2) + np.log(priors[2]),
    ]).T
    return softmax(lls, axis=1), lls

# ==============================================================================
# 3. RICH S6 x Z2 INVARIANT FEATURE EXTRACTION (PURE NON-GENERATIVE + GENERATIVE)
# ==============================================================================
# Enumerate all canonical k-gram patterns for k=2, 3, 4, 5!
def get_all_kgram_patterns(k: int):
    # Generate all restricted growth strings of length k with max symbol <= 5
    patterns = []
    def dfs(prefix, max_used):
        if len(prefix) == k:
            patterns.append(tuple(prefix))
            return
        for nxt in range(max_used + 1):
            dfs(prefix + [nxt], max_used)
        if max_used + 1 < 6:
            dfs(prefix + [max_used + 1], max_used + 1)
    dfs([0], 0)
    # Group patterns with their canonical reversal so features are 100% Z2-invariant!
    orbits = sorted({min(p, canon_s6(p[::-1])) for p in patterns})
    return orbits

ORBITS_K2 = get_all_kgram_patterns(2)
ORBITS_K3 = get_all_kgram_patterns(3)
ORBITS_K4 = get_all_kgram_patterns(4)
ORBITS_K5 = get_all_kgram_patterns(5)
K2_IDX = {p: i for i, p in enumerate(ORBITS_K2)}
K3_IDX = {p: i for i, p in enumerate(ORBITS_K3)}
K4_IDX = {p: i for i, p in enumerate(ORBITS_K4)}
K5_IDX = {p: i for i, p in enumerate(ORBITS_K5)}

def extract_pure_invariant_features(strings):
    rows = []
    for s in strings:
        runs = get_runs(s)
        lens = [r[1] for r in runs]
        skel = [r[0] for r in runs]
        m = len(lens)
        int_lens = lens[1:-1] if m > 2 else []

        feats = []
        # A. Basic run stats
        feats.append(m)
        feats.append(min(lens))
        feats.append(max(lens))
        feats.append(np.mean(lens))
        feats.append(np.std(lens))
        feats.append(sum(x * x for x in lens))
        feats.append(min(lens[0], lens[-1]))
        feats.append(max(lens[0], lens[-1]))
        feats.append(lens[0] + lens[-1])
        feats.append(abs(lens[0] - lens[-1]))

        # B. Interior & all run histograms (lengths 1..11+)
        for l_val in range(1, 11):
            feats.append(sum(1 for x in lens if x == l_val))
            feats.append(sum(1 for x in int_lens if x == l_val))
        feats.append(sum(1 for x in lens if x >= 11))
        feats.append(sum(1 for x in int_lens if x >= 11))
        feats.append(sum(1 for x in int_lens if 2 <= x <= 5))
        feats.append(sum(1 for x in int_lens if x in (2, 3)))
        feats.append(sum(1 for x in int_lens if 6 <= x <= 10))

        # C. Exact rule violation counts (symmetrized over forward & reverse)
        v1_f = sum(1 for x in lens[:-1] if x not in (2, 3)) + (0 if lens[-1] in (1, 2, 3) else 1)
        v1_r = sum(1 for x in lens[1:] if x not in (2, 3)) + (0 if lens[0] in (1, 2, 3) else 1)
        feats.extend([min(v1_f, v1_r), max(v1_f, v1_r)])

        valid_s2 = {1, 6, 7, 8, 9, 10}
        v2_f = sum(1 for x in lens[:-1] if x not in valid_s2) + (0 if 1 <= lens[-1] <= 10 else 1)
        v2_r = sum(1 for x in lens[1:] if x not in valid_s2) + (0 if 1 <= lens[0] <= 10 else 1)
        feats.extend([min(v2_f, v2_r), max(v2_f, v2_r)])

        # D. Contiguous 1-run bursts & transitions in lens
        max_ones = 0
        cur_ones = 0
        for x in lens:
            if x == 1:
                cur_ones += 1
                max_ones = max(max_ones, cur_ones)
            else:
                cur_ones = 0
        feats.append(max_ones)
        feats.append(sum(1 for a, b in zip(lens[:-1], lens[1:]) if a == 1 and b == 1))
        feats.append(sum(1 for a, b in zip(lens[:-1], lens[1:]) if (a == 1 and b >= 6) or (a >= 6 and b == 1)))
        feats.append(sum(1 for a, b in zip(lens[:-1], lens[1:]) if a >= 6 and b >= 6))
        feats.append(sum(1 for a, b in zip(lens[:-1], lens[1:]) if a in (2, 3) and b in (2, 3)))

        # E. Sorted symbol frequency partition (6) + skeleton sorted counts (6)
        cnts = sorted(Counter(s).values(), reverse=True)
        cnts += [0] * (6 - len(cnts))
        feats.extend(cnts)
        feats.append(len(set(s)))
        feats.append(sum(c * c for c in cnts))

        scnts = sorted(Counter(skel).values(), reverse=True)
        scnts += [0] * (6 - len(scnts))
        feats.extend(scnts)

        # F. Skeleton return distances d=2..5
        for d in [2, 3, 4, 5]:
            feats.append(sum(1 for i in range(d, m) if skel[i] == skel[i - d]))

        # G. Autocorrelation at lags d=1..14 (automatically S6 x Z2 invariant!)
        for d in range(1, 15):
            feats.append(sum(1 for i in range(28 - d) if s[i] == s[i + d]))

        # H. Transition matrix singular values (6) & symmetrized eigenvalues (6)
        arr = [ord(c) - ord('A') for c in s]
        Nmat = np.zeros((6, 6), dtype=np.float64)
        for a, b in zip(arr[:-1], arr[1:]):
            Nmat[a, b] += 1.0
        sv = np.linalg.svd(Nmat, compute_uv=False)
        ev = np.linalg.eigvalsh(0.5 * (Nmat + Nmat.T))[::-1]
        feats.extend(sv.tolist())
        feats.extend(ev.tolist())

        # I. Canonical k-gram orbit counts for k=2, 3, 4, 5!
        for k, idx_map in [(2, K2_IDX), (3, K3_IDX), (4, K4_IDX), (5, K5_IDX)]:
            vec = [0] * len(idx_map)
            for i in range(28 - k + 1):
                sub_s = s[i:i+k]
                orb = min(canon_s6(sub_s), canon_s6(sub_s[::-1]))
                vec[idx_map[orb]] += 1
            feats.extend(vec)

        rows.append(feats)
    return np.asarray(rows, dtype=np.float32)

t0 = time.time()
print("\nExtracting S6 x Z2 invariant features...")
X_pure_tr = extract_pure_invariant_features(train_df["string"].tolist())
X_pure_te = extract_pure_invariant_features(test_df["string"].tolist())
print(f"Feature matrix shapes: Train={X_pure_tr.shape}, Test={X_pure_te.shape} ({time.time() - t0:.1f}s)")

# ==============================================================================
# 4. PYTORCH S6 x Z2 INVARIANT SIAMESE NEURAL NETWORK ON GPU
# ==============================================================================
def build_nn_tensors(strings):
    # Forward & reverse canonical sequences (N, 28) in 0..5, plus 28x28 equality matrix M!
    N = len(strings)
    seq_f = np.zeros((N, 28), dtype=np.int64)
    seq_r = np.zeros((N, 28), dtype=np.int64)
    eq_f = np.zeros((N, 28, 28), dtype=np.float32)
    eq_r = np.zeros((N, 28, 28), dtype=np.float32)
    for i, s in enumerate(strings):
        cf = canon_s6(s)
        cr = canon_s6(s[::-1])
        seq_f[i] = cf
        seq_r[i] = cr
        af = np.array(cf)
        ar = np.array(cr)
        eq_f[i] = (af[:, None] == af[None, :]).astype(np.float32)
        eq_r[i] = (ar[:, None] == ar[None, :]).astype(np.float32)
    return seq_f, seq_r, eq_f, eq_r

class InvariantSignalNet(nn.Module):
    def __init__(self, aux_dim: int):
        super().__init__()
        self.emb = nn.Embedding(6, 16)
        # Input per position t=0..27: 16 (canon emb) + 28 (row of equality matrix M[t, :]) = 44 channels!
        self.conv = nn.Sequential(
            nn.Conv1d(44, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.gru = nn.GRU(64, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.aux_mlp = nn.Sequential(
            nn.Linear(aux_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 * 2 + 64, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 3),
        )

    def encode_one(self, seq, eq):
        # seq: (B, 28), eq: (B, 28, 28)
        x = torch.cat([self.emb(seq), eq], dim=-1)  # (B, 28, 44)
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)  # (B, 28, 64)
        out, _ = self.gru(x)  # (B, 28, 128)
        mean_pool = out.mean(dim=1)
        max_pool = out.max(dim=1).values
        return torch.cat([mean_pool, max_pool], dim=-1)  # (B, 256)

    def forward(self, seq_f, seq_r, eq_f, eq_r, aux):
        # Exact Z2 symmetrization over forward and reverse!
        h = 0.5 * (self.encode_one(seq_f, eq_f) + self.encode_one(seq_r, eq_r))
        ha = self.aux_mlp(aux)
        return self.head(torch.cat([h, ha], dim=-1))

def train_predict_nn(seq_f_tr, seq_r_tr, eq_f_tr, eq_r_tr, aux_tr, y_tr,
                     seq_f_va, seq_r_va, eq_f_va, eq_r_va, aux_va,
                     seq_f_te, seq_r_te, eq_f_te, eq_r_te, aux_te, seed=42):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    scaler = StandardScaler()
    aux_tr_s = scaler.fit_transform(aux_tr).astype(np.float32)
    aux_va_s = scaler.transform(aux_va).astype(np.float32)
    aux_te_s = scaler.transform(aux_te).astype(np.float32)

    ds_tr = TensorDataset(
        torch.tensor(seq_f_tr), torch.tensor(seq_r_tr),
        torch.tensor(eq_f_tr), torch.tensor(eq_r_tr),
        torch.tensor(aux_tr_s), torch.tensor(y_tr, dtype=torch.long)
    )
    dl_tr = DataLoader(ds_tr, batch_size=128, shuffle=True)

    model = InvariantSignalNet(aux_tr_s.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)
    crit = nn.CrossEntropyLoss()

    for epoch in range(18):
        model.train()
        for b_sf, b_sr, b_ef, b_er, b_ax, b_y in dl_tr:
            b_sf, b_sr = b_sf.to(device), b_sr.to(device)
            b_ef, b_er = b_ef.to(device), b_er.to(device)
            b_ax, b_y = b_ax.to(device), b_y.to(device)
            opt.zero_grad()
            logits = model(b_sf, b_sr, b_ef, b_er, b_ax)
            loss = crit(logits, b_y)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        logits_va = model(
            torch.tensor(seq_f_va, device=device), torch.tensor(seq_r_va, device=device),
            torch.tensor(eq_f_va, device=device), torch.tensor(eq_r_va, device=device),
            torch.tensor(aux_va_s, device=device)
        )
        probs_va = torch.softmax(logits_va, dim=-1).cpu().numpy()

        logits_te = model(
            torch.tensor(seq_f_te, device=device), torch.tensor(seq_r_te, device=device),
            torch.tensor(eq_f_te, device=device), torch.tensor(eq_r_te, device=device),
            torch.tensor(aux_te_s, device=device)
        )
        probs_te = torch.softmax(logits_te, dim=-1).cpu().numpy()
    return probs_va, probs_te

# ==============================================================================
# 5. 10-FOLD STRATIFIED CROSS-VALIDATION BENCHMARK
# ==============================================================================
y_all = train_df["source"].values
train_lens = [get_run_lens(s) for s in train_df["string"]]
test_lens = [get_run_lens(s) for s in test_df["string"]]
seq_f_tr, seq_r_tr, eq_f_tr, eq_r_tr = build_nn_tensors(train_df["string"].tolist())
seq_f_te, seq_r_te, eq_f_te, eq_r_te = build_nn_tensors(test_df["string"].tolist())

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)

models_oof = {
    "Bayes_Supervised": np.zeros((len(train_df), 3)),
    "Bayes_SemiSup_EM": np.zeros((len(train_df), 3)),
    "LGBM_PureFeats":   np.zeros((len(train_df), 3)),
    "Cat_WithBayes":    np.zeros((len(train_df), 3)),
    "LGBM_WithBayes":   np.zeros((len(train_df), 3)),
    "XGB_WithBayes":    np.zeros((len(train_df), 3)),
    "SiameseNN_CUDA":   np.zeros((len(train_df), 3)),
}
models_test = {k: np.zeros((len(test_df), 3)) for k in models_oof}

print(f"\nRunning 10-Fold Stratified CV (CUDA={torch.cuda.is_available()})...")
t_cv = time.time()

for fold, (tr_idx, va_idx) in enumerate(skf.split(X_pure_tr, y_all)):
    lens_tr_f = [train_lens[i] for i in tr_idx]
    lens_va_f = [train_lens[i] for i in va_idx]
    y_tr_f = y_all[tr_idx]

    # 1. Supervised Exact Renewal Bayes
    q0_s, q1_s, q2_s, pri_s, pars_s = fit_generative_params(lens_tr_f, y_tr_f, unlabeled_lens=None)
    p_va_bs, _ = predict_bayes(lens_va_f, q0_s, q1_s, q2_s, pri_s)
    p_te_bs, _ = predict_bayes(test_lens, q0_s, q1_s, q2_s, pri_s)
    models_oof["Bayes_Supervised"][va_idx] = p_va_bs
    models_test["Bayes_Supervised"] += p_te_bs / 10.0

    # 2. Semi-Supervised Exact Renewal EM (uses unlabeled val + test!)
    q0_e, q1_e, q2_e, pri_e, pars_e = fit_generative_params(lens_tr_f, y_tr_f, unlabeled_lens=lens_va_f + test_lens)
    p_va_em, _ = predict_bayes(lens_va_f, q0_e, q1_e, q2_e, pri_e)
    p_te_em, _ = predict_bayes(test_lens, q0_e, q1_e, q2_e, pri_e)
    models_oof["Bayes_SemiSup_EM"][va_idx] = p_va_em
    models_test["Bayes_SemiSup_EM"] += p_te_em / 10.0

    # Build leak-free generative feature block from q0_s, q1_s, q2_s!
    def build_gen_feats(llist):
        d0 = exact_renewal_dir_logliks(llist, q0_s)
        d1 = exact_renewal_dir_logliks(llist, q1_s)
        d2 = exact_renewal_dir_logliks(llist, q2_s)
        pr, lls = predict_bayes(llist, q0_s, q1_s, q2_s, pri_s)
        # Pairwise log-likelihood ratios (clipped for numerical neatness in trees/NN)
        llr_01 = np.clip(lls[:, 0] - lls[:, 1], -60.0, 60.0)[:, None]
        llr_02 = np.clip(lls[:, 0] - lls[:, 2], -60.0, 60.0)[:, None]
        llr_12 = np.clip(lls[:, 1] - lls[:, 2], -60.0, 60.0)[:, None]
        return np.hstack([np.clip(d0, -60, 0), np.clip(d1, -60, 0), np.clip(d2, -60, 0), pr, llr_01, llr_02, llr_12]).astype(np.float32)

    G_tr = build_gen_feats(lens_tr_f)
    G_va = build_gen_feats(lens_va_f)
    G_te = build_gen_feats(test_lens)

    X_tr_full = np.hstack([X_pure_tr[tr_idx], G_tr])
    X_va_full = np.hstack([X_pure_tr[va_idx], G_va])
    X_te_full = np.hstack([X_pure_te, G_te])

    # 3. Pure-Feature LightGBM (NO Bayes features, to see what pure ML does on Test idx=2391!)
    m_lgb_pure = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.04, num_leaves=31,
        subsample_for_bin=5000, colsample_bytree=0.8, subsample=0.8,
        random_state=SEED + fold, verbose=-1, n_jobs=-1
    )
    m_lgb_pure.fit(X_pure_tr[tr_idx], y_tr_f)
    models_oof["LGBM_PureFeats"][va_idx] = m_lgb_pure.predict_proba(X_pure_tr[va_idx])
    models_test["LGBM_PureFeats"] += m_lgb_pure.predict_proba(X_pure_te) / 10.0

    # 4. CatBoost + Bayes + Invariant features
    m_cat = CatBoostClassifier(
        iterations=500, learning_rate=0.05, depth=5,
        random_seed=SEED + fold, verbose=0, thread_count=-1
    )
    m_cat.fit(X_tr_full, y_tr_f)
    models_oof["Cat_WithBayes"][va_idx] = m_cat.predict_proba(X_va_full)
    models_test["Cat_WithBayes"] += m_cat.predict_proba(X_te_full) / 10.0

    # 5. LightGBM + Bayes + Invariant features
    m_lgb = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.04, num_leaves=23, min_child_samples=15,
        colsample_bytree=0.8, subsample=0.8, random_state=SEED + fold, verbose=-1, n_jobs=-1
    )
    m_lgb.fit(X_tr_full, y_tr_f)
    models_oof["LGBM_WithBayes"][va_idx] = m_lgb.predict_proba(X_va_full)
    models_test["LGBM_WithBayes"] += m_lgb.predict_proba(X_te_full) / 10.0

    # 6. XGBoost + Bayes + Invariant features
    m_xgb = xgb.XGBClassifier(
        n_estimators=400, learning_rate=0.04, max_depth=4, min_child_weight=3,
        colsample_bytree=0.8, subsample=0.8, eval_metric="mlogloss",
        random_state=SEED + fold, n_jobs=-1
    )
    m_xgb.fit(X_tr_full, y_tr_f)
    models_oof["XGB_WithBayes"][va_idx] = m_xgb.predict_proba(X_va_full)
    models_test["XGB_WithBayes"] += m_xgb.predict_proba(X_te_full) / 10.0

    # 7. PyTorch Siamese Invariant NN on GPU
    p_va_nn, p_te_nn = train_predict_nn(
        seq_f_tr[tr_idx], seq_r_tr[tr_idx], eq_f_tr[tr_idx], eq_r_tr[tr_idx], X_tr_full, y_tr_f,
        seq_f_tr[va_idx], seq_r_tr[va_idx], eq_f_tr[va_idx], eq_r_tr[va_idx], X_va_full,
        seq_f_te, seq_r_te, eq_f_te, eq_r_te, X_te_full, seed=SEED + fold
    )
    models_oof["SiameseNN_CUDA"][va_idx] = p_va_nn
    models_test["SiameseNN_CUDA"] += p_te_nn / 10.0

    print(f"  Fold {fold+1:2d}/10 done ({time.time() - t_cv:.1f}s) | EM params: p0={pars_e[0]:.5f}, p1_2={pars_e[1]:.5f}, p2_1={pars_e[2]:.5f}")

print("\n=== 10-FOLD OUT-OF-FOLD RESULTS (N = 4500) ===")
for name, oof_p in models_oof.items():
    preds = oof_p.argmax(axis=1)
    acc = accuracy_score(y_all, preds)
    errs = int((preds != y_all).sum())
    ll = log_loss(y_all, np.clip(oof_p, 1e-15, 1.0))
    contest_score = int(100 * max(5 * (acc - 0.8), 0))
    print(f"  {name:18s} | OOF Acc = {acc:.6f} ({4500 - errs}/4500, errs={errs:2d}) | LogLoss = {ll:.6f} | SimScore = {contest_score}")

# Also evaluate Hybrid Ensemble (50% Exact SemiSup Bayes + 20% Cat + 15% XGB + 15% SiameseNN)
ens_oof = (
    0.55 * models_oof["Bayes_SemiSup_EM"]
    + 0.15 * models_oof["Cat_WithBayes"]
    + 0.15 * models_oof["XGB_WithBayes"]
    + 0.15 * models_oof["SiameseNN_CUDA"]
)
ens_te = (
    0.55 * models_test["Bayes_SemiSup_EM"]
    + 0.15 * models_test["Cat_WithBayes"]
    + 0.15 * models_test["XGB_WithBayes"]
    + 0.15 * models_test["SiameseNN_CUDA"]
)
e_preds = ens_oof.argmax(axis=1)
e_errs = int((e_preds != y_all).sum())
print(f"  {'Hybrid_Ensemble':18s} | OOF Acc = {accuracy_score(y_all, e_preds):.6f} ({4500 - e_errs}/4500, errs={e_errs:2d}) | LogLoss = {log_loss(y_all, np.clip(ens_oof, 1e-15, 1.0)):.6f}")

print("\n=== INSPECT ALL OOF ERRORS ACROSS MODELS ===")
for i in range(len(train_df)):
    wrong_by = [name for name, oof_p in models_oof.items() if oof_p[i].argmax() != y_all[i]]
    if wrong_by:
        print(f"  Train idx={i:4d} true={y_all[i]} | wrong_by={wrong_by} | {train_df['string'].iloc[i]} | lens={train_lens[i]}")

print("\n=== INSPECT ANY DISAGREEMENTS BETWEEN MODELS ON TEST (N = 3500) ===")
n_disagree = 0
for i in range(len(test_df)):
    preds_dict = {name: int(p[i].argmax()) for name, p in models_test.items()}
    if len(set(preds_dict.values())) > 1:
        n_disagree += 1
        print(f"  Test idx={i:4d} | {test_df['string'].iloc[i]} | lens={test_lens[i]}")
        for name, p in models_test.items():
            print(f"    {name:18s}: pred={p[i].argmax()} probs={np.round(p[i], 6)}")
print(f"Total Test rows with ANY disagreement across all 7 models: {n_disagree} / {len(test_df)}")

np.savez(
    os.path.join(DATA_DIR, "cv_audit_outputs.npz"),
    **{f"oof_{k}": v for k, v in models_oof.items()},
    **{f"test_{k}": v for k, v in models_test.items()},
    ens_oof=ens_oof,
    ens_te=ens_te,
)
print("Saved cv_audit_outputs.npz successfully.")

