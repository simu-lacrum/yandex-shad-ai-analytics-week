"""
Production Track 1 Pipeline: 100% Strictly Causal 5-Family Ensemble -> submission_causal.csv.

Every prediction at test row i (event_time = t_i) uses ONLY:
  - train.csv events and labels (t < 180d)
  - test.csv events up to and including t_i (0.0 future lookahead in test.csv!)

Combines 5 diverse model families in calibrated log-odds space (`Blend_B`):
  - 50% Shallow Oblivious CatBoost (6 models across depths 4, 5, 6)
  - 22% Shallow Histogram XGBoost (5 models across depths 3, 4)
  - 16% Shallow Leaf-Wise LightGBM (5 models across leaves 12, 15, 18)
  -  6% Regularized CUDA ShallowTabMLP (4 seeds, temporal early-stopped)
  -  6% Cubic B-Spline + Pairwise Cat L2 Logistic GAM
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

from audit_submissions import audit_csv
from features_causal import build_causal_features
from models_causal import (
    compute_sample_weights,
    fit_predict_catboost,
    fit_predict_lgbm,
    fit_predict_shallow_mlp,
    fit_predict_spline_gam,
    fit_predict_xgboost,
    safe_logit,
)

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parent


def run_causal_pipeline(
    weights: tuple[float, float, float, float, float] = (0.50, 0.22, 0.16, 0.06, 0.06),
) -> np.ndarray:
    t0 = time.time()
    print("=== TRACK 1: RUNNING 100% STRICTLY CAUSAL PRODUCTION PIPELINE ===", flush=True)
    train_df = pd.read_csv(ROOT / "train.csv")
    test_df = pd.read_csv(ROOT / "test.csv")

    X_tr, X_te, fcols, _ = build_causal_features(train_df, test_df)
    y_tr = train_df["target"].to_numpy(dtype=np.int32)
    w_tr = compute_sample_weights(train_df, half_life_days=60.0)
    print(f"[Causal] Built causal feature pool ({len(fcols)} cols -> 63 selected) in {time.time()-t0:.1f}s", flush=True)

    mt = time.time()
    p_cb = fit_predict_catboost(X_tr, y_tr, w_tr, X_te)
    print(f"[Causal] 6-model CatBoost      done in {time.time()-mt:.1f}s (mean={p_cb.mean():.5f})", flush=True)

    mt = time.time()
    p_xgb = fit_predict_xgboost(X_tr, y_tr, w_tr, X_te)
    print(f"[Causal] 5-model XGBoost       done in {time.time()-mt:.1f}s (mean={p_xgb.mean():.5f})", flush=True)

    mt = time.time()
    p_lgb = fit_predict_lgbm(X_tr, y_tr, w_tr, X_te)
    print(f"[Causal] 5-model LightGBM      done in {time.time()-mt:.1f}s (mean={p_lgb.mean():.5f})", flush=True)

    mt = time.time()
    p_mlp = fit_predict_shallow_mlp(X_tr, y_tr, w_tr, X_te, train_df)
    print(f"[Causal] 4-seed ShallowTabMLP  done in {time.time()-mt:.1f}s (mean={p_mlp.mean():.5f})", flush=True)

    mt = time.time()
    p_gam = fit_predict_spline_gam(X_tr, y_tr, w_tr, X_te)
    print(f"[Causal] SplineLogit GAM       done in {time.time()-mt:.1f}s (mean={p_gam.mean():.5f})", flush=True)

    w_cb, w_xgb, w_lgb, w_mlp, w_gam = weights
    p_causal = expit(
        w_cb * safe_logit(p_cb)
        + w_xgb * safe_logit(p_xgb)
        + w_lgb * safe_logit(p_lgb)
        + w_mlp * safe_logit(p_mlp)
        + w_gam * safe_logit(p_gam)
    )

    # Check pairwise Spearman rank correlations across the 5 diverse model families!
    comp_df = pd.DataFrame({"CB": p_cb, "XGB": p_xgb, "LGB": p_lgb, "MLP": p_mlp, "GAM": p_gam})
    print("\n[Causal] Spearman Rank Correlations across the 5 Diverse Model Families:")
    print(comp_df.corr(method="spearman").round(4).to_string(), flush=True)

    np.savez_compressed(
        ROOT / "preds_causal_components.npz",
        row_id=test_df["row_id"].to_numpy(),
        p_cb=p_cb,
        p_xgb=p_xgb,
        p_lgb=p_lgb,
        p_mlp=p_mlp,
        p_gam=p_gam,
        p_causal=p_causal,
    )

    out_path = ROOT / "submission_causal.csv"
    pd.DataFrame({"row_id": test_df["row_id"], "prediction": p_causal}).to_csv(out_path, index=False)
    print(f"\n[Causal] Saved {out_path} in {time.time()-t0:.1f}s total.", flush=True)
    audit_csv(out_path, test_df, train_df)
    return p_causal


if __name__ == "__main__":
    run_causal_pipeline()
