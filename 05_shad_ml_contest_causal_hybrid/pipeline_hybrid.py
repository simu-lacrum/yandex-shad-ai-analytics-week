"""
Production Track 2 Pipeline: Exact Bayesian / Combinatorial Hybrid Solver
-> submission.csv and submission_hybrid.csv.

Combines the calibrated strictly-causal Track 1 ensemble prior `p_causal` with all
exact sliding-window integer equations from `f_15` and `f_13` in test.csv.
"""
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

from audit_submissions import audit_csv
from pipeline_causal import run_causal_pipeline
from solver_hybrid import solve_hybrid_posterior

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parent


def run_hybrid_pipeline(
    n_milp_samples: int = 40,
    tau_milp: float = 0.70,
    alpha_kl: float = 0.55,
) -> np.ndarray:
    t0 = time.time()
    print("=== TRACK 2: RUNNING EXACT BAYESIAN HYBRID PRODUCTION PIPELINE ===", flush=True)
    train_df = pd.read_csv(ROOT / "train.csv")
    test_df = pd.read_csv(ROOT / "test.csv")

    causal_csv = ROOT / "submission_causal.csv"
    if causal_csv.exists():
        sub_c = pd.read_csv(causal_csv)
        assert (sub_c["row_id"].to_numpy() == test_df["row_id"].to_numpy()).all()
        p_prior = sub_c["prediction"].to_numpy(dtype=np.float64)
        print(f"[Hybrid] Loaded calibrated causal prior from {causal_csv.name} (mean={p_prior.mean():.5f})", flush=True)
    else:
        p_prior = run_causal_pipeline()

    p_hybrid = solve_hybrid_posterior(
        train_df,
        test_df,
        p_prior,
        n_milp_samples=n_milp_samples,
        tau_milp=tau_milp,
        alpha_kl=alpha_kl,
        seed=42,
        verbose=True,
    )

    sub_df = pd.DataFrame({"row_id": test_df["row_id"], "prediction": p_hybrid})
    main_path = ROOT / "submission.csv"
    hyb_path = ROOT / "submission_hybrid.csv"
    sub_df.to_csv(main_path, index=False)
    shutil.copyfile(main_path, hyb_path)

    print(f"[Hybrid] Saved {main_path.name} & {hyb_path.name} in {time.time()-t0:.1f}s.", flush=True)
    audit_csv(main_path, test_df, train_df)
    return p_hybrid


if __name__ == "__main__":
    run_hybrid_pipeline()
