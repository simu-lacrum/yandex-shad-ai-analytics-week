"""
Strict Submission Auditor for Yandex SHAD Contest Format & Calibration Sanity.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parent


def audit_csv(csv_path: Path, test_df: pd.DataFrame, train_df: pd.DataFrame) -> None:
    print(f"\n=== AUDITING {csv_path.name} ===", flush=True)
    assert csv_path.exists(), f"Missing file: {csv_path}"
    sub = pd.read_csv(csv_path)

    # 1. Exact header check
    assert list(sub.columns) == ["row_id", "prediction"], f"Bad columns: {list(sub.columns)}"
    # 2. Exact row count & ID alignment
    assert len(sub) == len(test_df) == 63270, f"Bad row count: {len(sub)}"
    assert sub["row_id"].isna().sum() == 0, "NaN in row_id"
    assert sub["row_id"].nunique() == len(test_df), "Duplicate row_ids!"
    assert set(sub["row_id"]) == set(test_df["row_id"]), "row_id set mismatch!"
    assert (sub["row_id"].to_numpy() == test_df["row_id"].to_numpy()).all(), "row_id order mismatch vs test.csv!"

    # 3. Finite [0, 1] check
    p = sub["prediction"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(p)), "Non-finite prediction values!"
    assert np.all((p >= 0.0) & (p <= 1.0)), f"Out-of-range predictions: min={p.min()}, max={p.max()}"
    assert np.std(p) > 1e-4, "Constant predictions!"

    # 4. Block & Cold-Start Calibration Diagnostics
    tr_ents = set(train_df["entity_id"].unique())
    tr_grps = set(train_df["group_id"].unique())
    is_cold = ((~test_df["entity_id"].isin(tr_ents)) | (~test_df["group_id"].isin(tr_grps))).to_numpy()
    blocks = np.array_split(np.arange(len(test_df)), 3)

    qs = np.quantile(p, [0.0, 0.01, 0.50, 0.90, 0.975, 0.99, 1.0])
    print(f"  PASS format & bounds | n={len(sub)} | mean={p.mean():.5f} | std={p.std():.5f}", flush=True)
    print(f"  Quantiles [0, 1%, 50%, 90%, 97.5%, 99%, 100%]: {[round(float(x), 6) for x in qs]}", flush=True)
    print(
        f"  Block means: B1={p[blocks[0]].mean():.5f}, B2={p[blocks[1]].mean():.5f}, B3={p[blocks[2]].mean():.5f} | "
        f"Warm mean={p[~is_cold].mean():.5f}, Cold mean={p[is_cold].mean():.5f}",
        flush=True,
    )


if __name__ == "__main__":
    train_df = pd.read_csv(ROOT / "train.csv")
    test_df = pd.read_csv(ROOT / "test.csv")
    for fname in ["submission.csv", "submission_hybrid.csv", "submission_causal.csv"]:
        fpath = ROOT / fname
        if fpath.exists():
            audit_csv(fpath, test_df, train_df)
