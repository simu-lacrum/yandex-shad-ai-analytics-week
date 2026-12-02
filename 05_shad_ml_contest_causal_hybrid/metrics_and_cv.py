"""
Exact competition metric and leak-free temporal + cold-start validation utilities.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def compute_contest_metrics(
    val_df: pd.DataFrame,
    preds: np.ndarray,
    train_entities: set,
    train_groups: set,
    block_mode: str = "equal_rows",
) -> dict:
    """
    Computes A1, A2, A3, Acold, Awarm, R, and Score (0..100) on a validation period.
    Assumes val_df has columns: ['event_time', 'entity_id', 'group_id', 'target'].
    """
    order = np.argsort(val_df["event_time"].to_numpy(), kind="mergesort")
    v = val_df.iloc[order].reset_index(drop=True)
    p = np.asarray(preds, dtype=np.float64)[order]
    y = v["target"].to_numpy(dtype=np.int32)

    if block_mode == "equal_rows":
        idx_blocks = np.array_split(np.arange(len(v)), 3)
    elif block_mode == "equal_time":
        t = v["event_time"].to_numpy(dtype=np.float64)
        t0, t3 = t.min(), t.max() + 1e-9
        edges = np.linspace(t0, t3, 4)
        idx_blocks = [np.where((t >= edges[k]) & (t < edges[k + 1]))[0] for k in range(3)]
    else:
        raise ValueError(f"Unknown block_mode: {block_mode}")

    A = [float(roc_auc_score(y[idx], p[idx])) for idx in idx_blocks]
    A1, A2, A3 = A[0], A[1], A[2]

    cold_mask = (~v["entity_id"].isin(train_entities)) | (~v["group_id"].isin(train_groups))
    cold_mask = cold_mask.to_numpy()
    if cold_mask.sum() > 0 and len(np.unique(y[cold_mask])) == 2:
        Acold = float(roc_auc_score(y[cold_mask], p[cold_mask]))
    else:
        Acold = float("nan")

    warm_mask = ~cold_mask
    Awarm = float(roc_auc_score(y[warm_mask], p[warm_mask])) if warm_mask.sum() > 0 and len(np.unique(y[warm_mask])) == 2 else float("nan")
    Aall = float(roc_auc_score(y, p))

    mean_blocks = (A1 + A2 + A3) / 3.0
    min_all = min(A1, A2, A3, Acold)
    R = 0.50 * mean_blocks + 0.25 * Acold + 0.25 * min_all
    score = 100.0 * float(np.clip((R - 0.55) / 0.20, 0.0, 1.0))

    return {
        "Score": score,
        "R": R,
        "A1": A1,
        "A2": A2,
        "A3": A3,
        "mean_A123": mean_blocks,
        "Acold": Acold,
        "Awarm": Awarm,
        "Aall": Aall,
        "min_4": min_all,
        "cold_frac": float(cold_mask.mean()),
        "cold_n": int(cold_mask.sum()),
        "cold_pos": int(y[cold_mask].sum()),
    }


def format_metrics(m: dict, prefix: str = "") -> str:
    return (
        f"{prefix}Score={m['Score']:6.2f} | R={m['R']:.5f} | "
        f"A1={m['A1']:.4f} A2={m['A2']:.4f} A3={m['A3']:.4f} (mean={m['mean_A123']:.4f}) | "
        f"Acold={m['Acold']:.4f} (n={m['cold_n']}, pos={m['cold_pos']}) | Awarm={m['Awarm']:.4f} | min={m['min_4']:.4f}"
    )
