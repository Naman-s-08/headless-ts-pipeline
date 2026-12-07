"""Bootstrap CI for the D4 scoring-rule difference.

Compares average precision (PR-AUC) for `score` (toxic) vs `score_max6`
without importing sklearn, so it also runs where scipy DLLs are blocked.

Usage:
    python scripts/bootstrap_d4.py --scores results/val_scores.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Step-wise average precision, matching sklearn's definition."""
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]

    # Last index of each block of tied scores.
    last = np.r_[np.where(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tp = np.cumsum(y_sorted)[last]
    fp = (last + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / tp[-1] if tp[-1] else np.zeros_like(tp)

    mrec = np.r_[0.0, recall]
    mpre = np.r_[0.0, precision]
    return float(np.sum(np.diff(mrec) * mpre[1:]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.scores)
    y = df["label"].to_numpy().astype(int)
    toxic = df["score"].to_numpy().astype(float)
    max6 = df["score_max6"].to_numpy().astype(float)

    ap_toxic = average_precision(y, toxic)
    ap_max6 = average_precision(y, max6)
    print(f"AP toxic = {ap_toxic:.6f}")
    print(f"AP max6  = {ap_max6:.6f}")
    print(f"delta    = {ap_max6 - ap_toxic:+.6f}")

    rng = np.random.default_rng(args.seed)
    deltas = []
    for _ in range(args.n):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        if yb.sum() in (0, len(y)):
            continue
        deltas.append(
            average_precision(yb, max6[idx]) - average_precision(yb, toxic[idx])
        )

    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    print(f"bootstrap n = {len(deltas)}")
    print(f"delta mean = {deltas.mean():+.6f}")
    print(f"95% CI     = [{lo:+.6f}, {hi:+.6f}]")
    print(f"P(delta>0) = {(deltas > 0).mean():.3f}")


if __name__ == "__main__":
    main()
