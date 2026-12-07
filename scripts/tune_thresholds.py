"""Week 4 threshold sweep for the ALLOW / REVIEW / BLOCK policy.

Runs on cached scores (``results/val_scores.csv``) and uses numpy/pandas only,
so it works where scikit-learn's native DLLs are unavailable.

A point (allow, review) is feasible when:

- auto-allow miss (toxic rows with ``score < allow``) is at most ``--max-miss``;
- REVIEW workload (``allow <= score <= review``) is at most ``--max-review``.

Feasible points are ranked by BLOCK precision, then by auto-allow miss.

Usage:
    python scripts/tune_thresholds.py --scores results/val_scores.csv
    python scripts/tune_thresholds.py --scores results/val_scores.csv --allow 0.25 --review 0.85
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def metrics(
    y: np.ndarray,
    scores: np.ndarray,
    allow: float,
    review: float,
) -> dict[str, float | int]:
    """Return the operating metrics for one (allow, review) pair."""
    if not (0.0 <= allow < review <= 1.0):
        raise ValueError("need 0 <= allow < review <= 1")

    allow_mask = scores < allow
    review_mask = (scores >= allow) & (scores <= review)
    block_mask = scores > review

    positives = int(y.sum())
    toxic_allow = int((allow_mask & (y == 1)).sum())
    block_total = int(block_mask.sum())
    fp_block = int((block_mask & (y == 0)).sum())

    # Binary operating threshold: score >= allow counts as predicted toxic.
    predicted_toxic = ~allow_mask
    tp = int((predicted_toxic & (y == 1)).sum())
    fp = int((predicted_toxic & (y == 0)).sum())
    fn = int((~predicted_toxic & (y == 1)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "allow": allow,
        "review": review,
        "allow_n": int(allow_mask.sum()),
        "review_n": int(review_mask.sum()),
        "block_n": block_total,
        "review_pct": float(review_mask.mean() * 100),
        "toxic_allow": toxic_allow,
        "miss_pct": float(toxic_allow / positives * 100) if positives else 0.0,
        "block_precision": (block_total - fp_block) / block_total if block_total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _fmt(row: dict[str, float | int]) -> str:
    return (
        f"{row['allow']:.2f}/{row['review']:.2f} "
        f"allow={row['allow_n']} review={row['review_n']} ({row['review_pct']:.2f}%) "
        f"block={row['block_n']} miss={row['toxic_allow']} ({row['miss_pct']:.2f}%) "
        f"blockP={row['block_precision']:.3f} "
        f"P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--score-col", default="score")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--max-miss", type=float, default=5.0, help="percent")
    parser.add_argument("--max-review", type=float, default=10.0, help="percent")
    parser.add_argument("--allow", type=float, help="print this operating point too")
    parser.add_argument("--review", type=float, help="print this operating point too")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    df = pd.read_csv(args.scores)
    y = df[args.label_col].to_numpy().astype(int)
    scores = df[args.score_col].to_numpy().astype(float)
    positives = int(y.sum())
    print(
        f"rows={len(y)} positives={positives} "
        f"prevalence={positives / len(y):.2%} score={args.score_col}"
    )

    rows = [
        metrics(y, scores, round(float(allow), 2), round(float(review), 2))
        for allow in np.arange(0.05, 0.61, 0.01)
        for review in np.arange(0.50, 0.96, 0.05)
        if allow < review
    ]

    if args.allow is not None and args.review is not None:
        print("\nChosen point:")
        print(_fmt(metrics(y, scores, args.allow, args.review)))

    feasible = [
        row
        for row in rows
        if row["miss_pct"] <= args.max_miss and row["review_pct"] <= args.max_review
    ]
    feasible.sort(key=lambda row: (-row["block_precision"], row["miss_pct"], -row["f1"]))

    print(
        f"\nFeasible: miss <= {args.max_miss:.1f}% and "
        f"review <= {args.max_review:.1f}% "
        f"({len(feasible)} of {len(rows)} points), "
        "ranked by BLOCK precision then miss:"
    )
    for row in feasible[: args.top]:
        print(_fmt(row))


if __name__ == "__main__":
    main()
