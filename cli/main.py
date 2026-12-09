"""
Command-line interface for the headless trust & safety pipeline.

Usage:

    python cli.py moderate "your text here"
    python cli.py moderate "your text here" --allow 0.25 --review 0.85
    python cli.py evaluate --input data/processed/val.csv --scores results/val_scores.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python cli.py` from anywhere without PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.model import ToxicityModel  # noqa: E402
from app.policy import decide  # noqa: E402
from app.preprocess import clean_text  # noqa: E402


def moderate(text: str, allow_t: float, review_t: float) -> None:
    """Moderate a single text and print the decision."""
    cleaned = clean_text(text)
    model = ToxicityModel()
    model.load()
    label, score = model.predict(cleaned)
    action = decide(score, allow_t, review_t)

    print(f"Original:   {text}")
    print(f"Cleaned:    {cleaned}")
    print(f"Label:      {label}")
    print(f"Score:      {score:.4f}")
    print(f"Action:     {action.value}")


def main() -> None:
    settings = get_settings()

    parser = argparse.ArgumentParser(
        description="Headless Trust & Safety Pipeline - CLI"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # moderate subcommand
    mod_parser = subparsers.add_parser(
        "moderate", help="Moderate a single text comment"
    )
    mod_parser.add_argument("text", help="comment to moderate")
    mod_parser.add_argument(
        "--allow",
        type=float,
        default=settings.toxicity_allow_threshold,
        help="ALLOW threshold (default from .env)",
    )
    mod_parser.add_argument(
        "--review",
        type=float,
        default=settings.toxicity_review_threshold,
        help="REVIEW threshold (default from .env)",
    )

    # evaluate subcommand (placeholder for future bulk evaluation)
    subparsers.add_parser(
        "evaluate", help="Bulk evaluation (see scripts/evaluate.py)"
    )

    args = parser.parse_args()

    if args.command == "moderate":
        moderate(args.text, args.allow, args.review)
    elif args.command == "evaluate":
        print("Use: python scripts/evaluate.py ...")


if __name__ == "__main__":
    main()
