"""Score one comment interactively and show the full decision output.

Prints the cleaned text, all six label probabilities, the informational label,
the `toxic` score, and the ALLOW / REVIEW / BLOCK action.

Usage (from the repo root, in an environment with torch + transformers):

    python scripts/try_comment.py
    python scripts/try_comment.py "you are an idiot"
    python scripts/try_comment.py "you are an idiot" --allow 0.25 --review 0.85

If no text argument is given the script prompts for one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow `python scripts/try_comment.py` from anywhere without PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.model import ToxicityModel  # noqa: E402
from app.policy import decide  # noqa: E402
from app.preprocess import clean_text  # noqa: E402

LABELS = ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate")


def main() -> None:
    settings = get_settings()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="comment to score; prompt if omitted")
    parser.add_argument("--allow", type=float, default=settings.toxicity_allow_threshold)
    parser.add_argument("--review", type=float, default=settings.toxicity_review_threshold)
    args = parser.parse_args()

    text = args.text if args.text is not None else input("Comment> ")
    cleaned = clean_text(text)
    if not cleaned:
        raise SystemExit("clean_text() produced an empty string; nothing to score")

    print(f"\nraw     : {text!r}")
    print(f"cleaned : {cleaned!r}")
    print(
        f"policy  : ALLOW < {args.allow:.2f}  |  "
        f"REVIEW {args.allow:.2f}-{args.review:.2f}  |  BLOCK > {args.review:.2f}"
    )

    model = ToxicityModel()
    print("\nloading model (first run downloads ~438 MB)...")
    model.load()

    # One forward pass; derive label/score exactly like predict() does.
    scores = model.predict_scores_batch([cleaned])[0]
    score = scores["toxic"]
    label = "toxic" if score >= 0.5 else "non_toxic"
    action = decide(score, args.allow, args.review)

    print("\nlabel scores (independent probabilities):")
    for name in LABELS:
        print(f"  {name:14s} {scores[name]:.6f}")
    print(f"  {'sum':14s} {sum(scores.values()):.6f}")

    print(f"\ntoxic score : {score:.6f}")
    print(f"label       : {label}  (informational only)")
    print(f"action      : {action.value}")
    print("\nresult:")
    print(
        json.dumps(
            {
                "text": text,
                "cleaned_text": cleaned,
                "label": label,
                "score": score,
                "action": action.value,
                "thresholds": {"allow": args.allow, "review": args.review},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
