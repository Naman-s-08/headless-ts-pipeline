"""Interactively resolve REVIEW items against a running API.

Lists the pending review queue, then lets a human choose ALLOW or BLOCK for
each comment. The API must already be running, for example:

    uvicorn app.main:app --reload

Usage:
    python scripts/review_cli.py
    python scripts/review_cli.py --base-url http://127.0.0.1:8000 --reviewer alice
"""

from __future__ import annotations

import argparse
import getpass
import json
import urllib.error
import urllib.request
from typing import Any


def _request(method: str, url: str, payload: dict[str, Any] | None = None) -> Any:
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"{method} {url} failed ({exc.code}): {body}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"Cannot reach {url}: {exc.reason}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--reviewer", default=None)
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    reviewer = args.reviewer or getpass.getuser()

    queue = _request("GET", f"{base}/review-queue")
    if not queue:
        print("No pending reviews.")
        return

    print(f"{len(queue)} pending review(s). Reviewer: {reviewer}\n")
    for item in queue:
        print("-" * 60)
        print(f"id    : {item['id']}")
        print(f"score : {item['score']:.4f}")
        print(f"text  : {item['text']}")

        choice = input("[a]llow / [b]lock / [s]kip / [q]uit > ").strip().lower()
        if choice in ("q", "quit"):
            break
        if choice in ("", "s", "skip"):
            continue
        if choice not in ("a", "allow", "b", "block"):
            print("Unknown choice; skipping.")
            continue

        decision = "ALLOW" if choice.startswith("a") else "BLOCK"
        resolved = _request(
            "POST",
            f"{base}/reviews/{item['id']}/decision",
            {"decision": decision, "reviewer": reviewer},
        )
        print(f"-> {resolved['final_action']} by {resolved['reviewer']}")


if __name__ == "__main__":
    main()
