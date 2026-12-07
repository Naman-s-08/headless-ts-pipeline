# Decisions log — headless-ts-pipeline

Owner: Person B (ML & Evaluation Lead)
Status: **D4 and D6 decided by B** (pending A/C acknowledgement); D1–D3 and D5
are **Proposed** — awaiting agreement with A and C.
Date: 24 Nov 2026 (catching up Week 1); updated 7 Dec 2026 (Week 4).

These proposals answer the open issues in the Person B playbook. Once agreed,
change the status to **Accepted** and record the date. Any later change to
`predict()` or `decide()` signatures must go through a PR that updates this file.

---

## D1 — Data pool for val/test (playbook issue #1)

**Problem.** `unitary/toxic-bert` was trained on the Jigsaw train data. Splitting
our val/test from `train.csv` would leak examples the model has already seen and
make F1 look better than reality.

**Proposal.** Build val and test from the **official `test.csv` + `test_labels.csv`**.
Drop rows where any of the 6 labels is `-1` (not scored). Roughly 64k rows remain.

**Why.** Avoids contamination; gives an honest estimate.

**Open for A/C.** Confirm we accept this trade-off (smaller pool, but unbiased).

---

## D2 — Split sizes and caching (playbook issue #3)

**Problem.** 1,000 val rows at ~10% positives is only ~100 positives, so a single
example moves recall by ~1%. Re-running inference for each experiment is slow.

**Proposal.**
- Stratified split: **3,000 val / 3,000 test**, fixed `seed = 42`.
- Save `data/processed/val.csv` and `data/processed/test.csv` with columns
  `id, comment_text, label` plus the 6 raw labels.
- Cache model scores once to `results/val_scores.csv` and `results/test_scores.csv`
  (columns: `id, label, score_raw, score_clean` and all 6 scores).
- Report 95% bootstrap confidence intervals for recall, precision and F1.

**Why.** Stable thresholds, fast re-runnable metrics, honest uncertainty.

---

## D3 — Label semantics in `predict()` (playbook issue #5)

**Problem.** The contract says `predict()` returns `(label, score)` but never
defines `label`. A score of 0.45 could produce `label = non_toxic` while
`decide()` returns `REVIEW` — confusing but intentional.

**Proposal.**
- `label` is **informational only**: `toxic` if `score >= 0.5`, else `non_toxic`.
- `action` is the real decision, produced by `app.policy.decide(score, allow_t, review_t)`.
- Document this in the README so nobody treats `label` as the moderation result.

**Open for A.** Confirm the API response exposes both fields clearly.

---

## D4 — Scoring rule: `toxic` vs max-of-6 (playbook issue #2)

**Problem.** Binary ground truth is `1` if **any** of the 6 Jigsaw columns is 1,
but the model wrapper currently reads only the `toxic` output. Rows flagged only
as insult/obscene/threat/identity_hate may get a low `toxic` score.

**Proposal.** On val, compare two scoring rules:
1. `toxic` score only (current default).
2. `max` of all 6 scores.

Pick the winner by **PR-AUC and recall**, then record it here. `predict()` still
returns one float, so whichever rule wins becomes that float.

**Result (7 Dec 2026, 3,000-row val, allow 0.40).**

| Rule | PR-AUC | ROC-AUC | Precision | Recall | F1 | Predicted toxic |
|---|---:|---:|---:|---:|---:|---:|
| `toxic` | 0.810760 | 0.973028 | 0.5150 | 0.9352 | 0.6642 | 532 |
| `max6` | 0.811106 | 0.973105 | 0.5102 | 0.9352 | 0.6602 | 537 |

`max6` wins PR-AUC by **+0.00035** and ties on recall, but the gain is not real:
2,000 bootstrap resamples give a 95% CI for the PR-AUC difference of
**[-0.00021, +0.00103]**, which includes zero. Precision and F1 are slightly
*worse* for `max6`.

**Decision.** Keep **`toxic`** as the production scoring rule. `max6` was tested
and rejected: no measurable ranking gain, identical recall, and slightly lower
precision/F1; the simpler rule is easier to explain to moderators.

**Owner.** B, Week 4. Status: decided by B, pending A/C acknowledgement.

---

## D5 — Threshold validation (playbook issue #6)

**Problem.** If someone sets `allow >= review` in `.env`, `decide()` silently
returns the wrong action.

**Proposal.** `decide()` raises `ValueError` unless `0 <= allow_t < review_t <= 1`
and `0 <= score <= 1` (already implemented in `app/policy.py`).
**A: mirror the same check as a Pydantic `Settings` validator.**

---

## D6 — Operating thresholds: ALLOW / REVIEW (playbook Week 4)

**Problem.** The Week 3 baseline used `allow=0.40`, `review=0.80`. That let
**19 of 293** toxic val rows (6.48%) through as ALLOW and blocked aggressively
at 0.80. Week 4 must pick an operating point that limits silent misses and keeps
the human-review queue manageable.

**Method.** Sweep both thresholds on the **val split only** (3,000 rows, 293
toxic, seed 42, `toxic` scoring rule). Constraints:

- auto-allow miss rate (toxic rows with `score < allow`) **≤ 5%**;
- REVIEW workload (`allow <= score <= review`) **≤ 10%** of traffic;
- among feasible points, prefer higher BLOCK precision, then higher F1.

`test.csv` stays untouched until these thresholds are committed; it is then
scored exactly once for the final numbers.

**Result (7 Dec 2026, val).**

| allow / review | ALLOW | REVIEW | BLOCK | auto-allow miss | REVIEW workload | BLOCK precision | Binary P / R / F1 |
|---|---:|---:|---:|---:|---:|---:|---|
| 0.40 / 0.80 (baseline) | 2,468 | 194 | 338 | 19/293 = 6.48% | 6.47% | 0.695 | 0.515 / 0.935 / 0.664 |
| 0.25 / 0.80 | 2,407 | 255 | 338 | 13/293 = 4.44% | 8.50% | 0.695 | 0.472 / 0.956 / 0.632 |
| **0.25 / 0.85 (chosen)** | **2,407** | **296** | **297** | **13/293 = 4.44%** | **9.87%** | **0.724** | **0.472 / 0.956 / 0.632** |
| 0.25 / 0.90 | 2,407 | 335 | 258 | 13/293 = 4.44% | 11.17% ✗ | 0.767 | 0.472 / 0.956 / 0.632 |
| 0.20 / 0.85 | 2,381 | 322 | 297 | 10/293 = 3.41% | 10.73% ✗ | 0.724 | 0.457 / 0.966 / 0.621 |

**Decision.** Use **`ALLOW = 0.25`, `REVIEW = 0.85`** as the production defaults
(`app/config.py`, `.env.example`, `scripts/evaluate.py`).

- Misses drop from 19 to **13** toxic rows (6.48% → **4.44%**), meeting the 5% cap.
- REVIEW workload rises from 6.47% to **9.87%**, still under the 10% cap.
- BLOCK precision improves from 0.695 to **0.724** (raising `review` 0.80 → 0.85).
- Binary F1 falls (0.664 → 0.632) because `allow` is the binary threshold, so
  lowering it trades precision for recall. That is the intended safety trade:
  we optimize for not silently allowing toxic content, not for headline F1.
- `0.20/0.85` and `0.25/0.90` were rejected for exceeding the 10% review cap.

**Owner.** B, Week 4. Status: decided by B, pending A/C acknowledgement.

---

## Decision status

| ID | Proposal | Status | Agreed by | Date |
|----|----------|--------|-----------|------|
| D1 | Use official test_labels pool | Proposed | — | — |
| D2 | 3k/3k split + score caching + CIs | Proposed | — | — |
| D3 | label informational, action from policy | Proposed | — | — |
| D4 | Keep `toxic` (max6 tested, no gain) | Decided by B | B | 2026-12-07 |
| D5 | Threshold validation in policy + Settings | Proposed | — | — |
| D6 | Operating thresholds `allow=0.25`, `review=0.85` | Decided by B | B | 2026-12-07 |
