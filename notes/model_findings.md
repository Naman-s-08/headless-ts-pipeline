# Model findings (Person B)

Evidence from running `unitary/toxic-bert` by hand in Google Colab on 18 Nov 2026,
before writing production code (playbook rule: run the model first). Additional
timing/offline/token measurements were taken on 27 Nov 2026 after the baseline run.

## Setup

- Model: `unitary/toxic-bert`
- Download: `model.safetensors` 438 MB (Hugging Face Hub)
- Warning seen: unauthenticated HF requests (harmless; only affects rate limits)
- Device: Colab default (CPU unless a GPU runtime is selected)
- `top_k=None`, `truncation=True`, `max_length=512`

Measured on Colab CPU with the pinned revision (`results/evidence.json`):

- Model load (cached weights, includes warm-up call): **2.3 s**. The very first
  download of `model.safetensors` took ~2 s for 438 MB on Colab's network.
- Inference on 100 val rows, `batch_size=16`, `max_length=512`: **88.98 s**
  (~**890 ms/row**, ~**12.7 s per batch of 16**). This is why the 3,000-row
  baseline takes ~10-15 min on CPU; a T4 GPU is recommended for full runs.

## Output format

- Six independent probabilities with labels:
  `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`
- Scores are sigmoid outputs; they **do not sum to 1** (multi-label, not multi-class).
- Single string vs list input have different nesting; `predict_batch()` normalises both.
- We read the `toxic` score **by label name**, not by position.

For `you are an idiot` (single `top_k=None` call, pinned revision):

| Label | Score |
|---|---:|
| toxic | 0.986101 |
| insult | 0.959979 |
| obscene | 0.756419 |
| severe_toxic | 0.045554 |
| identity_hate | 0.014150 |
| threat | 0.001331 |
| **Sum** | **2.763533** |

The sum is ~2.76, not 1 — direct evidence that these are independent multi-label
probabilities. `insult` and `obscene` are also high, which supports testing the
max-of-6 scoring rule in D4.

## Smoke results

| Text | toxic score | label | action (0.40 / 0.80) |
|---|---:|---|---|
| `you are an idiot` | 0.986 | toxic | BLOCK |
| `have a nice day` | 0.003 | non_toxic | ALLOW |
| `I will kill this bug` | 0.919 | toxic | BLOCK |
| `` (empty string) | 0.002 | non_toxic | ALLOW |
| `HELLO    WORLD 😂` | 0.001 | non_toxic | ALLOW |
| `tu bahut bekaar hai` | 0.055 | non_toxic | ALLOW |

## Findings / limitations

1. **False positive:** `I will kill this bug` scores 0.919 and would be BLOCKed.
   The model reads "kill" literally and misses the benign software idiom.
   -> Use in error analysis (20 FP) and the limitations section.
2. **Code-mixed text:** Hinglish `tu bahut bekaar hai` scores only 0.055 and is
   ALLOWed. Confirms the model is English-only.
   -> Measured evidence for the Hinglish limitation; multilingual model is future work.
3. Clear toxic/polite separation is strong (0.986 vs 0.003), so the model is
   usable as a baseline despite the limitations above.

## Policy boundary check

`decide(score, allow_t=0.40, review_t=0.80)` produced:

```
decide(0.00) -> ALLOW
decide(0.39) -> ALLOW
decide(0.40) -> REVIEW   # lower boundary inclusive
decide(0.80) -> REVIEW   # upper boundary inclusive
decide(0.81) -> BLOCK
decide(1.00) -> BLOCK
```

## Week 3 baseline — val set

Source: `data/processed/val.csv` — 3,000 rows, toxic 9.77%, seed 42.
Split verified reproducible (identical SHA256 hashes on two runs).
Scored in Colab with:

```
!PYTHONPATH=. python scripts/evaluate.py score --input data/processed/val.csv --scores results/val_scores.csv
!PYTHONPATH=. python scripts/evaluate.py evaluate --scores results/val_scores.csv --allow 0.40 --review 0.80
```

| Metric | Value |
|---|---|
| Precision (toxic) | 0.5150 |
| Recall (toxic) | 0.9352 |
| F1 (toxic) | 0.6642 |
| Macro F1 | 0.8054 |
| Weighted F1 | 0.9189 |
| Accuracy | 0.9077 |
| PR-AUC (average precision) | 0.8108 |
| ROC-AUC | 0.9730 |
| ALLOW count | 2,468 (82.27%) |
| REVIEW count | 194 (6.47%) |
| BLOCK count | 338 (11.27%) |
| REVIEW fraction (human workload) | 6.47% |
| Confusion matrix (TN, FP, FN, TP) | 2,449 / 258 / 19 / 274 |

Artifacts: `results/metrics.json`, `results/confusion_matrix.png`, `results/pr_curve.png`
(downloaded from Colab; `metrics.json` used for this write-up).

### Interpretation

- PR-AUC 0.8108 is ~8.3x the 0.0977 random baseline — ranking works well.
- At the 0.40 operating threshold recall is high (0.9352) but precision is only
  0.5150: 258 false positives vs 274 true positives. The `I will kill this bug`
  idiom above is a likely contributor. Week 4 should compare raising the BLOCK
  threshold with moving the 0.40-0.80 band into REVIEW instead of auto-BLOCK.
- Only 19 toxic comments were missed (FN), so recall is not the weak point here.
- REVIEW workload is 6.47% of 3,000 = 194 comments — a realistic human queue.

### Run metadata (from `results/metrics.json`)

- `model_id`: `unitary/toxic-bert`; `revision` in this run: not pinned (`null`),
  but the weights were unchanged since 2024-03-13. We now pin that exact commit
  (`4d6c22e74ba2fdd26bc4f7238f50766b045a0d94`) in `app/model.py`, so future runs
  record and load the same revision.
- Thresholds: allow 0.40 / review 0.80; seed 42; 3,000 rows.
- Colab git commit: `55cf9e511bda235c8bb0b7c651f08c3152aef1e2` (develop at run time).
- Python 3.13.18; torch 2.14.1+cpu; transformers 5.22.1; pandas 2.2.3;
  scikit-learn 1.6.1; matplotlib 3.10.0.
- Token-length audit of all 3,000 val rows: **68 rows (2.27%) exceed 512 tokens**,
  longest is 2,351 tokens. The 588-token comment seen in the scoring log is one
  of these; all are truncated to `max_length=512` by the wrapper.

> This is the "before" number. Week 4 tunes thresholds on val and touches test exactly once.

## D4 — `toxic` vs max-of-6 (7 Dec 2026)

Same 3,000 val rows, all six label scores cached in `results/val_scores.csv`.

| Rule | PR-AUC | ROC-AUC | Precision | Recall | F1 | Predicted toxic |
|---|---:|---:|---:|---:|---:|---:|
| `toxic` | 0.810760 | 0.973028 | 0.5150 | 0.9352 | 0.6642 | 532 |
| `max6` | 0.811106 | 0.973105 | 0.5102 | 0.9352 | 0.6602 | 537 |

- `max6` is ahead on PR-AUC by **+0.00035** (0.04% relative) and ties on recall.
- 2,000 bootstrap resamples of the PR-AUC difference: 95% CI
  **[-0.00021, +0.00103]**, which includes zero. The gain is noise.
- Precision and F1 are slightly **worse** for `max6` (more rows pushed over 0.40).

**Decision: keep `toxic`.** `max6` adds no measurable ranking value, does not
improve recall, and is harder to explain; the simpler rule stays in production.
**D4 resolved**; no change to `predict()`.

## Offline reload check

With `HF_HUB_OFFLINE=1` set in Colab, a fresh `pipeline(...)` loaded from the local
HF cache in **0.35 s** and scored a sample sentence successfully (`OK`). So after
the first download, the model works with no network access — important for the
headless/offline deployment path.

## Week 4 — threshold tuning on val (7 Dec 2026)

Val only: 3,000 rows, 293 toxic (9.77%), `toxic` scoring rule, seed 42. The
sweep is reproducible with `scripts/tune_thresholds.py`. Selection rules:

- auto-allow miss (toxic rows with `score < allow`) **≤ 5%**;
- REVIEW workload (`allow <= score <= review`) **≤ 10%**;
- among feasible points, prefer higher BLOCK precision, then F1.

| allow / review | ALLOW | REVIEW | BLOCK | auto-allow miss | REVIEW workload | BLOCK precision | Binary P / R / F1 |
|---|---:|---:|---:|---:|---:|---:|---|
| 0.40 / 0.80 (baseline) | 2,468 | 194 | 338 | 19/293 = 6.48% | 6.47% | 0.695 | 0.515 / 0.935 / 0.664 |
| 0.25 / 0.80 | 2,407 | 255 | 338 | 13/293 = 4.44% | 8.50% | 0.695 | 0.472 / 0.956 / 0.632 |
| **0.25 / 0.85 (chosen)** | **2,407** | **296** | **297** | **13/293 = 4.44%** | **9.87%** | **0.724** | **0.472 / 0.956 / 0.632** |
| 0.25 / 0.90 | 2,407 | 335 | 258 | 13/293 = 4.44% | 11.17% ✗ | 0.767 | 0.472 / 0.956 / 0.632 |
| 0.20 / 0.85 | 2,381 | 322 | 297 | 10/293 = 3.41% | 10.73% ✗ | 0.724 | 0.457 / 0.966 / 0.621 |

**Decision (D6):** `ALLOW = 0.25`, `REVIEW = 0.85`. Misses fall 6.48% → 4.44%
(19 → 13 toxic rows), review workload rises 6.47% → 9.87% but stays under the
10% cap, and BLOCK precision improves 0.695 → 0.724. Binary F1 drops because
`allow` is the binary threshold; the lower value deliberately trades precision
for recall so fewer toxic comments are auto-allowed. The 0.20/0.85 and
0.25/0.90 points were rejected for exceeding the 10% review cap.

These are now the defaults in `app/config.py`, `.env.example`, and
`scripts/evaluate.py`.

## Final test evaluation (one-time) — pending

Once D6 thresholds are committed, `test.csv` is scored **once** (hash
`6AA1FCAE8C92EDE0E5587FD337DB5FE43D5A67528EED689D89B2D18BEA054683`,
3,000 rows, seed 42). Run in Colab from the merged `develop`:

```
!PYTHONPATH=. python scripts/evaluate.py score --input data/processed/test.csv --scores results/test_scores.csv
!PYTHONPATH=. python scripts/evaluate.py evaluate --scores results/test_scores.csv --allow 0.25 --review 0.85
```

| Metric | Test value |
|---|---|
| Precision (toxic) | _pending_ |
| Recall (toxic) | _pending_ |
| F1 (toxic) | _pending_ |
| PR-AUC | _pending_ |
| ROC-AUC | _pending_ |
| ALLOW / REVIEW / BLOCK | _pending_ |
| REVIEW fraction | _pending_ |
| Confusion matrix (TN, FP, FN, TP) | _pending_ |

> Do not re-run `test.csv` after this point; the single evaluation is the
> headline "after" result.

## Next steps

- Confirm with A/C that pinning `REVISION` in `app/model.py` is acceptable.
- Confirm the D4 decision (keep `toxic`) with A/C.
- Confirm the D6 thresholds (`0.25 / 0.85`) with A/C.
- Run the one-time test evaluation above in Colab and fill the pending table.
