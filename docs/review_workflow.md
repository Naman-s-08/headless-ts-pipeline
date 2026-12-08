# Human review workflow

The model auto-decides `ALLOW` and `BLOCK`. Comments whose score falls in the
middle band stay as `REVIEW` until a human resolves them.

```
score < 0.25          -> ALLOW   (automatic)
0.25 <= score <= 0.85 -> REVIEW  (waiting for a human)
score > 0.85          -> BLOCK   (automatic)
```

## Data model

Every moderation result is stored as an `AuditLog`. It keeps the model's
original routing in `action`, and adds three fields for the human outcome:

| Field | Meaning |
|---|---|
| `id` | audit record ID |
| `action` | `ALLOW` / `REVIEW` / `BLOCK` from the policy |
| `final_action` | human decision: `ALLOW` or `BLOCK` (set after review) |
| `resolved_at` | when the human resolved it |
| `reviewer` | who resolved it |

`action` is never overwritten, so the audit trail keeps both the model's
decision and the human's decision.

## Endpoints

### List the queue

```http
GET /review-queue
```

Returns pending `REVIEW` records (unresolved only) in insertion order:

```json
[
  {
    "id": "2",
    "text": "this is kind of stupid",
    "cleaned_text": "this is kind of stupid",
    "label": "toxic",
    "score": 0.61,
    "action": "REVIEW",
    "timestamp_utc": "2026-12-08T10:15:00Z",
    "model_id": "unitary/toxic-bert",
    "processing_time_ms": 912.4,
    "client_ip": "127.0.0.1",
    "final_action": null,
    "resolved_at": null,
    "reviewer": null
  }
]
```

### Resolve one item

```http
POST /reviews/{id}/decision
Content-Type: application/json

{"decision": "BLOCK", "reviewer": "alice"}
```

`decision` must be `ALLOW` or `BLOCK`; `REVIEW` is rejected with a 422.

Response: the updated audit record, now with `final_action`, `resolved_at` and
`reviewer` filled in.

Errors:

| Status | When |
|---|---|
| `404` | no audit record with that ID |
| `409` | record is not a `REVIEW` item, or it is already resolved |
| `503` | the audit repository is unavailable |

## Interactive CLI

With the API running (`uvicorn app.main:app --reload`):

```bash
python scripts/review_cli.py --reviewer alice
```

It prints each pending comment and prompts:

```
[a]llow / [b]lock / [s]kip / [q]uit >
```

## Notes and limitations

- Storage is in memory today. Restarting the API clears the queue; swapping
  `AuditRepository` for MongoDB keeps the same method names.
- There is no authentication yet. In a real deployment these endpoints must be
  restricted to moderators.
- A UI can call the same two endpoints; the CLI is a minimal stand-in.
