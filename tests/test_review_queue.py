"""Tests for the human review queue (in-memory repository)."""

import asyncio
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.db import AuditRepository
from app.schemas import Action, AuditLog, ReviewDecisionRequest


def _record(action: Action) -> AuditLog:
    return AuditLog(
        text="some comment",
        cleaned_text="some comment",
        label="toxic",
        score=0.6,
        action=action,
        timestamp_utc=datetime.now(timezone.utc),
        model_id="unitary/toxic-bert",
        processing_time_ms=1.0,
    )


def test_log_assigns_ids_and_only_reviews_are_pending() -> None:
    repo = AuditRepository()

    async def run():
        ids = [
            await repo.log(_record(Action.ALLOW)),
            await repo.log(_record(Action.REVIEW)),
            await repo.log(_record(Action.BLOCK)),
        ]
        return ids, await repo.list_pending_reviews()

    ids, pending = asyncio.run(run())
    assert ids == ["1", "2", "3"]
    assert [record.id for record in pending] == ["2"]
    assert pending[0].action is Action.REVIEW


def test_resolve_review_records_human_decision() -> None:
    repo = AuditRepository()

    async def run():
        review_id = await repo.log(_record(Action.REVIEW))
        resolved = await repo.resolve_review(review_id, "BLOCK", reviewer="moderator")
        return resolved, await repo.list_pending_reviews()

    resolved, pending = asyncio.run(run())
    assert resolved.final_action is Action.BLOCK
    assert resolved.reviewer == "moderator"
    assert resolved.resolved_at is not None
    assert pending == []


def test_resolve_review_rejects_unknown_id() -> None:
    repo = AuditRepository()
    with pytest.raises(KeyError):
        asyncio.run(repo.resolve_review("999", "ALLOW"))


def test_resolve_review_rejects_non_review_and_already_resolved() -> None:
    repo = AuditRepository()

    async def resolve_non_review():
        record_id = await repo.log(_record(Action.ALLOW))
        await repo.resolve_review(record_id, "BLOCK")

    async def resolve_twice():
        record_id = await repo.log(_record(Action.REVIEW))
        await repo.resolve_review(record_id, "ALLOW")
        await repo.resolve_review(record_id, "BLOCK")

    with pytest.raises(ValueError):
        asyncio.run(resolve_non_review())
    with pytest.raises(ValueError):
        asyncio.run(resolve_twice())


def test_resolve_review_rejects_invalid_decision() -> None:
    repo = AuditRepository()

    async def run():
        record_id = await repo.log(_record(Action.REVIEW))
        await repo.resolve_review(record_id, "MAYBE")

    with pytest.raises(ValueError):
        asyncio.run(run())


def test_decision_request_accepts_only_allow_or_block() -> None:
    assert ReviewDecisionRequest(decision="ALLOW").decision == "ALLOW"
    assert ReviewDecisionRequest(decision="BLOCK", reviewer="r").reviewer == "r"
    with pytest.raises(ValidationError):
        ReviewDecisionRequest(decision="REVIEW")
