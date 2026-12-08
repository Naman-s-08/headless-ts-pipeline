"""
Database audit logging layer.

This is a stub that stores audit logs in memory. Later you can replace
this with Motor (MongoDB async driver) using the same method names.
"""

from datetime import datetime, timezone
from typing import Optional

from app.schemas import Action, AuditLog


class AuditRepository:
    """Stores moderation audit records and the human review queue."""

    def __init__(self) -> None:
        self.records: dict[str, AuditLog] = {}
        self._next_id = 1

    async def connect(self) -> None:
        """Placeholder for database connection."""
        pass

    async def ensure_indexes(self) -> None:
        """Placeholder for index creation."""
        pass

    async def log(self, record: AuditLog) -> str:
        """Save an audit record and return its ID."""
        record_id = str(self._next_id)
        self._next_id += 1
        record.id = record_id
        self.records[record_id] = record
        return record_id

    async def list_pending_reviews(self) -> list[AuditLog]:
        """Return REVIEW items that no human has resolved yet."""
        return [
            record
            for record in self.records.values()
            if record.action is Action.REVIEW and record.final_action is None
        ]

    async def get(self, record_id: str) -> Optional[AuditLog]:
        """Return one audit record, or None if it does not exist."""
        return self.records.get(record_id)

    async def resolve_review(
        self,
        record_id: str,
        decision: str,
        reviewer: Optional[str] = None,
    ) -> AuditLog:
        """Record a human ALLOW/BLOCK decision for a pending REVIEW item.

        Raises:
            KeyError: No record with this ID.
            ValueError: The record is not a pending REVIEW item, or the
                decision is not ALLOW/BLOCK.
        """
        record = self.records.get(record_id)
        if record is None:
            raise KeyError(f"review {record_id!r} not found")
        if record.action is not Action.REVIEW:
            raise ValueError(f"record {record_id!r} is not a REVIEW item")
        if record.final_action is not None:
            raise ValueError(f"review {record_id!r} is already resolved")
        if decision not in (Action.ALLOW.value, Action.BLOCK.value):
            raise ValueError("decision must be ALLOW or BLOCK")

        record.final_action = Action(decision)
        record.resolved_at = datetime.now(timezone.utc)
        record.reviewer = reviewer
        return record

    async def close(self) -> None:
        """Placeholder for database cleanup."""
        pass
