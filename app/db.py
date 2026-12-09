"""
Database audit logging layer using Motor (async MongoDB driver).

Stores every moderation decision as an audit log document in MongoDB.
Falls back gracefully if MongoDB is unavailable so the API keeps running.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from app.config import get_settings
from app.schemas import AuditLog

log = logging.getLogger(__name__)


class AuditRepository:
    """Stores moderation audit records in MongoDB using Motor."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._client: Optional[object] = None
        self._collection: Optional[object] = None
        self._connected: bool = False

    async def connect(self) -> None:
        """Connect to MongoDB. Falls back gracefully if unavailable."""
        try:
            from motor.motor_asyncio import AsyncIOMotorClient

            self._client = AsyncIOMotorClient(
                self.settings.mongo_uri,
                serverSelectionTimeoutMS=2000,  # 2 second timeout
            )
            # Force a connection check
            await self._client.admin.command("ping")

            db = self._client[self.settings.mongo_db_name]
            self._collection = db[self.settings.mongo_collection]
            self._connected = True
            log.info("Connected to MongoDB: %s/%s", self.settings.mongo_db_name, self.settings.mongo_collection)

        except Exception as exc:
            self._connected = False
            log.error("MongoDB connection FAILED: %s", exc)
            log.error("Check that MongoDB is running and MONGO_URI is correct: %s", self.settings.mongo_uri)

    async def ensure_indexes(self) -> None:
        """Create indexes on timestamp_utc and action for fast queries."""
        if not self._connected or self._collection is None:
            return
        try:
            await self._collection.create_index("timestamp_utc")
            await self._collection.create_index("action")
            log.info("MongoDB indexes ensured on timestamp_utc and action")
        except Exception as exc:
            log.warning("Failed to create indexes: %s", exc)

    async def log(self, record: AuditLog) -> str:
        """Save an audit record to MongoDB and return its inserted ID.

        Falls back to an in-memory counter if MongoDB is unavailable.
        """
        document = record.model_dump()

        if self._connected and self._collection is not None:
            try:
                result = await self._collection.insert_one(document)
                return str(result.inserted_id)
            except Exception as exc:
                log.warning("MongoDB insert failed (%s). Falling back to in-memory.", exc)

        # Fallback: return a pseudo-ID
        return "offline-" + str(hash(record.timestamp_utc.isoformat()))

    async def close(self) -> None:
        """Close the MongoDB connection."""
        if self._client is not None:
            try:
                self._client.close()
            except Exception as exc:
                log.warning("Error closing MongoDB connection: %s", exc)
            self._client = None
            self._collection = None
            self._connected = False
