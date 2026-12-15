"""Persistent LangGraph checkpointing backed by PostgreSQL or SQLAlchemy."""

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from datetime import datetime, timezone
import threading
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool
from sqlalchemy import delete, desc, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.logging import get_logger
from app.models.memory import AgentCheckpointRecord, AgentCheckpointWriteRecord

logger = get_logger(__name__)


def make_thread_id(user_id: str, conversation_id: str) -> str:
    """Build a deterministic checkpoint thread identifier isolated per user and conversation."""
    clean_user = str(user_id).strip()
    clean_conv = str(conversation_id).strip()
    if not clean_user or not clean_conv:
        raise ValueError("Both user_id and conversation_id are required for thread_id.")
    return f"user:{clean_user}:conv:{clean_conv}"


def _to_psycopg_dsn(database_url: str) -> str:
    """Normalize SQLAlchemy PostgreSQL URLs to libpq/psycopg DSNs."""
    dsn = database_url.strip()
    if dsn.startswith("postgresql+psycopg://"):
        return "postgresql://" + dsn[len("postgresql+psycopg://") :]
    if dsn.startswith("postgresql+psycopg2://"):
        return "postgresql://" + dsn[len("postgresql+psycopg2://") :]
    return dsn


class ThreadSafePostgresSaver(PostgresSaver):
    """PostgresSaver with asyncio.to_thread async methods safe on Windows ProactorEventLoop."""

    def __init__(self, pool: ConnectionPool) -> None:
        super().__init__(conn=pool)
        self._pool = pool

    def close(self) -> None:
        """Close the underlying psycopg connection pool."""
        try:
            self._pool.close()
        except Exception:
            logger.exception("Error while closing PostgreSQL checkpoint pool")

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


class SQLAlchemyCheckpointSaver(BaseCheckpointSaver[int]):
    """Persistent LangGraph checkpoint saver using SQLAlchemy ORM tables (for SQLite/testing)."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        super().__init__()
        self._session_factory = session_factory
        self._lock = threading.RLock()

    def _build_tuple(
        self,
        session: Session,
        record: AgentCheckpointRecord,
    ) -> CheckpointTuple:
        checkpoint_data: Checkpoint = self.serde.loads_typed(
            (record.checkpoint_type, record.checkpoint_blob)
        )
        metadata_data: CheckpointMetadata = self.serde.loads_typed(
            (record.metadata_type, record.metadata_blob)
        )
        write_rows = session.scalars(
            select(AgentCheckpointWriteRecord)
            .where(
                AgentCheckpointWriteRecord.thread_id == record.thread_id,
                AgentCheckpointWriteRecord.checkpoint_ns == record.checkpoint_ns,
                AgentCheckpointWriteRecord.checkpoint_id == record.checkpoint_id,
            )
            .order_by(AgentCheckpointWriteRecord.task_id, AgentCheckpointWriteRecord.idx)
        ).all()

        pending_writes = [
            (
                w.task_id,
                w.channel,
                self.serde.loads_typed((w.value_type, w.value_blob)),
            )
            for w in write_rows
        ]
        parent_config: RunnableConfig | None = (
            {
                "configurable": {
                    "thread_id": record.thread_id,
                    "checkpoint_ns": record.checkpoint_ns,
                    "checkpoint_id": record.parent_checkpoint_id,
                }
            }
            if record.parent_checkpoint_id
            else None
        )
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": record.thread_id,
                    "checkpoint_ns": record.checkpoint_ns,
                    "checkpoint_id": record.checkpoint_id,
                }
            },
            checkpoint=checkpoint_data,
            metadata=metadata_data,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config.get("configurable", {})
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)

        with self._lock, self._session_factory() as session:
            stmt = select(AgentCheckpointRecord).where(
                AgentCheckpointRecord.thread_id == thread_id,
                AgentCheckpointRecord.checkpoint_ns == checkpoint_ns,
            )
            if checkpoint_id:
                stmt = stmt.where(AgentCheckpointRecord.checkpoint_id == checkpoint_id)
            else:
                stmt = stmt.order_by(desc(AgentCheckpointRecord.checkpoint_id)).limit(1)

            record = session.scalar(stmt)
            if record is None:
                return None
            return self._build_tuple(session, record)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        with self._lock, self._session_factory() as session:
            stmt = select(AgentCheckpointRecord)
            if config is not None:
                configurable = config.get("configurable", {})
                if "thread_id" in configurable:
                    stmt = stmt.where(
                        AgentCheckpointRecord.thread_id == str(configurable["thread_id"])
                    )
                if "checkpoint_ns" in configurable:
                    stmt = stmt.where(
                        AgentCheckpointRecord.checkpoint_ns
                        == str(configurable["checkpoint_ns"])
                    )
            if before is not None:
                before_id = get_checkpoint_id(before)
                if before_id:
                    stmt = stmt.where(AgentCheckpointRecord.checkpoint_id < before_id)

            stmt = stmt.order_by(desc(AgentCheckpointRecord.checkpoint_id))
            records = session.scalars(stmt).all()

            results: list[CheckpointTuple] = []
            for record in records:
                item = self._build_tuple(session, record)
                if filter and any(item.metadata.get(k) != v for k, v in filter.items()):
                    continue
                results.append(item)
                if limit is not None and len(results) >= limit:
                    break

        for item in results:
            yield item

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        del new_versions
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        parent_checkpoint_id = configurable.get("checkpoint_id")

        ckpt_type, ckpt_blob = self.serde.dumps_typed(checkpoint)
        meta_payload = get_checkpoint_metadata(config, metadata)
        meta_type, meta_blob = self.serde.dumps_typed(meta_payload)
        checkpoint_id = str(checkpoint["id"])

        with self._lock, self._session_factory() as session:
            existing = session.get(
                AgentCheckpointRecord,
                (thread_id, checkpoint_ns, checkpoint_id),
            )
            if existing is None:
                session.add(
                    AgentCheckpointRecord(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        checkpoint_id=checkpoint_id,
                        parent_checkpoint_id=(
                            str(parent_checkpoint_id) if parent_checkpoint_id else None
                        ),
                        checkpoint_type=ckpt_type,
                        checkpoint_blob=ckpt_blob,
                        metadata_type=meta_type,
                        metadata_blob=meta_blob,
                        created_at=datetime.now(timezone.utc),
                    )
                )
            else:
                existing.checkpoint_type = ckpt_type
                existing.checkpoint_blob = ckpt_blob
                existing.metadata_type = meta_type
                existing.metadata_blob = meta_blob
            session.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = str(configurable["checkpoint_id"])

        with self._lock, self._session_factory() as session:
            for idx, (channel, value) in enumerate(writes):
                mapped_idx = WRITES_IDX_MAP.get(channel, idx)
                existing = session.get(
                    AgentCheckpointWriteRecord,
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, mapped_idx),
                )
                if mapped_idx >= 0 and existing is not None:
                    continue
                val_type, val_blob = self.serde.dumps_typed(value)
                if existing is not None:
                    existing.channel = channel
                    existing.value_type = val_type
                    existing.value_blob = val_blob
                    existing.task_path = task_path
                else:
                    session.add(
                        AgentCheckpointWriteRecord(
                            thread_id=thread_id,
                            checkpoint_ns=checkpoint_ns,
                            checkpoint_id=checkpoint_id,
                            task_id=task_id,
                            idx=mapped_idx,
                            channel=channel,
                            value_type=val_type,
                            value_blob=val_blob,
                            task_path=task_path,
                        )
                    )
            session.commit()

    def delete_thread(self, thread_id: str) -> None:
        with self._lock, self._session_factory() as session:
            session.execute(
                delete(AgentCheckpointWriteRecord).where(
                    AgentCheckpointWriteRecord.thread_id == thread_id
                )
            )
            session.execute(
                delete(AgentCheckpointRecord).where(
                    AgentCheckpointRecord.thread_id == thread_id
                )
            )
            session.commit()

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


def create_checkpointer(
    settings: Settings,
    session_factory: sessionmaker[Session] | None,
) -> tuple[BaseCheckpointSaver[Any] | None, Callable[[], None]]:
    """Create the configured persistent LangGraph checkpointer and its cleanup callback."""
    if settings.DATABASE_URL is None or session_factory is None:
        return None, lambda: None

    db_url = settings.DATABASE_URL.get_secret_value()
    if db_url.startswith("postgresql"):
        pool = ConnectionPool(
            conninfo=_to_psycopg_dsn(db_url),
            min_size=settings.CHECKPOINT_DB_POOL_MIN_SIZE,
            max_size=settings.CHECKPOINT_DB_POOL_MAX_SIZE,
            timeout=settings.DB_POOL_TIMEOUT_SECONDS,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
        saver = ThreadSafePostgresSaver(pool)
        saver.setup()
        logger.info("Initialized PostgreSQL LangGraph checkpointer")
        return saver, saver.close

    saver = SQLAlchemyCheckpointSaver(session_factory)
    logger.info("Initialized SQLAlchemy LangGraph checkpointer")
    return saver, lambda: None
