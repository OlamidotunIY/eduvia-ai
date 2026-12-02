import base64
import json
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from redis.asyncio import Redis

from eduvia_ai.core.config import Settings
from eduvia_ai.core.logging import get_logger

logger = get_logger("agent.checkpointer")


class StandardRedisSaver(BaseCheckpointSaver[str]):
    """LangGraph BaseCheckpointSaver using standard Redis commands (no RediSearch required)."""

    def __init__(
        self,
        *,
        redis_client: Redis,
        ttl_seconds: int = 86400,
        prefix: str = "eduvia:ai:cp",
    ) -> None:
        super().__init__()
        self._redis = redis_client
        self._ttl = ttl_seconds
        self._prefix = prefix

    def _cp_key(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> str:
        return f"{self._prefix}:data:{thread_id}:{checkpoint_ns}:{checkpoint_id}"

    def _index_key(self, thread_id: str, checkpoint_ns: str) -> str:
        return f"{self._prefix}:idx:{thread_id}:{checkpoint_ns}"

    def _writes_key(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> str:
        return f"{self._prefix}:writes:{thread_id}:{checkpoint_ns}:{checkpoint_id}"

    async def aclose(self) -> None:
        await self._redis.aclose()

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config.get("configurable") or {}
        thread_id = str(configurable.get("thread_id") or "")
        checkpoint_ns = str(configurable.get("checkpoint_ns") or "")
        checkpoint_id = configurable.get("checkpoint_id")

        if not checkpoint_id:
            latest = await self._redis.lrange(self._index_key(thread_id, checkpoint_ns), -1, -1)
            if not latest:
                return None
            checkpoint_id = str(latest[0])

        raw = await self._redis.get(self._cp_key(thread_id, checkpoint_ns, str(checkpoint_id)))
        if not raw:
            return None

        record = json.loads(raw)
        checkpoint: Checkpoint = self.serde.loads_typed(
            (record["cp_type"], base64.b64decode(record["cp_bytes"]))
        )
        metadata: CheckpointMetadata = self.serde.loads_typed(
            (record["meta_type"], base64.b64decode(record["meta_bytes"]))
        )

        raw_writes = await self._redis.lrange(
            self._writes_key(thread_id, checkpoint_ns, str(checkpoint_id)),
            0,
            -1,
        )
        pending_writes: list[tuple[str, str, Any]] = []
        for entry in raw_writes:
            item = json.loads(entry)
            val = self.serde.loads_typed((item["val_type"], base64.b64decode(item["val_bytes"])))
            pending_writes.append((str(item["task_id"]), str(item["channel"]), val))

        parent_id = record.get("parent_id")
        parent_cfg: RunnableConfig | None = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_id,
                }
            }
            if parent_id
            else None
        )
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": str(checkpoint_id),
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_cfg,
            pending_writes=pending_writes,
        )

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        _ = (filter, before)
        if not config:
            return
        configurable = config.get("configurable") or {}
        thread_id = str(configurable.get("thread_id") or "")
        checkpoint_ns = str(configurable.get("checkpoint_ns") or "")
        ids = await self._redis.lrange(self._index_key(thread_id, checkpoint_ns), 0, -1)
        count = 0
        for cp_id in reversed(ids):
            if limit is not None and count >= limit:
                break
            tup = await self.aget_tuple(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": str(cp_id),
                    }
                }
            )
            if tup is not None:
                count += 1
                yield tup

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        _ = new_versions
        configurable = config.get("configurable") or {}
        thread_id = str(configurable.get("thread_id") or "")
        checkpoint_ns = str(configurable.get("checkpoint_ns") or "")
        parent_id = configurable.get("checkpoint_id")
        cp_id = checkpoint["id"]

        cp_type, cp_bytes = self.serde.dumps_typed(checkpoint)
        meta_type, meta_bytes = self.serde.dumps_typed(metadata)
        record = json.dumps(
            {
                "cp_type": cp_type,
                "cp_bytes": base64.b64encode(cp_bytes).decode("ascii"),
                "meta_type": meta_type,
                "meta_bytes": base64.b64encode(meta_bytes).decode("ascii"),
                "parent_id": parent_id,
            }
        )
        key = self._cp_key(thread_id, checkpoint_ns, cp_id)
        idx_key = self._index_key(thread_id, checkpoint_ns)
        pipe = self._redis.pipeline()
        pipe.set(key, record, ex=self._ttl)
        pipe.rpush(idx_key, cp_id)
        pipe.expire(idx_key, self._ttl)
        await pipe.execute()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": cp_id,
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        _ = task_path
        configurable = config.get("configurable") or {}
        thread_id = str(configurable.get("thread_id") or "")
        checkpoint_ns = str(configurable.get("checkpoint_ns") or "")
        checkpoint_id = str(configurable.get("checkpoint_id") or "")
        w_key = self._writes_key(thread_id, checkpoint_ns, checkpoint_id)

        pipe = self._redis.pipeline()
        for channel, value in writes:
            val_type, val_bytes = self.serde.dumps_typed(value)
            entry = json.dumps(
                {
                    "task_id": task_id,
                    "channel": channel,
                    "val_type": val_type,
                    "val_bytes": base64.b64encode(val_bytes).decode("ascii"),
                }
            )
            pipe.rpush(w_key, entry)
        pipe.expire(w_key, self._ttl)
        await pipe.execute()

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        raise NotImplementedError("Use async LangGraph methods (ainvoke/astream) with Redis.")

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        raise NotImplementedError("Use async LangGraph methods (ainvoke/astream) with Redis.")

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        raise NotImplementedError("Use async LangGraph methods (ainvoke/astream) with Redis.")

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        raise NotImplementedError("Use async LangGraph methods (ainvoke/astream) with Redis.")


async def create_redis_checkpointer(settings: Settings) -> StandardRedisSaver:
    """Create and verify the required Redis-backed LangGraph checkpointer."""
    client: Redis = Redis.from_url(settings.redis_url, decode_responses=True)
    await client.ping()
    ttl_seconds = settings.redis_checkpoint_ttl_minutes * 60
    logger.info("redis_checkpointer_ready", ttl_seconds=ttl_seconds)
    return StandardRedisSaver(redis_client=client, ttl_seconds=ttl_seconds)
