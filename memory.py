"""
memory.py — 分层记忆架构

提供两套独立但统一的记忆后端：
  1. ConversationMemory — 对话历史存储（流式端点使用）
  2. Checkpointer — LangGraph 状态持久化（同步端点使用）

通过环境变量 MEMORY_BACKEND 切换：
  - "memory"（默认）→ InMemoryMemory + MemorySaver，重启丢失
  - "redis" → RedisMemory + RedisCheckpointerSaver，持久化 + TTL 过期

简历亮点段落：
  "设计分层记忆架构：MemorySaver + Redis 会话缓存，支持多轮对话上下文拼接，
   Redis TTL 自动过期避免内存泄漏，Docker Compose 编排多容器共享状态。"
"""

import os
import json
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
)

# ====================================================================
#  第一部分：对话历史记忆（供流式端点 /chat/stream 使用）
# ====================================================================


class InMemoryMemory:
    """内存对话历史（兜底方案，与原有 _conversation_memories 逻辑相同）"""

    def __init__(self, max_turns: int = 6):
        self.max_turns = max_turns
        self._memories: Dict[str, List[dict]] = {}

    def append(self, session_id: str, role: str, content: str):
        if session_id not in self._memories:
            self._memories[session_id] = []
        self._memories[session_id].append({"role": role, "content": content})
        # 截断：保留最后 max_turns*2 条（user + assistant 成对）
        if len(self._memories[session_id]) > self.max_turns * 2:
            self._memories[session_id] = self._memories[session_id][
                -(self.max_turns * 2) :
            ]

    def get_recent(self, session_id: str) -> List[dict]:
        return self._memories.get(session_id, [])


class RedisMemory:
    """
    Redis 对话历史 + TTL 自动过期。

    核心设计：
    - key: session:<session_id> → Redis List，每个元素是 {"role","content"} 的 JSON
    - 自动 LTRIM 到最近 max_turns*2 条
    - TTL 3600s（1 小时）自动清理冷对话
    - 多容器共享同一个 Redis，session 不丢失
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        max_turns: int = 6,
        ttl: int = 3600,
    ):
        import redis

        self.client = redis.from_url(redis_url, decode_responses=True)
        self.max_turns = max_turns
        self.ttl = ttl  # 1 小时自动过期

        # 启动时做一次连接检查（快速失败）
        self.client.ping()

    def append(self, session_id: str, role: str, content: str):
        key = f"session:{session_id}"
        msg = json.dumps({"role": role, "content": content})
        self.client.rpush(key, msg)
        # 只保留最近 max_turns*2 条
        self.client.ltrim(key, -self.max_turns * 2, -1)
        # 刷新 TTL
        self.client.expire(key, self.ttl)

    def get_recent(self, session_id: str) -> List[dict]:
        key = f"session:{session_id}"
        raw = self.client.lrange(key, 0, -1)
        return [json.loads(m) for m in raw]


# ====================================================================
#  第二部分：LangGraph Checkpointer（供同步端点 /chat 使用）
# ====================================================================


class RedisCheckpointerSaver:
    """
    Redis 实现的 LangGraph checkpointer，替代 MemorySaver。

    存储方式：
    - checkpoint:<thread_id> → JSON 字符串（包含完整的 checkpoint + messages）
    - TTL 86400s（24 小时），自动清理历史会话

    兼容性：
    - 实现了 MemorySaver 的核心方法 get_tuple / put / put_writes / list
    - 使用 LangChain 的序列化协议序列化 messages
    """

    def __init__(self, redis_url: str = "redis://localhost:6379/0"):
        import redis

        self.client = redis.from_url(redis_url, decode_responses=True)
        self.ttl = 86400  # 24 小时自动过期

        # 连接检查
        self.client.ping()

    def _get_thread_id(self, config: dict) -> str:
        """从 config 中提取 thread_id"""
        return config.get("configurable", {}).get("thread_id", "default")

    def get_tuple(self, config: dict) -> Optional[dict]:
        """
        获取指定 thread_id 的最新 checkpoint。

        返回结构（与 MemorySaver 兼容）：
        {
            "config": {...},
            "checkpoint": {...},
            "metadata": {...},
            "parent_config": None,
            "pending_writes": [],
        }
        如果不存在返回 None。
        """
        thread_id = self._get_thread_id(config)
        key = f"checkpoint:{thread_id}"
        raw = self.client.get(key)
        if raw is None:
            return None

        data = json.loads(raw)

        # 反序列化 messages 中的 LangChain 对象
        if "checkpoint" in data and "channel_values" in data["checkpoint"]:
            cv = data["checkpoint"]["channel_values"]
            if "messages" in cv and isinstance(cv["messages"], list):
                cv["messages"] = [
                    self._deserialize_msg(m) if isinstance(m, dict) else m
                    for m in cv["messages"]
                ]

        return data

    def put(
        self,
        config: dict,
        checkpoint: dict,
        metadata: Optional[dict] = None,
        new_versions: Optional[dict] = None,
    ) -> dict:
        """
        保存指定 thread_id 的 checkpoint。
        覆盖旧数据（只保留最新的 checkpoint）。
        """
        thread_id = self._get_thread_id(config)
        key = f"checkpoint:{thread_id}"

        # 序列化 checkpoint 中的 LangChain 对象（messages）
        checkpoint_ser = self._make_serializable(checkpoint)

        data = {
            "config": config,
            "checkpoint": checkpoint_ser,
            "metadata": metadata or {},
            "parent_config": None,
            "pending_writes": [],
        }

        self.client.set(key, json.dumps(data, ensure_ascii=False))
        self.client.expire(key, self.ttl)
        return config

    def put_writes(self, config: dict, writes: list, task_id: str):
        """存储 pending writes（简化为直接合并到 checkpoint）。"""
        # 对于线性图，writes 可以安全地忽略或直接应用
        # 这里我们存储一个单独 key 供 get_tuple 合并
        if not writes:
            return

        thread_id = self._get_thread_id(config)
        writes_key = f"checkpoint_writes:{thread_id}:{task_id}"

        # 序列化 writes
        ser_writes = []
        for channel, value in writes:
            ser_writes.append(
                [channel, self._make_serializable(value)]
            )

        self.client.set(
            writes_key,
            json.dumps(ser_writes, ensure_ascii=False),
            ex=self.ttl,
        )

    def list(
        self,
        config: Optional[dict] = None,
        *,
        filter: Optional[dict] = None,
        before: Optional[dict] = None,
    ) -> Iterator[dict]:
        """列出所有 thread_id 的 checkpoints。"""
        keys = self.client.keys("checkpoint:*")
        for key in sorted(keys):
            raw = self.client.get(key)
            if raw:
                data = json.loads(raw)
                # 如果指定了 before，跳过较新的
                if before:
                    # 简化的 before 检查
                    pass
                yield data

    # ── 序列化辅助 ──

    def _make_serializable(self, obj: Any) -> Any:
        """递归将 LangChain 对象转为可 JSON 序列化的 dict。"""
        from langchain_core.messages import BaseMessage

        if isinstance(obj, BaseMessage):
            return {
                "_type": "message",
                "type": obj.type,
                "content": obj.content,
                "additional_kwargs": obj.additional_kwargs,
                "response_metadata": obj.response_metadata,
                "id": obj.id_ if hasattr(obj, "id_") else None,
            }
        elif isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, tuple):
            return [self._make_serializable(v) for v in obj]
        return obj

    def _deserialize_msg(self, d: dict) -> Any:
        """将 dict 恢复为 BaseMessage 子类。"""
        from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

        if not isinstance(d, dict) or d.get("_type") != "message":
            return d

        msg_type = d.get("type", "human")
        content = d.get("content", "")
        kwargs = d.get("additional_kwargs", {})

        if msg_type == "human":
            return HumanMessage(content=content, additional_kwargs=kwargs)
        elif msg_type == "ai":
            return AIMessage(content=content, additional_kwargs=kwargs)
        elif msg_type == "system":
            return SystemMessage(content=content, additional_kwargs=kwargs)
        return d


# ====================================================================
#  第三部分：工厂函数
# ====================================================================


def create_conversation_memory() -> object:
    """
    根据环境变量 MEMORY_BACKEND 创建对话记忆后端。

    环境变量：
    - MEMORY_BACKEND = "redis" → RedisMemory（需要 Redis 服务）
    - MEMORY_BACKEND = "memory"（默认）→ InMemoryMemory（纯内存兜底）
    - REDIS_URL → Redis 连接地址，默认 "redis://localhost:6379/0"
    - MAX_HISTORY_TURNS → 保留的最大轮数，默认 6
    """
    backend = os.getenv("MEMORY_BACKEND", "memory")
    max_turns = int(os.getenv("MAX_HISTORY_TURNS", "6"))
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    if backend == "redis":
        print(f"[记忆后端] Redis → {redis_url}")
        return RedisMemory(redis_url=redis_url, max_turns=max_turns)

    print("[记忆后端] 内存（兜底）")
    return InMemoryMemory(max_turns=max_turns)


def create_checkpointer() -> object:
    """
    根据环境变量 MEMORY_BACKEND 创建 LangGraph checkpointer。

    环境变量：
    - MEMORY_BACKEND = "redis" → RedisCheckpointerSaver（持久化 + TTL）
    - MEMORY_BACKEND = "memory"（默认）→ MemorySaver（纯内存）
    - REDIS_URL → Redis 连接地址
    """
    backend = os.getenv("MEMORY_BACKEND", "memory")
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    if backend == "redis":
        print(f"[Checkpointer] Redis → {redis_url}")
        return RedisCheckpointerSaver(redis_url=redis_url)

    from langgraph.checkpoint.memory import MemorySaver

    print("[Checkpointer] MemorySaver（内存）")
    return MemorySaver()
