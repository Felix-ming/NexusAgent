# NexusAgent 记忆层优化方案

**版本**: 1.0
**日期**: 2026-03-20
**作者**: Claude
**状态**: Draft

---

## 1. 当前架构分析

### 1.1 架构概览

```
┌─────────────────────────────────────────────────────────────────────┐
│                         用户请求                                     │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    MemoryMiddleware                                  │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ after_agent():                                               │   │
│  │  1. 过滤消息(仅保留 user + 最终 AI 响应)                      │   │
│  │  2. 调用 queue.add(thread_id, messages)                      │   │
│  └─────────────────────────────────────────────────────────────┘   │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    MemoryUpdateQueue                                 │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ add():                                                       │   │
│  │  1. 去重: 移除同 thread_id 的旧任务                           │   │
│  │  2. 加入队列                                                  │   │
│  │  3. 重置 30s 防抖定时器                                       │   │
│  └─────────────────────────────────────────────────────────────┘   │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ _process_queue(): (30s 后执行)                               │   │
│  │  1. 遍历队列中的所有 context                                  │   │
│  │  2. 调用 MemoryUpdater.update_memory()                       │   │
│  └─────────────────────────────────────────────────────────────┘   │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      MemoryUpdater                                   │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ update_memory():                                             │   │
│  │  1. 加载当前 memory.json                                     │   │
│  │  2. 构建提示词 (当前记忆 + 对话内容)                          │   │
│  │  3. 调用 LLM 提取更新                                         │   │
│  │  4. 应用更新 (user/history sections + facts)                 │   │
│  │  5. 原子写入 memory.json                                     │   │
│  └─────────────────────────────────────────────────────────────┘   │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    memory.json (单文件存储)                          │
│  {                                                                   │
│    "version": "1.0",                                                │
│    "lastUpdated": "2026-03-20T...",                                 │
│    "user": { "workContext": {...}, ... },                           │
│    "history": { "recentMonths": {...}, ... },                       │
│    "facts": [ { "id": "fact_xxx", "content": "...", ... } ]         │
│  }                                                                   │
└─────────────────────────────────────────────────────────────────────┘
```

### 1.2 核心组件

| 组件 | 文件 | 职责 |
|------|------|------|
| `MemoryMiddleware` | `middlewares/memory_middleware.py` | 拦截对话，过滤消息，入队 |
| `MemoryUpdateQueue` | `memory/queue.py` | 防抖队列，批量处理，后台线程 |
| `MemoryUpdater` | `memory/updater.py` | LLM 记忆提取，文件读写 |
| `MemoryConfig` | `config/memory_config.py` | 配置管理 |

### 1.3 数据结构

```python
# memory.json 结构
{
    "version": "1.0",
    "lastUpdated": "2026-03-20T10:00:00Z",
    "user": {
        "workContext": { "summary": "...", "updatedAt": "..." },
        "personalContext": { "summary": "...", "updatedAt": "..." },
        "topOfMind": { "summary": "...", "updatedAt": "..." }
    },
    "history": {
        "recentMonths": { "summary": "...", "updatedAt": "..." },
        "earlierContext": { "summary": "...", "updatedAt": "..." },
        "longTermBackground": { "summary": "...", "updatedAt": "..." }
    },
    "facts": [
        {
            "id": "fact_abc123",
            "content": "用户喜欢使用 TypeScript",
            "category": "preference",  # preference/knowledge/context/behavior/goal
            "confidence": 0.85,
            "createdAt": "2026-03-20T09:00:00Z",
            "source": "thread-123"  # 来源线程
        }
    ]
}
```

---

## 2. 问题与瓶颈分析

### 2.1 单用户限制 (Critical)

**问题**: 当前架构使用单一 `memory.json` 文件，所有线程共享同一份记忆。

**影响**:
- 无法支持多用户场景
- 不同用户的信息会混淆
- 生产环境不可用

**代码位置**:
```python
# updater.py:47-50
_memory_data: dict[str, Any] | None = None  # 全局缓存
_memory_file_mtime: float | None = None
```

### 2.2 防抖队列无持久化 (High)

**问题**: 队列数据仅存在于内存中，服务重启会丢失。

**影响**:
- 服务重启后，30s 内的对话记忆更新丢失
- 用户感知不到，但记忆不完整

**代码位置**:
```python
# queue.py:32
self._queue: list[ConversationContext] = []  # 纯内存
```

### 2.3 无断点续传能力 (Medium)

**问题**: 记忆更新失败后没有重试机制，直接丢弃。

**影响**:
- LLM 调用失败 → 记忆丢失
- 网络波动 → 记忆丢失
- 临时错误无法恢复

**代码位置**:
```python
# queue.py:117-118
except Exception as e:
    print(f"Error updating memory for thread {context.thread_id}: {e}")
    # 没有重试，直接跳过
```

### 2.4 缺乏记忆质量评估 (Medium)

**问题**: 没有机制评估记忆的有效性和时效性。

**影响**:
- 过时信息持续存在
- 低质量事实占用空间
- 记忆注入可能包含无关内容

### 2.5 并发写入风险 (Low)

**问题**: 虽然有文件级原子写入，但缺乏分布式锁。

**影响**:
- 多实例部署时可能冲突
- 当前单实例部署下问题不明显

---

## 3. 优化方案

### 3.1 方案概览

```
┌────────────────────────────────────────────────────────────────────┐
│                        优化路线图                                    │
├────────────────────────────────────────────────────────────────────┤
│                                                                    │
│  Phase 1 (短期)        Phase 2 (中期)        Phase 3 (长期)        │
│  1-2 周                1-2 月                3-6 月                │
│  ┌──────────┐         ┌──────────┐         ┌──────────┐          │
│  │ 队列持久化 │ ──────▶ │ 多用户支持 │ ──────▶ │ 向量存储  │          │
│  │ 失败重试   │         │ 分层记忆   │         │ 智能检索  │          │
│  │ 质量评估   │         │ 记忆压缩   │         │ 分布式锁  │          │
│  └──────────┘         └──────────┘         └──────────┘          │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘
```

---

### 3.2 Phase 1: 稳定性增强 (1-2 周)

#### 3.2.1 队列持久化

**目标**: 防止服务重启导致记忆更新丢失

**方案**: 使用 SQLite 作为队列持久化存储

**数据结构**:
```sql
CREATE TABLE memory_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    messages JSON NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    status TEXT DEFAULT 'pending',  -- pending, processing, completed, failed
    retry_count INTEGER DEFAULT 0,
    last_error TEXT,
    INDEX idx_thread_id (thread_id),
    INDEX idx_status (status)
);
```

**实现**:
```python
# memory/persistent_queue.py (新文件)
import sqlite3
import json
from pathlib import Path
from datetime import datetime
from typing import Any

class PersistentMemoryQueue:
    def __init__(self, db_path: str = ".nexus-agent/memory_queue.db"):
        self.db_path = Path(db_path)
        self._init_db()

    def _init_db(self):
        """初始化数据库表"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memory_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    messages JSON NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    status TEXT DEFAULT 'pending',
                    retry_count INTEGER DEFAULT 0,
                    last_error TEXT
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON memory_queue(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_thread_id ON memory_queue(thread_id)")

    def add(self, thread_id: str, messages: list[Any]) -> None:
        """添加任务到队列"""
        with sqlite3.connect(self.db_path) as conn:
            # 先移除同 thread_id 的 pending 任务
            conn.execute(
                "DELETE FROM memory_queue WHERE thread_id = ? AND status = 'pending'",
                (thread_id,)
            )
            # 插入新任务
            conn.execute(
                "INSERT INTO memory_queue (thread_id, messages) VALUES (?, ?)",
                (thread_id, json.dumps(messages, default=str))
            )

    def get_pending(self, limit: int = 10) -> list[dict]:
        """获取待处理任务"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                """SELECT id, thread_id, messages, retry_count
                   FROM memory_queue
                   WHERE status = 'pending'
                   ORDER BY created_at
                   LIMIT ?""",
                (limit,)
            )
            return [dict(row) for row in cursor.fetchall()]

    def mark_processing(self, task_id: int) -> None:
        """标记任务为处理中"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE memory_queue SET status = 'processing' WHERE id = ?",
                (task_id,)
            )

    def mark_completed(self, task_id: int) -> None:
        """标记任务完成"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "DELETE FROM memory_queue WHERE id = ?",
                (task_id,)
            )

    def mark_failed(self, task_id: int, error: str, max_retries: int = 3) -> None:
        """标记任务失败，支持重试"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """UPDATE memory_queue
                   SET status = CASE WHEN retry_count >= ? THEN 'failed' ELSE 'pending' END,
                       retry_count = retry_count + 1,
                       last_error = ?
                   WHERE id = ?""",
                (max_retries - 1, error, task_id)
            )

    def recover_on_startup(self) -> int:
        """服务启动时恢复未完成的任务"""
        with sqlite3.connect(self.db_path) as conn:
            # 将 processing 状态重置为 pending（可能是上次崩溃）
            cursor = conn.execute(
                "UPDATE memory_queue SET status = 'pending' WHERE status = 'processing'"
            )
            return cursor.rowcount
```

**集成修改**:
```python
# memory/queue.py
class MemoryUpdateQueue:
    def __init__(self):
        self._persistent_queue = PersistentMemoryQueue()
        # 服务启动时恢复
        recovered = self._persistent_queue.recover_on_startup()
        if recovered > 0:
            print(f"Recovered {recovered} pending memory updates")
        # ... 启动定时处理
```

#### 3.2.2 失败重试机制

**目标**: 临时错误自动重试，永久错误记录日志

**配置扩展**:
```python
# config/memory_config.py
class MemoryConfig(BaseModel):
    # ... 现有字段
    max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum retry attempts for failed memory updates",
    )
    retry_delay_seconds: int = Field(
        default=60,
        ge=10,
        le=600,
        description="Delay between retry attempts",
    )
```

**重试逻辑**:
```python
# memory/queue.py
def _process_queue(self) -> None:
    tasks = self._persistent_queue.get_pending(limit=10)

    for task in tasks:
        task_id = task["id"]
        thread_id = task["thread_id"]
        messages = json.loads(task["messages"])
        retry_count = task["retry_count"]

        self._persistent_queue.mark_processing(task_id)

        try:
            success = self._updater.update_memory(messages, thread_id)
            if success:
                self._persistent_queue.mark_completed(task_id)
            else:
                raise Exception("Memory update returned False")
        except Exception as e:
            self._persistent_queue.mark_failed(
                task_id,
                str(e),
                max_retries=self._config.max_retries
            )
            if retry_count < self._config.max_retries:
                print(f"Memory update failed for {thread_id}, will retry (attempt {retry_count + 1})")
            else:
                print(f"Memory update permanently failed for {thread_id}: {e}")
```

#### 3.2.3 记忆质量评估

**目标**: 自动清理低质量、过时的记忆

**新增字段**:
```python
# 记忆数据结构扩展
{
    "facts": [
        {
            "id": "fact_xxx",
            "content": "...",
            "category": "preference",
            "confidence": 0.85,
            "createdAt": "2026-03-20T09:00:00Z",
            "lastAccessedAt": "2026-03-21T10:00:00Z",  # 新增
            "accessCount": 5,  # 新增：被引用次数
            "source": "thread-123"
        }
    ]
}
```

**质量评估任务**:
```python
# memory/quality.py (新文件)
from datetime import datetime, timedelta
from typing import Any

class MemoryQualityEvaluator:
    """评估和清理记忆质量"""

    def __init__(self, config: MemoryConfig):
        self.config = config

    def evaluate_facts(self, memory_data: dict[str, Any]) -> dict[str, Any]:
        """评估事实质量，标记需要清理的条目"""
        facts = memory_data.get("facts", [])
        now = datetime.utcnow()

        facts_to_remove = []
        for fact in facts:
            score = self._calculate_quality_score(fact, now)
            if score < 0.3:  # 质量阈值
                facts_to_remove.append(fact["id"])

        return {"facts_to_remove": facts_to_remove}

    def _calculate_quality_score(self, fact: dict, now: datetime) -> float:
        """计算单个事实的质量分数 (0-1)"""
        score = 1.0

        # 1. 置信度因子 (40%)
        confidence = fact.get("confidence", 0.5)
        score *= (0.4 + 0.6 * confidence)

        # 2. 时效性因子 (30%)
        created_at = datetime.fromisoformat(fact.get("createdAt", "").rstrip("Z"))
        age_days = (now - created_at).days
        if age_days > 30:
            score *= max(0.5, 1 - (age_days - 30) / 365)  # 超过30天逐渐衰减

        # 3. 访问频率因子 (30%)
        access_count = fact.get("accessCount", 0)
        if access_count == 0:
            score *= 0.7  # 从未访问降权
        else:
            score *= min(1.0, 0.7 + 0.1 * min(access_count, 3))

        return score

    def cleanup_old_facts(self, memory_data: dict[str, Any], max_age_days: int = 90) -> dict[str, Any]:
        """清理过旧的事实"""
        now = datetime.utcnow()
        cutoff = now - timedelta(days=max_age_days)

        memory_data["facts"] = [
            f for f in memory_data.get("facts", [])
            if datetime.fromisoformat(f.get("createdAt", "").rstrip("Z")) > cutoff
        ]

        return memory_data
```

---

### 3.3 Phase 2: 多用户与分层记忆 (1-2 月)

#### 3.3.1 多用户支持

**目标**: 支持用户隔离的记忆存储

**数据结构变更**:
```
.nexus-agent/
├── memory/
│   ├── users/
│   │   ├── user_001/
│   │   │   └── memory.json
│   │   ├── user_002/
│   │   │   └── memory.json
│   │   └── ...
│   └── queue.db  # 队列数据库增加 user_id 字段
```

**接口变更**:
```python
# memory/updater.py
def get_memory_data(user_id: str | None = None) -> dict[str, Any]:
    """获取指定用户的记忆数据"""
    if user_id is None:
        user_id = "default"  # 兼容现有逻辑

    file_path = _get_user_memory_path(user_id)
    # ... 加载逻辑

def _get_user_memory_path(user_id: str) -> Path:
    """获取用户记忆文件路径"""
    return get_paths().base_dir / "memory" / "users" / user_id / "memory.json"
```

**中间件变更**:
```python
# middlewares/memory_middleware.py
def after_agent(self, state, runtime):
    # 从 context 获取 user_id
    user_id = runtime.context.get("user_id")  # 需要在认证层注入
    thread_id = runtime.context.get("thread_id")

    queue.add(user_id=user_id, thread_id=thread_id, messages=filtered_messages)
```

#### 3.3.2 分层记忆架构

**目标**: 区分短期、中期、长期记忆，优化检索效率

```
┌─────────────────────────────────────────────────────────────────────┐
│                        分层记忆架构                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ 工作记忆 (Working Memory) - 会话级别                          │   │
│  │  - 存储位置: 内存 (ThreadState)                              │   │
│  │  - 生命周期: 单次会话                                         │   │
│  │  - 容量: 当前对话上下文                                        │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                            │                                        │
│                            ▼                                        │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ 近期记忆 (Recent Memory) - 线程级别                           │   │
│  │  - 存储位置: LangGraph checkpointer                          │   │
│  │  - 生命周期: 线程存续期间                                      │   │
│  │  - 容量: 完整对话历史                                          │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                            │                                        │
│                            ▼                                        │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ 情景记忆 (Episodic Memory) - 事件级别                         │   │
│  │  - 存储位置: memory.json (facts 数组)                        │   │
│  │  - 生命周期: 长期，带衰减                                      │   │
│  │  - 容量: 100 条事实 (可配置)                                   │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                            │                                        │
│                            ▼                                        │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ 语义记忆 (Semantic Memory) - 知识级别                         │   │
│  │  - 存储位置: memory.json (user/history sections)             │   │
│  │  - 生命周期: 长期，稳定                                        │   │
│  │  - 容量: 结构化摘要                                            │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

**数据结构扩展**:
```python
# 扩展后的 memory.json
{
    "version": "2.0",  # 版本升级
    "lastUpdated": "...",

    # 语义记忆 (稳定知识)
    "semantic": {
        "user": { "workContext": {...}, ... },
        "history": { "recentMonths": {...}, ... }
    },

    # 情景记忆 (具体事件)
    "episodic": {
        "facts": [...],
        "episodes": [  # 新增: 结构化事件
            {
                "id": "ep_001",
                "summary": "用户完成了 NexusAgent 项目的记忆系统重构",
                "timestamp": "2026-03-20T10:00:00Z",
                "thread_id": "thread-123",
                "importance": 0.8,  # 重要性评分
                "entities": ["NexusAgent", "记忆系统", "重构"]  # 相关实体
            }
        ]
    },

    # 元数据
    "metadata": {
        "totalFacts": 45,
        "lastCleanup": "2026-03-19T00:00:00Z",
        "qualityScore": 0.85
    }
}
```

#### 3.3.3 记忆压缩与归档

**目标**: 自动压缩旧记忆，保持系统高效

**压缩策略**:
```python
# memory/compressor.py (新文件)
from datetime import datetime, timedelta
from typing import Any
import json

class MemoryCompressor:
    """记忆压缩与归档"""

    def __init__(self, config: MemoryConfig):
        self.config = config

    def compress_old_facts(self, memory_data: dict[str, Any]) -> dict[str, Any]:
        """将旧事实压缩为摘要"""
        facts = memory_data.get("episodic", {}).get("facts", [])
        now = datetime.utcnow()
        threshold = now - timedelta(days=60)  # 60天以上

        old_facts = [f for f in facts if self._is_old(f, threshold)]
        recent_facts = [f for f in facts if not self._is_old(f, threshold)]

        if len(old_facts) >= 10:  # 超过10条才压缩
            # 生成压缩摘要
            compressed = self._generate_summary(old_facts)

            # 添加到历史摘要
            if "history" not in memory_data:
                memory_data["history"] = {}
            if "compressedSummaries" not in memory_data["history"]:
                memory_data["history"]["compressedSummaries"] = []

            memory_data["history"]["compressedSummaries"].append({
                "summary": compressed,
                "factCount": len(old_facts),
                "compressedAt": now.isoformat() + "Z",
                "dateRange": {
                    "start": min(f["createdAt"] for f in old_facts),
                    "end": max(f["createdAt"] for f in old_facts)
                }
            })

            # 保留近期事实
            memory_data["episodic"]["facts"] = recent_facts

        return memory_data

    def _is_old(self, fact: dict, threshold: datetime) -> bool:
        """判断事实是否过旧"""
        created = datetime.fromisoformat(fact.get("createdAt", "").rstrip("Z"))
        return created < threshold

    def _generate_summary(self, facts: list[dict]) -> str:
        """使用 LLM 生成压缩摘要"""
        # ... 调用 LLM 生成摘要
        pass
```

---

### 3.4 Phase 3: 向量存储与智能检索 (3-6 月)

#### 3.4.1 向量化记忆

**目标**: 使用向量数据库实现语义检索

**技术选型**:
- 向量数据库: Chroma (轻量) 或 Qdrant (生产级)
- Embedding 模型: `text-embedding-3-small` (OpenAI) 或本地模型

**数据流**:
```
┌─────────────────────────────────────────────────────────────────────┐
│                      向量化记忆流程                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   新对话 ──▶ LLM 提取事实 ──▶ Embedding ──▶ 存入向量数据库          │
│                                                                     │
│   用户提问 ──▶ 问题 Embedding ──▶ 向量检索 ──▶ 相关记忆注入 Prompt  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

**实现示例**:
```python
# memory/vector_store.py (新文件)
from chromadb import Client
from chromadb.config import Settings
from typing import Any
import uuid

class VectorMemoryStore:
    """向量化的记忆存储"""

    def __init__(self, persist_dir: str = ".nexus-agent/chroma"):
        self.client = Client(Settings(
            persist_directory=persist_dir,
            is_persistent=True
        ))
        self.collection = self.client.get_or_create_collection(
            name="user_memories",
            metadata={"hnsw:space": "cosine"}
        )

    def add_fact(self, user_id: str, fact: dict[str, Any], embedding: list[float]) -> None:
        """添加事实到向量存储"""
        self.collection.add(
            ids=[f"{user_id}_{fact['id']}"],
            embeddings=[embedding],
            metadatas=[{
                "user_id": user_id,
                "fact_id": fact["id"],
                "category": fact.get("category", "context"),
                "confidence": fact.get("confidence", 0.5),
                "created_at": fact.get("createdAt", "")
            }],
            documents=[fact["content"]]
        )

    def search_relevant(self, user_id: str, query_embedding: list[float], limit: int = 10) -> list[dict]:
        """搜索相关记忆"""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=limit,
            where={"user_id": user_id}
        )

        return [
            {
                "content": doc,
                "metadata": meta,
                "distance": dist
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            )
        ]

    def delete_fact(self, user_id: str, fact_id: str) -> None:
        """删除事实"""
        self.collection.delete(
            ids=[f"{user_id}_{fact_id}"]
        )
```

#### 3.4.2 智能检索与注入

**目标**: 根据当前对话上下文动态检索相关记忆

**实现**:
```python
# memory/retriever.py (新文件)
from typing import Any
from src.memory.vector_store import VectorMemoryStore
from src.memory.updater import get_memory_data

class MemoryRetriever:
    """智能记忆检索器"""

    def __init__(self, vector_store: VectorMemoryStore):
        self.vector_store = vector_store

    def retrieve_for_context(
        self,
        user_id: str,
        current_query: str,
        max_tokens: int = 2000
    ) -> str:
        """为当前查询检索相关记忆"""
        # 1. 获取查询的 embedding
        query_embedding = self._get_embedding(current_query)

        # 2. 向量检索相关事实
        relevant_facts = self.vector_store.search_relevant(
            user_id=user_id,
            query_embedding=query_embedding,
            limit=20
        )

        # 3. 获取结构化记忆 (语义记忆)
        memory_data = get_memory_data(user_id)
        structured_memory = self._format_structured(memory_data)

        # 4. 组合并在 token 限制内
        combined = self._combine_within_limit(
            structured=structured_memory,
            facts=relevant_facts,
            max_tokens=max_tokens
        )

        return combined

    def _get_embedding(self, text: str) -> list[float]:
        """获取文本的 embedding"""
        # 调用 embedding 服务
        pass

    def _format_structured(self, memory_data: dict) -> str:
        """格式化结构化记忆"""
        sections = []
        for section in ["workContext", "personalContext", "topOfMind"]:
            data = memory_data.get("user", {}).get(section, {})
            if data.get("summary"):
                sections.append(f"- {section}: {data['summary']}")
        return "\n".join(sections)

    def _combine_within_limit(self, structured: str, facts: list, max_tokens: int) -> str:
        """在 token 限制内组合记忆"""
        # 估算 token 数 (简化: 1 token ≈ 4 chars)
        max_chars = max_tokens * 4

        result = f"<memory>\n{structured}\n\nRelevant facts:\n"

        for fact in facts:
            line = f"- {fact['content']}\n"
            if len(result) + len(line) > max_chars:
                break
            result += line

        result += "</memory>"
        return result
```

#### 3.4.3 分布式锁

**目标**: 支持多实例部署时的并发安全

**方案**: 使用 Redis 分布式锁

```python
# memory/lock.py (新文件)
import redis
import uuid
from contextlib import contextmanager
from typing import Generator

class DistributedLock:
    """Redis 分布式锁"""

    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.client = redis.from_url(redis_url)
        self._lock_id = str(uuid.uuid4())

    @contextmanager
    def acquire(self, key: str, timeout: int = 30) -> Generator[bool, None, None]:
        """获取分布式锁"""
        lock_key = f"memory_lock:{key}"

        # 尝试获取锁
        acquired = self.client.set(
            lock_key,
            self._lock_id,
            nx=True,  # 只在 key 不存在时设置
            ex=timeout  # 过期时间
        )

        try:
            yield bool(acquired)
        finally:
            # 释放锁 (只释放自己持有的)
            if acquired:
                self.client.delete(lock_key)

# 使用示例
def update_memory_safely(user_id: str, messages: list) -> bool:
    lock = DistributedLock()

    with lock.acquire(f"user:{user_id}") as acquired:
        if not acquired:
            raise Exception("Failed to acquire lock")

        # 安全地更新记忆
        memory_data = get_memory_data(user_id)
        # ... 更新逻辑
        _save_memory_to_file(memory_data, user_id)
```

---

## 4. 实施计划

### 4.1 Phase 1 实施步骤 (1-2 周)

| 步骤 | 任务 | 预计时间 | 依赖 |
|------|------|----------|------|
| 1.1 | 创建 `persistent_queue.py`，实现 SQLite 持久化 | 2 天 | - |
| 1.2 | 修改 `queue.py`，集成持久化队列 | 1 天 | 1.1 |
| 1.3 | 添加失败重试逻辑和配置 | 1 天 | 1.2 |
| 1.4 | 创建 `quality.py`，实现质量评估 | 2 天 | - |
| 1.5 | 集成质量评估到更新流程 | 1 天 | 1.4 |
| 1.6 | 编写单元测试 | 2 天 | 1.1-1.5 |
| 1.7 | 文档更新 | 1 天 | 1.1-1.6 |

### 4.2 Phase 2 实施步骤 (1-2 月)

| 步骤 | 任务 | 预计时间 | 依赖 |
|------|------|----------|------|
| 2.1 | 设计多用户数据模型和 API 变更 | 3 天 | Phase 1 |
| 2.2 | 实现用户隔离的存储层 | 5 天 | 2.1 |
| 2.3 | 修改中间件和认证集成 | 3 天 | 2.2 |
| 2.4 | 实现分层记忆架构 | 5 天 | 2.3 |
| 2.5 | 创建 `compressor.py` | 3 天 | 2.4 |
| 2.6 | 集成测试和性能测试 | 5 天 | 2.1-2.5 |
| 2.7 | 迁移现有数据 | 2 天 | 2.6 |

### 4.3 Phase 3 实施步骤 (3-6 月)

| 步骤 | 任务 | 预计时间 | 依赖 |
|------|------|----------|------|
| 3.1 | 技术选型和 POC (Chroma vs Qdrant) | 5 天 | Phase 2 |
| 3.2 | 创建 `vector_store.py` | 5 天 | 3.1 |
| 3.3 | 创建 `retriever.py` | 5 天 | 3.2 |
| 3.4 | 集成到 prompt 注入流程 | 3 天 | 3.3 |
| 3.5 | 实现 Redis 分布式锁 | 3 天 | - |
| 3.6 | 性能优化和负载测试 | 5 天 | 3.1-3.5 |
| 3.7 | 生产环境部署 | 5 天 | 3.6 |

---

## 5. 风险与缓解

| 风险 | 影响 | 概率 | 缓解措施 |
|------|------|------|----------|
| SQLite 并发性能瓶颈 | 高 | 中 | Phase 2 迁移到 PostgreSQL |
| 向量检索延迟 | 中 | 低 | 使用本地 embedding 模型，预热缓存 |
| LLM 调用成本增加 | 中 | 高 | 批量处理，使用更便宜的模型 |
| 数据迁移失败 | 高 | 低 | 完整备份，增量迁移，回滚机制 |
| 多用户隔离不彻底 | 高 | 中 | 安全审计，渗透测试 |

---

## 6. 验收标准

### Phase 1 验收
- [ ] 服务重启后队列任务不丢失
- [ ] 失败任务自动重试最多 3 次
- [ ] 低质量记忆自动标记和清理
- [ ] 单元测试覆盖率 > 80%

### Phase 2 验收
- [ ] 支持至少 1000 个独立用户
- [ ] 用户间记忆完全隔离
- [ ] 记忆压缩减少 50% 存储空间
- [ ] 记忆检索延迟 < 100ms

### Phase 3 验收
- [ ] 向量检索 Top-10 相关度 > 0.8
- [ ] 支持多实例水平扩展
- [ ] 分布式锁无死锁
- [ ] 系统可支撑 10000+ 并发用户

---

## 7. 附录

### 7.1 配置文件完整示例

```yaml
# config.yaml 记忆相关配置
memory:
  enabled: true
  injection_enabled: true
  storage_path: ".nexus-agent/memory"

  # Phase 1 新增
  queue_db_path: ".nexus-agent/memory_queue.db"
  max_retries: 3
  retry_delay_seconds: 60
  quality_check_interval_hours: 24

  # Phase 2 新增
  max_users: 10000
  compression_threshold_days: 60

  # Phase 3 新增
  vector_store:
    type: "chroma"  # chroma | qdrant
    persist_dir: ".nexus-agent/chroma"
  embedding:
    model: "text-embedding-3-small"
  distributed_lock:
    enabled: true
    redis_url: "redis://localhost:6379"

  # 现有配置
  debounce_seconds: 30
  model_name: null  # 使用默认模型
  max_facts: 100
  fact_confidence_threshold: 0.7
  max_injection_tokens: 2000
```

### 7.2 API 变更

**新增端点** (Phase 2):

```
GET  /api/memory/users/{user_id}          # 获取指定用户记忆
POST /api/memory/users/{user_id}/reload   # 重载指定用户记忆
GET  /api/memory/queue/status             # 获取队列状态
POST /api/memory/queue/flush              # 强制处理队列
GET  /api/memory/stats                    # 记忆统计信息
```

### 7.3 迁移脚本

```python
# scripts/migrate_memory_v1_to_v2.py
"""将 v1 单文件记忆迁移到 v2 多用户结构"""

import json
import shutil
from pathlib import Path

def migrate():
    old_file = Path(".nexus-agent/memory.json")
    new_dir = Path(".nexus-agent/memory/users/default")

    if not old_file.exists():
        print("No memory file to migrate")
        return

    # 创建新目录
    new_dir.mkdir(parents=True, exist_ok=True)

    # 读取旧数据
    with open(old_file) as f:
        data = json.load(f)

    # 升级数据结构
    data["version"] = "2.0"
    data["episodic"] = {"facts": data.pop("facts", [])}
    data["semantic"] = {
        "user": data.pop("user", {}),
        "history": data.pop("history", {})
    }

    # 写入新位置
    with open(new_dir / "memory.json", "w") as f:
        json.dump(data, f, indent=2)

    # 备份旧文件
    shutil.move(old_file, old_file.with_suffix(".json.bak"))

    print("Migration completed successfully")

if __name__ == "__main__":
    migrate()
```

---

**文档结束**
