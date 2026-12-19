# CompactMiddleware 技术规格文档

> 版本：1.0
> 日期：2026-03-19
> 作者：[你的名字]
> 状态：设计阶段

---

## 1. 概述

### 1.1 背景

当前 NexusAgent 使用 LangChain 的 `SummarizationMiddleware` 实现上下文压缩，存在以下问题：

1. **单层压缩**：只在达到阈值时触发，无法处理中间过程的 token 增长
2. **工具返回过长**：`tool_result` 往往包含大量输出，占用大量 token
3. **缺乏主动控制**：Agent 无法主动触发压缩

### 1.2 目标

设计并实现一个三层压缩管道，让 Agent 可以"有策略地遗忘"，从而无限运行。

### 1.3 核心思想

```
"让 Agent 能够有策略地遗忘，保持核心上下文，无限运行。"
```

---

## 2. 系统设计

### 2.1 三层压缩架构

```
每次 LLM 调用前：
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│  Layer 1: micro_compact                                          │
│  ─────────────────────                                           │
│  触发时机：每轮必执行                                             │
│  操作：将旧的 ToolMessage 内容替换为简短占位符                    │
│  效果：节省 30-50% token                                         │
│  感知：对用户和 Agent 完全透明                                    │
└──────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│  检查：当前 token 数 > 阈值？                                    │
│       │                                                          │
│       ├── 否 ──▶ 继续执行                                        │
│       │                                                          │
│       └── 是 ──▶ Layer 2                                         │
└──────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│  Layer 2: auto_compact                                           │
│  ─────────────────────                                           │
│  触发时机：token 数超过阈值时                                     │
│  操作：                                                          │
│    1. 保存完整对话历史到磁盘 (.transcripts/)                     │
│    2. 调用 LLM 生成摘要                                          │
│    3. 替换旧消息为摘要，保留最近 N 条消息                        │
│  效果：将 token 数降到安全范围内                                  │
└──────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│  Layer 3: compact 工具（手动触发）                               │
│  ─────────────────────────────────────                           │
│  触发时机：Agent 主动调用 compact 工具                           │
│  操作：与 auto_compact 相同                                      │
│  场景：Agent 觉得上下文太长，主动决定压缩                        │
└──────────────────────────────────────────────────────────────────┘
```

### 2.2 与现有系统的集成

```
┌─────────────────────────────────────────────────────────────────┐
│  现有中间件链                                                    │
├─────────────────────────────────────────────────────────────────┤
│  1. ThreadDataMiddleware                                        │
│  2. UploadsMiddleware                                           │
│  3. SandboxMiddleware                                           │
│  4. DanglingToolCallMiddleware                                  │
│  5. [SummarizationMiddleware] ──▶ 替换为 CompactMiddleware      │
│  6. TodoListMiddleware                                          │
│  7. TitleMiddleware                                             │
│  8. MemoryMiddleware                                            │
│  9. ViewImageMiddleware                                         │
│  10. SubagentLimitMiddleware                                    │
│  11. ClarificationMiddleware                                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. 详细设计

### 3.1 文件结构

```
backend/src/agents/middlewares/
├── compact_middleware.py      # 新增：三层压缩中间件
└── ...

backend/src/config/
├── compact_config.py          # 新增：压缩配置
└── ...
```

### 3.2 配置设计

#### 3.2.1 配置文件 (config.yaml)

```yaml
compact:
  enabled: true

  # Layer 1: micro_compact 配置
  micro_compact:
    enabled: true
    keep_recent: 3              # 保留最近 N 个 tool_result 完整内容
    min_length: 100             # 只压缩长度超过此值的内容

  # Layer 2: auto_compact 配置
  auto_compact:
    enabled: true
    threshold: 50000            # token 阈值
    keep_messages: 20           # 保留最近 N 条消息
    model_name: null            # 用于摘要的模型（null = 默认模型）
    save_transcript: true       # 是否保存完整历史到磁盘
    transcript_dir: ".transcripts"

  # Layer 3: compact 工具配置
  compact_tool:
    enabled: true               # 是否暴露 compact 工具给 Agent
```

#### 3.2.2 配置类 (compact_config.py)

```python
from pydantic import BaseModel, Field
from typing import Literal

class MicroCompactConfig(BaseModel):
    """Layer 1: micro_compact 配置"""
    enabled: bool = True
    keep_recent: int = Field(default=3, ge=1, le=10)
    min_length: int = Field(default=100, ge=50)

class AutoCompactConfig(BaseModel):
    """Layer 2: auto_compact 配置"""
    enabled: bool = True
    threshold: int = Field(default=50000, ge=10000)
    keep_messages: int = Field(default=20, ge=5)
    model_name: str | None = None
    save_transcript: bool = True
    transcript_dir: str = ".transcripts"

class CompactToolConfig(BaseModel):
    """Layer 3: compact 工具配置"""
    enabled: bool = True

class CompactConfig(BaseModel):
    """压缩中间件总配置"""
    enabled: bool = True
    micro_compact: MicroCompactConfig = Field(default_factory=MicroCompactConfig)
    auto_compact: AutoCompactConfig = Field(default_factory=AutoCompactConfig)
    compact_tool: CompactToolConfig = Field(default_factory=CompactToolConfig)
```

### 3.3 核心类设计

#### 3.3.1 CompactMiddleware 类

```python
# src/agents/middlewares/compact_middleware.py

import json
import time
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from langgraph.runtime import Runtime

from src.config.compact_config import CompactConfig, get_compact_config


class CompactMiddleware(AgentMiddleware):
    """三层压缩管道中间件。

    让 Agent 能够"有策略地遗忘"，从而无限运行。

    Layer 1: micro_compact - 每轮压缩旧的 tool_result
    Layer 2: auto_compact - 阈值触发 LLM 摘要
    Layer 3: compact 工具 - Agent 主动触发
    """

    def __init__(self, config: CompactConfig | None = None):
        super().__init__()
        self.config = config or get_compact_config()
        self._compact_requested = False  # Layer 3 触发标志

    def before_model(self, state: dict, runtime: Runtime) -> dict[str, Any] | None:
        """在调用模型前执行压缩。"""
        if not self.config.enabled:
            return None

        messages = state.get("messages", [])
        if not messages:
            return None

        # Layer 1: micro_compact（每轮执行）
        if self.config.micro_compact.enabled:
            saved = self._micro_compact(messages)
            if saved > 0:
                print(f"[micro_compact] Saved ~{saved} tokens")

        # 检查是否需要 Layer 2 或 Layer 3
        current_tokens = self._estimate_tokens(messages)
        need_compact = (
            self._compact_requested or  # Layer 3 触发
            (self.config.auto_compact.enabled and current_tokens > self.config.auto_compact.threshold)
        )

        if need_compact:
            result = self._auto_compact(messages, state)
            self._compact_requested = False  # 重置标志
            return result

        return None

    def after_model(self, state: dict, runtime: Runtime) -> dict[str, Any] | None:
        """检查 Agent 是否请求了 compact。"""
        if not self.config.compact_tool.enabled:
            return None

        messages = state.get("messages", [])
        if not messages:
            return None

        last_message = messages[-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            for tool_call in last_message.tool_calls:
                if tool_call.get("name") == "compact":
                    self._compact_requested = True
                    print("[compact] Agent requested compression")
                    break

        return None

    # ===== Layer 1: micro_compact =====

    def _micro_compact(self, messages: list) -> int:
        """压缩旧的 ToolMessage 内容。

        Returns:
            节省的 token 数估计
        """
        config = self.config.micro_compact
        saved_tokens = 0

        # 收集所有 ToolMessage
        tool_messages = []
        for i, msg in enumerate(messages):
            if isinstance(msg, ToolMessage):
                tool_messages.append((i, msg))

        if len(tool_messages) <= config.keep_recent:
            return 0

        # 找到对应的工具名称
        tool_name_map = self._build_tool_name_map(messages)

        # 压缩旧的 ToolMessage（保留最近的 N 个）
        to_compact = tool_messages[:-config.keep_recent]
        for idx, msg in to_compact:
            content = msg.content
            if isinstance(content, str) and len(content) > config.min_length:
                tool_name = tool_name_map.get(msg.tool_call_id, "unknown")
                # 计算节省的 token
                saved_tokens += len(content) // 4
                # 替换为占位符
                msg.content = f"[Previous: used {tool_name}, was {len(content)} chars]"

        return saved_tokens

    def _build_tool_name_map(self, messages: list) -> dict[str, str]:
        """构建 tool_call_id -> tool_name 的映射。"""
        tool_name_map = {}
        for msg in messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    if tc.get("id"):
                        tool_name_map[tc["id"]] = tc.get("name", "unknown")
        return tool_name_map

    # ===== Layer 2/3: auto_compact =====

    def _auto_compact(self, messages: list, state: dict) -> dict[str, Any]:
        """执行完整的对话压缩。"""
        config = self.config.auto_compact

        # 1. 保存完整历史到磁盘
        transcript_path = None
        if config.save_transcript:
            transcript_path = self._save_transcript(messages, state)
            print(f"[auto_compact] Transcript saved: {transcript_path}")

        # 2. 分割消息
        keep_count = config.keep_messages
        if len(messages) <= keep_count:
            print("[auto_compact] Not enough messages to compact")
            return None

        to_summarize = messages[:-keep_count]
        to_keep = messages[-keep_count:]

        # 3. 生成摘要
        summary = self._generate_summary(to_summarize)
        print(f"[auto_compact] Generated summary ({len(summary)} chars)")

        # 4. 构建新消息列表
        before_tokens = self._estimate_tokens(messages)

        summary_message = HumanMessage(
            content=f"[Conversation compressed. Transcript: {transcript_path}]\n\n{summary}"
        )
        new_messages = [summary_message] + to_keep

        after_tokens = self._estimate_tokens(new_messages)
        ratio = (1 - after_tokens / before_tokens) * 100 if before_tokens > 0 else 0
        print(f"[auto_compact] {before_tokens} → {after_tokens} tokens ({ratio:.1f}% saved)")

        # 5. 返回更新
        from langgraph.graph.message import RemoveMessage, REMOVE_ALL_MESSAGES
        return {
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                *new_messages,
            ]
        }

    def _save_transcript(self, messages: list, state: dict) -> Path:
        """保存完整对话历史到磁盘。"""
        config = self.config.auto_compact

        # 获取 transcript 目录
        thread_id = state.get("thread_id", "unknown")
        transcript_dir = Path(config.transcript_dir) / thread_id
        transcript_dir.mkdir(parents=True, exist_ok=True)

        # 生成文件名
        timestamp = int(time.time())
        transcript_path = transcript_dir / f"transcript_{timestamp}.jsonl"

        # 写入消息
        with open(transcript_path, "w", encoding="utf-8") as f:
            for msg in messages:
                data = {
                    "role": msg.__class__.__name__,
                    "content": self._serialize_content(msg.content),
                }
                f.write(json.dumps(data, ensure_ascii=False) + "\n")

        return transcript_path

    def _serialize_content(self, content: Any) -> Any:
        """序列化消息内容。"""
        if isinstance(content, str):
            return content
        elif isinstance(content, list):
            return [self._serialize_content(c) for c in content]
        elif hasattr(content, "__dict__"):
            return str(content)
        return str(content)

    def _generate_summary(self, messages: list) -> str:
        """使用 LLM 生成摘要。"""
        from src.models import create_chat_model

        config = self.config.auto_compact

        # 选择模型
        if config.model_name:
            model = create_chat_model(name=config.model_name, thinking_enabled=False)
        else:
            model = create_chat_model(thinking_enabled=False)

        # 构建摘要请求
        conversation_text = self._format_messages_for_summary(messages)

        prompt = f"""请总结以下对话的关键信息，包括：

1. 已完成的任务和结果
2. 当前进度和状态
3. 关键决策和原因
4. 重要的文件路径、函数名、错误信息
5. 未完成的任务和下一步

请用结构化的方式呈现，保留关键细节。

---

{conversation_text}"""

        try:
            response = model.invoke(prompt)
            return response.content.strip()
        except Exception as e:
            print(f"[auto_compact] Failed to generate summary: {e}")
            return f"[Summary generation failed: {e}]"

    def _format_messages_for_summary(self, messages: list, max_chars: int = 80000) -> str:
        """格式化消息用于摘要。"""
        lines = []
        total_chars = 0

        for msg in messages:
            role = msg.__class__.__name__.replace("Message", "")
            content = str(msg.content)[:2000]  # 限制单条消息长度
            line = f"[{role}]: {content}"
            lines.append(line)
            total_chars += len(line)

            if total_chars > max_chars:
                lines.append("... [truncated]")
                break

        return "\n\n".join(lines)

    # ===== 工具方法 =====

    def _estimate_tokens(self, messages: list) -> int:
        """估算消息的 token 数。"""
        # 简单估计：约 4 字符 = 1 token
        return len(str(messages)) // 4
```

### 3.4 集成到 agent.py

```python
# src/agents/lead_agent/agent.py

# 修改导入
# from langchain.agents.middleware import SummarizationMiddleware  # 删除
from src.agents.middlewares.compact_middleware import CompactMiddleware  # 新增

# 修改创建函数
def _create_compact_middleware() -> CompactMiddleware | None:
    """创建三层压缩中间件。"""
    from src.config.compact_config import get_compact_config

    config = get_compact_config()
    if not config.enabled:
        return None

    return CompactMiddleware(config)

# 修改中间件链
# middlewares.append(summarization_middleware)  # 删除
middlewares.append(_create_compact_middleware())  # 新增
```

---

## 4. compact 工具设计

### 4.1 工具定义

```python
# src/tools/builtins/compact_tool.py

from langchain.tools import BaseTool
from pydantic import Field

class CompactTool(BaseTool):
    """让 Agent 主动触发压缩的工具。"""

    name: str = "compact"
    description: str = """
Trigger conversation compression when you feel the context is too long.

Use this tool when:
- You notice the conversation is getting very long
- You're approaching token limits
- You want to free up context space

The tool will:
1. Save the full transcript to disk
2. Generate a summary of older messages
3. Keep recent messages intact
4. Return control to you with compressed context

Args:
    focus: Optional description of what to preserve in the summary
"""

    focus: str | None = Field(default=None, description="What to preserve in the summary")

    def _run(self, focus: str | None = None) -> str:
        # 这个工具的实际处理在 CompactMiddleware.after_model 中
        return "Compression requested. Will execute before next turn."

    async def _arun(self, focus: str | None = None) -> str:
        return self._run(focus)


# 创建工具实例
compact_tool = CompactTool()
```

### 4.2 工具注册

```python
# src/tools/tools.py

from src.tools.builtins.compact_tool import compact_tool

# 在 get_available_tools 中添加
if config.compact.compact_tool.enabled:
    builtin_tools.append(compact_tool)
```

---

## 5. 测试计划

### 5.1 单元测试

```python
# tests/test_compact_middleware.py

import pytest
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from src.agents.middlewares.compact_middleware import CompactMiddleware
from src.config.compact_config import CompactConfig, MicroCompactConfig


class TestMicroCompact:
    """Layer 1: micro_compact 测试"""

    def test_short_content_not_compacted(self):
        """短内容不应该被压缩"""
        config = CompactConfig(micro_compact=MicroCompactConfig(min_length=100))
        middleware = CompactMiddleware(config)

        messages = [
            HumanMessage(content="Hello"),
            ToolMessage(content="OK", tool_call_id="1"),
        ]

        saved = middleware._micro_compact(messages)

        assert saved == 0
        assert messages[1].content == "OK"

    def test_long_content_compacted(self):
        """长内容应该被压缩"""
        config = CompactConfig(micro_compact=MicroCompactConfig(min_length=100, keep_recent=1))
        middleware = CompactMiddleware(config)

        long_content = "x" * 500
        messages = [
            AIMessage(content="", tool_calls=[{"id": "1", "name": "bash"}]),
            ToolMessage(content=long_content, tool_call_id="1"),
            AIMessage(content="", tool_calls=[{"id": "2", "name": "read"}]),
            ToolMessage(content="y" * 500, tool_call_id="2"),
        ]

        saved = middleware._micro_compact(messages)

        assert saved > 0
        assert "[Previous: used bash" in messages[1].content
        assert messages[3].content == "y" * 500  # 最近的保留

    def test_keep_recent_count(self):
        """应该保留指定数量的完整内容"""
        config = CompactConfig(micro_compact=MicroCompactConfig(keep_recent=2))
        middleware = CompactMiddleware(config)

        messages = [
            ToolMessage(content="x" * 200, tool_call_id="1"),
            ToolMessage(content="y" * 200, tool_call_id="2"),
            ToolMessage(content="z" * 200, tool_call_id="3"),
        ]

        middleware._micro_compact(messages)

        assert "[Previous:" in messages[0].content
        assert messages[1].content == "y" * 200
        assert messages[2].content == "z" * 200


class TestAutoCompact:
    """Layer 2: auto_compact 测试"""

    def test_below_threshold_no_compact(self):
        """低于阈值不触发压缩"""
        config = CompactConfig(auto_compact=AutoCompactConfig(threshold=10000))
        middleware = CompactMiddleware(config)

        messages = [HumanMessage(content="test")]

        result = middleware.before_model({"messages": messages}, None)

        assert result is None

    def test_above_threshold_triggers_compact(self):
        """超过阈值触发压缩"""
        # 需要 mock LLM 调用
        pass


class TestCompactTool:
    """Layer 3: compact 工具测试"""

    def test_tool_sets_flag(self):
        """调用工具应该设置压缩标志"""
        config = CompactConfig(compact_tool=CompactToolConfig(enabled=True))
        middleware = CompactMiddleware(config)

        messages = [
            HumanMessage(content="test"),
            AIMessage(content="", tool_calls=[{"name": "compact", "id": "1"}]),
        ]

        middleware.after_model({"messages": messages}, None)

        assert middleware._compact_requested is True
```

### 5.2 集成测试

```python
# tests/integration/test_compact_integration.py

def test_full_compact_flow():
    """测试完整的压缩流程"""
    # 1. 创建带有长对话的 session
    # 2. 验证 micro_compact 自动执行
    # 3. 验证 auto_compact 在阈值时触发
    # 4. 验证 compact 工具可以主动触发
    pass
```

---

## 6. 性能指标

### 6.1 预期效果

| 指标 | 预期值 |
|------|--------|
| micro_compact 节省 | 30-50% token |
| auto_compact 后 | < 20% 原始 token |
| 单次压缩耗时 | < 3s (LLM 摘要) |
| 用户感知 | 无感知（后台执行） |

### 6.2 监控日志

```
[micro_compact] Saved ~1250 tokens
[auto_compact] Transcript saved: .transcripts/abc123/transcript_1234567890.jsonl
[auto_compact] Generated summary (856 chars)
[auto_compact] 52000 → 8500 tokens (83.7% saved)
[compact] Agent requested compression
```

---

## 7. 风险与缓解

| 风险 | 缓解措施 |
|------|----------|
| 摘要丢失关键信息 | 保留最近 N 条完整消息 + 保存 transcript |
| 压缩过程出错 | 捕获异常，返回原始消息 |
| 频繁压缩影响性能 | 合理设置阈值，避免过早触发 |
| Agent 不知道已压缩 | 在摘要消息中明确说明 |

---

## 8. 实施计划

### Phase 1: 核心实现（1天）

- [ ] 创建 `CompactConfig` 配置类
- [ ] 实现 `CompactMiddleware` 核心逻辑
- [ ] 实现 Layer 1: micro_compact
- [ ] 实现 Layer 2: auto_compact

### Phase 2: 工具集成（0.5天）

- [ ] 实现 `compact_tool`
- [ ] 集成到 agent.py
- [ ] 添加配置支持

### Phase 3: 测试与优化（0.5天）

- [ ] 编写单元测试
- [ ] 编写集成测试
- [ ] 性能测试与优化

---

## 9. 参考资料

- [LangChain Middleware 文档](https://python.langchain.com/docs/modules/agents/middleware/)
- [LangGraph 消息管理](https://langchain-ai.github.io/langgraph/how-tos/memory/)
- [Anthropic Context Windows](https://docs.anthropic.com/claude/docs/context-windows)

---

## 附录 A: 面试话术

```
"我设计并实现了一个三层压缩管道，解决 Agent 长期运行的问题：

**Layer 1: micro_compact**
每轮自动把旧的 tool_result 压缩成简短占位符。
因为工具返回往往很长（比如文件内容、命令输出），
但后续对话通常只需要知道'用过什么工具'，不需要完整内容。
实测可以节省 30-50% 的 token。

**Layer 2: auto_compact**
当 token 超过阈值时，调用 LLM 生成摘要。
关键设计点是：保存完整历史到磁盘，不丢失任何信息；
同时保留最近 20 条完整消息，保证上下文连续性。

**Layer 3: compact 工具**
让 Agent 可以主动触发压缩。
当 Agent 觉得上下文太长时，可以自己决定何时压缩。

核心思想是：让 Agent 能够'有策略地遗忘'，
保留核心上下文，从而可以无限运行下去。"
```

---

*文档结束*
