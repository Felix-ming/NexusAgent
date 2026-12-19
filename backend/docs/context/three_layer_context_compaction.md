# Three-Layer Context Compaction Strategy

> **TL;DR**: A progressive compression pipeline that enables the agent to work indefinitely by strategically forgetting less important context while preserving critical information.

## Overview

### Problem Statement

When an AI agent works on long-running tasks, the conversation history grows continuously until it exceeds the model's context window limit. This causes:

1. **Context overflow errors** - Model cannot process the conversation
2. **Increased latency** - Longer context means slower inference
3. **Higher costs** - More tokens = higher API costs

### Solution: Three-Layer Progressive Compression

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Every Turn                                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   Tool Result ──► [Layer 1: micro_compact]        (silent, every turn)  │
│                         │                                               │
│                         ▼                                               │
│                   [tokens > threshold?]                                 │
│                      /          \                                        │
│                    No            Yes                                     │
│                    /              \                                      │
│               continue      [Layer 2: auto_compact]                     │
│                                     │                                    │
│                                     ▼                                    │
│                           [Memory Update]                               │
│                           (before compression)                          │
│                                     │                                    │
│                                     ▼                                    │
│                             [Save transcript]                           │
│                                     │                                    │
│                                     ▼                                    │
│                             [LLM summary]                               │
│                                     │                                    │
│                                     ▼                                    │
│                      [Replace history with summary]                     │
│                                                                         │
│   ─────────────────────────────────────────────────────────────────────  │
│                                                                         │
│   [Layer 3: compact tool] ◄─── Model-initiated trigger                 │
│           │                                                             │
│           ▼                                                             │
│   [Triggers Layer 2 logic]                                             │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Layer Comparison

| Layer | Name | Trigger | Granularity | Information Loss | Cost |
|-------|------|---------|-------------|------------------|------|
| 1 | micro_compact | Every turn | Old tool_result content | Low (preserves call history) | Free |
| 2 | auto_compact | tokens > threshold | Full conversation | Medium (summary + transcript archive) | LLM call |
| 3 | compact tool | Model-initiated | Full conversation | Medium (summary + transcript archive) | LLM call |

---

## Risk Analysis & Optimizations

### Risk 1: Blind Compression of Tool Results (Layer 1)

**Problem**: In coding scenarios, previously read file content may still be needed.

```
User: "Help me refactor the code you just read"
Agent: [needs previous read_file result, but it was compressed]
```

**Solution**: Smart compression based on tool type and content analysis.

```python
# Tool categories for compression strategy
COMPACT_STRATEGY = {
    # SAFE to compress: One-time operations, large outputs
    "safe": ["bash", "ls", "write_file", "edit_file", "present_files"],

    # CAUTIOUS: May contain important context
    "cautious": ["read_file", "str_replace"],

    # NEVER compress: Error messages, clarification requests
    "never": ["ask_clarification"],
}

def should_compress(tool_name: str, content: str, age: int) -> bool:
    """Determine if a tool result should be compressed."""
    strategy = COMPACT_STRATEGY.get(tool_name, "cautious")

    if strategy == "never":
        return False

    if strategy == "cautious":
        # Only compress if content is very large AND old
        return len(content) > 5000 and age > 5

    # Safe tools: compress if content is large enough
    return len(content) > 100
```

### Risk 2: Conflict with MemoryMiddleware (Layer 2)

**Problem**: MemoryMiddleware runs in `after_model` phase, but AutoCompact runs in `before_model`. If conversation is compressed, memory extraction loses context.

```
Timeline:
1. User sends message
2. [before_model] AutoCompact compresses history  ← Loses context!
3. Model responds
4. [after_model] MemoryMiddleware tries to extract facts  ← Missing context!
```

**Solution**: Trigger memory update BEFORE compression.

```python
class AutoCompactMiddleware:
    def _compact_messages(self, messages: list, state: dict) -> list:
        # 1. Force memory update before compression
        self._trigger_memory_update(messages)

        # 2. Then proceed with compression
        transcript_path = self._save_transcript(messages)
        summary = self._generate_summary(messages)
        return self._build_compressed_history(summary, messages)
```

### Risk 3: Transcript Storage Location

**Problem**: Global `.transcripts/` directory makes it hard to manage per-thread.

**Solution**: Store transcripts in thread directory.

```
Before:
backend/.transcripts/transcript_1709876543.jsonl  ← Global, hard to manage

After:
backend/.nexus-agent/threads/{thread_id}/transcripts/transcript_1709876543.jsonl
```

### Risk 4: No Scene-Aware Compression

**Problem**: Different scenarios need different compression strategies.

| Scenario | Compression Strategy |
|----------|---------------------|
| Code Writing | Preserve all `read_file` results |
| Debugging | Preserve error messages and logs |
| Learning | Aggressive compression OK |

**Solution**: Scene detection + adaptive strategy (reuse existing `detect_scene` from memory retrieval).

```python
from src.agents.memory.retrieval import detect_scene, SceneType

def get_compact_strategy(scene: SceneType) -> dict:
    strategies = {
        SceneType.CODE_WRITING: {
            "preserve_tools": ["read_file", "str_replace"],
            "keep_recent": 5,
        },
        SceneType.DEBUGGING: {
            "preserve_tools": ["bash"],  # Keep error logs
            "keep_recent": 10,
            "preserve_errors": True,
        },
        SceneType.LEARNING: {
            "preserve_tools": [],
            "keep_recent": 3,
        },
    }
    return strategies.get(scene, strategies[SceneType.GENERAL])
```

### Risk 5: State Inconsistency After Compression

**Problem**: ThreadState contains `artifacts`, `uploaded_files`, `viewed_images` that may reference compressed content.

**Solution**: Preserve state-critical messages.

```python
def _preserve_state_messages(self, messages: list, state: ThreadState) -> list:
    """Identify messages that should never be compressed."""
    preserve_ids = set()

    # Keep messages that reference artifacts
    for artifact in state.get("artifacts", []):
        # Find ToolMessage that created this artifact
        for msg in messages:
            if isinstance(msg, ToolMessage) and artifact in str(msg.content):
                preserve_ids.add(id(msg))

    # Keep messages that reference uploaded files
    for uploaded in state.get("uploaded_files", []):
        for msg in messages:
            if isinstance(msg, HumanMessage) and uploaded["filename"] in str(msg.content):
                preserve_ids.add(id(msg))

    return [msg for msg in messages if id(msg) in preserve_ids]
```

### Risk 6: LLM Summary Failure

**Problem**: If LLM fails to generate summary, agent is stuck.

**Solution**: Fallback to simple truncation.

```python
def _compact_with_fallback(self, messages: list) -> list:
    try:
        # Try LLM summary
        summary = self._generate_summary(messages)
        return self._build_compressed_history(summary, messages)
    except Exception as e:
        logger.error(f"Summary generation failed: {e}")

        # Fallback: Simple truncation
        logger.warning("Falling back to simple truncation")
        keep_count = self.config.auto_keep_messages
        truncated = messages[-keep_count:]

        # Add truncation notice
        notice = HumanMessage(
            content=f"[Conversation truncated due to context limit. "
                    f"Original length: {len(messages)} messages]"
        )
        return [notice] + truncated
```

### Risk 7: Subagent Context Isolation

**Problem**: Subagents have their own middleware chain. Main agent compression doesn't affect subagents, but the reverse could cause issues.

**Solution**: Subagents inherit compact config but with stricter thresholds.

```python
# Subagent uses same middleware chain but with different config
SUBAGENT_COMPACT_CONFIG = CompactConfig(
    micro_enabled=True,
    micro_keep_recent=2,  # More aggressive
    auto_enabled=False,   # Disable auto-compact for subagents
    tool_enabled=False,   # No compact tool for subagents
)
```

---

## Layer 1: Micro Compact

### Purpose

Silently compress verbose tool result content every turn without losing the tool call history.

### How It Works

```
Before (5000 tokens):
┌─────────────────────────────────────────────────┐
│ ToolMessage: read_file                          │
│ Content: "def function1():                      │
│   ... (3000 lines of code) ...                  │
│ "                                               │
└─────────────────────────────────────────────────┘

After (5 tokens):
┌─────────────────────────────────────────────────┐
│ ToolMessage: read_file                          │
│ Content: "[Previous: used read_file]"           │
└─────────────────────────────────────────────────┘
```

### Algorithm (Optimized)

```python
def micro_compact(messages: list, state: ThreadState, config: CompactConfig) -> list:
    """
    Smart compression based on tool type, content, and scene.

    1. Detect current scene (code_writing, debugging, etc.)
    2. Get scene-specific compression strategy
    3. Identify state-critical messages (artifacts, uploads)
    4. Compress only safe tool results
    """
    scene = detect_scene_from_messages(messages)
    strategy = get_compact_strategy(scene)

    # Build tool_call_id -> tool_name mapping from AIMessages
    tool_name_map = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and hasattr(msg, 'tool_calls'):
            for tc in msg.tool_calls:
                tool_name_map[tc['id']] = tc['name']

    # Identify messages to preserve
    preserve_ids = _get_preserve_ids(messages, state, strategy)

    # Compress tool results
    compressed = list(messages)
    tool_results = [(idx, msg) for idx, msg in enumerate(messages)
                    if isinstance(msg, ToolMessage)]

    if len(tool_results) <= config.micro_keep_recent:
        return messages

    to_compress = tool_results[:-config.micro_keep_recent]

    for idx, tool_msg in to_compress:
        # Skip if in preserve list
        if id(tool_msg) in preserve_ids:
            continue

        tool_name = tool_name_map.get(tool_msg.tool_call_id, "unknown")
        content = str(tool_msg.content)

        # Apply smart compression logic
        if should_compress(tool_name, content, age=len(to_compress) - to_compress.index((idx, tool_msg))):
            compressed[idx] = ToolMessage(
                content=f"[Previous: used {tool_name}]",
                tool_call_id=tool_msg.tool_call_id,
                name=tool_msg.name,
            )

    return compressed
```

### Tool Compression Strategy

| Tool | Strategy | Reason |
|------|----------|--------|
| `bash` | SAFE | Command output usually one-time |
| `ls` | SAFE | Directory listing changes frequently |
| `write_file` | SAFE | Write confirmation not needed later |
| `edit_file` | SAFE | Edit confirmation not needed later |
| `read_file` | CAUTIOUS | May need to reference code later |
| `str_replace` | CAUTIOUS | May need to see what was replaced |
| `ask_clarification` | NEVER | Critical for understanding |

---

## Layer 2: Auto Compact

### Purpose

When the conversation exceeds a token threshold, save the full transcript and replace history with an LLM-generated summary.

### How It Works

```
Before (50,000+ tokens):
┌─────────────────────────────────────────────────┐
│ HumanMessage: "Help me build a REST API"        │
│ AIMessage: "I'll help you..."                   │
│ ToolMessage: bash output...                     │
│ ... (100+ messages) ...                         │
│ HumanMessage: "Now add authentication"          │
│ AIMessage: "Sure, I'll..."                      │
└─────────────────────────────────────────────────┘
         │
         ▼ [tokens > 50,000]
         │
         ▼ [1. Trigger memory update]
         │
         ▼ [2. Save transcript to thread dir]
         │
         ▼ [3. Generate LLM summary]
         │
After (~2,000 tokens):
┌─────────────────────────────────────────────────┐
│ HumanMessage: "[Compressed. Transcript:         │
│   .nexus-agent/threads/abc123/transcripts/...     │
│                                                 │
│   Summary:                                      │
│   1. Built REST API with Flask                  │
│   2. Implemented CRUD endpoints                 │
│   3. Added SQLite database                      │
│   4. Current task: Adding authentication"       │
│ AIMessage: "Understood. Continuing."            │
│ HumanMessage: "Now add authentication"          │
│ AIMessage: "Sure, I'll..."                      │
└─────────────────────────────────────────────────┘
```

### Algorithm (Optimized)

```python
async def auto_compact(messages: list, state: ThreadState, config: CompactConfig) -> list:
    """
    Compress with memory preservation and fallback.

    1. Check token threshold
    2. Trigger memory update (don't lose facts!)
    3. Save transcript to thread directory
    4. Generate summary with LLM (with fallback)
    5. Build compressed history
    """
    tokens = estimate_tokens(messages)
    if tokens <= config.auto_token_threshold:
        return messages

    logger.warning(f"[AutoCompact] Triggered: {tokens} tokens > {config.auto_token_threshold}")

    # Step 1: Force memory update before compression
    await self._trigger_memory_update(messages, state)

    # Step 2: Save transcript to thread directory
    thread_id = state.get("thread_id", "unknown")
    transcript_path = self._save_transcript(messages, thread_id)

    # Step 3: Generate summary with fallback
    try:
        summary = await self._generate_summary(messages, config)
    except Exception as e:
        logger.error(f"Summary generation failed: {e}")
        return self._fallback_truncate(messages, config)

    # Step 4: Build compressed history
    return self._build_compressed_history(summary, messages, transcript_path, config)

def _save_transcript(self, messages: list, thread_id: str) -> Path:
    """Save transcript to thread directory."""
    transcript_dir = get_paths().base_dir / ".nexus-agent" / "threads" / thread_id / "transcripts"
    transcript_dir.mkdir(parents=True, exist_ok=True)

    timestamp = int(time.time())
    transcript_path = transcript_dir / f"transcript_{timestamp}.jsonl"

    with open(transcript_path, "w", encoding="utf-8") as f:
        for msg in messages:
            msg_dict = {
                "role": getattr(msg, "type", "unknown"),
                "content": str(msg.content),
                "timestamp": datetime.utcnow().isoformat(),
            }
            f.write(json.dumps(msg_dict, ensure_ascii=False) + "\n")

    return transcript_path
```

### Summary Prompt Template (Enhanced)

```
You are summarizing a coding agent conversation for context continuity.

CONVERSATION:
{conversation}

Generate a structured summary with:

## Accomplished
- [List completed tasks with key details]

## Current State
- [Active task and progress]
- [Files currently being worked on]
- [Any blockers or issues]

## Key Decisions
- [Important technical decisions made]
- [Architecture choices]
- [Trade-offs considered]

## Context for Continuation
- [Critical code snippets or patterns]
- [Dependencies installed]
- [Configuration changes]

Keep summary under {max_tokens} tokens. Preserve technical accuracy.
```

---

## Layer 3: Compact Tool

### Purpose

Allow the model to proactively trigger compression when it "feels" the context is getting too long.

### Tool Definition

```python
@tool
def compact(focus: str = "", priority: str = "balanced") -> str:
    """Trigger conversation compression to reduce context size.

    Use this tool when:
    1. You notice the conversation is very long
    2. You're about to start a new major task
    3. You feel you might lose track of earlier context

    Args:
        focus: What to emphasize in the summary (e.g., "API design", "bug fixes")
        priority: Compression strategy - "aggressive" (smaller context),
                  "balanced" (default), or "conservative" (keep more context)

    Returns:
        Status message indicating compression result.
    """
    return json.dumps({
        "action": "compact_triggered",
        "focus": focus,
        "priority": priority,
        "status": "pending"
    })
```

### Priority Strategies

| Priority | keep_recent | preserve_tools | Use Case |
|----------|-------------|----------------|----------|
| aggressive | 3 | None | Starting fresh task |
| balanced | 10 | read_file | Default |
| conservative | 20 | read_file, bash | Debugging session |

---

## Configuration

### config.yaml

```yaml
# ============================================================================
# Context Compression Configuration (Three-Layer Strategy)
# ============================================================================

compact:
  # Layer 1: Micro Compact (every turn, silent)
  micro_enabled: true
  micro_keep_recent: 3
  micro_min_content_length: 100
  micro_smart_mode: true          # Enable scene-aware compression

  # Layer 2: Auto Compact (threshold triggered)
  auto_enabled: true
  auto_token_threshold: 50000
  auto_keep_messages: 10
  auto_transcript_dir: "threads/{thread_id}/transcripts"  # Thread-local storage
  auto_model_name: null
  auto_max_summary_tokens: 2000
  auto_fallback_enabled: true     # Enable fallback truncation

  # Layer 3: Compact Tool (model-initiated)
  tool_enabled: true

  # Scene-specific overrides (optional)
  scene_overrides:
    code_writing:
      micro_keep_recent: 5
      preserve_tools: ["read_file", "str_replace"]
    debugging:
      micro_keep_recent: 10
      preserve_tools: ["bash", "read_file"]
      preserve_errors: true
```

### Configuration Class

```python
class CompactConfig(BaseModel):
    # Layer 1: Micro Compact
    micro_enabled: bool = True
    micro_keep_recent: int = 3
    micro_min_content_length: int = 100
    micro_smart_mode: bool = True

    # Layer 2: Auto Compact
    auto_enabled: bool = True
    auto_token_threshold: int = 50000
    auto_keep_messages: int = 10
    auto_transcript_dir: str = "threads/{thread_id}/transcripts"
    auto_model_name: str | None = None
    auto_max_summary_tokens: int = 2000
    auto_fallback_enabled: bool = True

    # Layer 3: Compact Tool
    tool_enabled: bool = True

    # Scene-specific overrides
    scene_overrides: dict[str, dict] = Field(default_factory=dict)
```

---

## Implementation Plan

### File Structure

```
backend/
├── src/
│   ├── agents/
│   │   ├── lead_agent/
│   │   │   └── agent.py              # [MODIFY] Add middlewares
│   │   └── middlewares/
│   │       ├── micro_compact_middleware.py   # [NEW] Layer 1
│   │       └── auto_compact_middleware.py    # [NEW] Layer 2
│   ├── config/
│   │   └── compact_config.py         # [NEW] Configuration
│   └── tools/
│       └── builtins/
│           └── compact_tool.py       # [NEW] Layer 3 tool
├── tests/
│   ├── test_micro_compact.py         # [NEW] Layer 1 tests
│   └── test_auto_compact.py          # [NEW] Layer 2 tests
└── .nexus-agent/
    └── threads/
        └── {thread_id}/
            └── transcripts/          # [NEW] Thread-local transcript storage
```

### Middleware Execution Order

```
1. ThreadDataMiddleware       → Initialize thread directory
2. UploadsMiddleware          → Inject uploaded files
3. SandboxMiddleware          → Acquire sandbox
4. DanglingToolCallMiddleware → Fix dangling tool calls
5. MicroCompactMiddleware     → [Layer 1] Compress old tool results (smart mode)
6. AutoCompactMiddleware      → [Layer 2] Threshold-triggered compression
   ├── [memory update]        → Trigger MemoryMiddleware before compression
   ├── [save transcript]      → Save to thread directory
   └── [LLM summary]          → With fallback
7. TodoListMiddleware         → Task list management
8. TitleMiddleware            → Generate thread title
9. MemoryMiddleware           → Long-term memory update
10. ViewImageMiddleware       → Image injection
11. ClarificationMiddleware   → Clarification interception
```

---

## Testing Strategy

### Unit Tests

#### Layer 1: MicroCompactMiddleware

```python
class TestMicroCompact:
    def test_keep_recent_intact(self):
        """Last N tool results should remain unchanged."""
        pass

    def test_compress_old_results(self):
        """Old tool results should be compressed to placeholders."""
        pass

    def test_smart_mode_preserves_read_file(self):
        """In code_writing scene, read_file results should be preserved."""
        pass

    def test_error_messages_not_compressed(self):
        """Tool results containing errors should not be compressed."""
        pass

    def test_artifact_references_preserved(self):
        """Messages referencing artifacts should be preserved."""
        pass
```

#### Layer 2: AutoCompactMiddleware

```python
class TestAutoCompact:
    def test_no_trigger_below_threshold(self):
        """Should not trigger when tokens < threshold."""
        pass

    def test_trigger_above_threshold(self):
        """Should trigger when tokens > threshold."""
        pass

    def test_memory_update_before_compression(self):
        """Memory update should be triggered before compression."""
        pass

    def test_transcript_saved_to_thread_dir(self):
        """Transcript should be saved in thread directory."""
        pass

    def test_fallback_on_llm_failure(self):
        """Should fallback to truncation if LLM fails."""
        pass

    def test_state_preserved_after_compression(self):
        """artifacts, uploaded_files should be preserved."""
        pass
```

### Integration Tests

```python
class TestThreeLayerIntegration:
    def test_micro_compact_reduces_tokens(self):
        """Layer 1 should reduce token count gradually."""
        pass

    def test_auto_compact_triggers_at_threshold(self):
        """Layer 2 should trigger at configured threshold."""
        pass

    def test_compact_tool_triggers_compression(self):
        """Layer 3 tool should trigger Layer 2 logic."""
        pass

    def test_memory_extracted_before_compression(self):
        """Facts should be extracted before conversation is compressed."""
        pass

    def test_full_workflow_with_artifacts(self):
        """Verify artifacts are preserved through all layers."""
        pass
```

---

## Comparison with Alternatives

### vs. Simple Truncation

| Approach | Information Loss | Context Preservation | Cost |
|----------|-----------------|---------------------|------|
| Simple Truncation | High (hard cutoff) | None | Free |
| Three-Layer | Low (preserved in transcript) | High (summary) | One LLM call |

### vs. LangChain SummarizationMiddleware

| Feature | SummarizationMiddleware | Three-Layer |
|---------|------------------------|-------------|
| Tool result compression | No | Yes (Layer 1, smart mode) |
| Transcript archival | No | Yes (thread-local) |
| Model-initiated | No | Yes (Layer 3) |
| Scene-aware | No | Yes |
| Memory integration | No | Yes |
| Fallback mechanism | No | Yes |

---

## Key Insights for Interviews

### 1. Progressive Compression Philosophy

> "The agent can forget strategically and keep working forever."

- Not all context is equally important
- Recent context > Old context
- Summary > Raw transcript
- Archive > Delete

### 2. Information Preservation

- **Layer 1**: Preserves tool call structure (what was done)
- **Layer 2**: Preserves semantic meaning (what was accomplished)
- **Transcript**: Preserves full history (audit trail)
- **Memory Integration**: Facts extracted before compression

### 3. Scene-Aware Intelligence

- Different scenarios need different strategies
- Code writing preserves file reads
- Debugging preserves error logs
- Learning allows aggressive compression

### 4. Cost-Effectiveness

- Layer 1: **Free** (string manipulation only)
- Layer 2/3: **One LLM call** per compression
- Compression ratio: **~25:1** (50k tokens → 2k tokens)
- Fallback: **Free** (simple truncation)

### 5. Robustness

- Memory update before compression
- LLM failure fallback
- State consistency preservation
- Thread-local transcript storage

---

## References

- [LangChain Summarization Middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in#summarization)
- [Ebbinghaus Forgetting Curve](https://en.wikipedia.org/wiki/Forgetting_curve) - Theoretical basis for memory decay
- [Anthropic Context Windows](https://docs.anthropic.com/claude/docs/context-windows) - Understanding token limits
- [NexusAgent Memory System](../memory_retrieval_optimization.md) - Scene detection and retrieval
