"""Layer 1: Micro Compact Middleware.

Silently compresses old tool_result content every turn.
Replaces verbose tool outputs with concise placeholders like:
"[Previous: used {tool_name}]"

This preserves the tool call history while dramatically reducing token count.
"""

import logging
from collections.abc import Awaitable, Callable
from typing import Any, override

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelCallResult, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agents.memory.retrieval import SceneType, detect_scene
from src.config.compact_config import (
    CompactConfig,
    get_compact_config,
    get_tool_compact_strategy,
)

logger = logging.getLogger(__name__)


def _estimate_tokens(messages: list) -> int:
    """Rough token estimation: ~4 chars per token."""
    total_chars = sum(len(str(msg.content)) for msg in messages)
    return total_chars // 4


def _detect_scene_from_messages(messages: list) -> SceneType:
    """Detect scene from recent messages."""
    # Get recent human messages for scene detection
    recent_text = ""
    for msg in messages[-10:]:
        if isinstance(msg, HumanMessage):
            recent_text += str(msg.content) + " "

    if recent_text.strip():
        return detect_scene(recent_text)
    return SceneType.GENERAL


def _get_scene_strategy(config: CompactConfig, scene: SceneType) -> dict[str, Any]:
    """Get scene-specific compression strategy."""
    scene_name = scene.value
    overrides = config.scene_overrides.get(scene_name, {})
    return {
        "micro_keep_recent": overrides.get("micro_keep_recent", config.micro_keep_recent),
        "preserve_tools": set(overrides.get("preserve_tools", [])),
        "preserve_errors": overrides.get("preserve_errors", False),
    }


def _contains_error(content: str) -> bool:
    """Check if content contains error indicators."""
    error_indicators = [
        "error:", "exception:", "failed:", "traceback",
        "错误", "异常", "失败", "error:", "exception:",
    ]
    content_lower = content.lower()
    return any(ind in content_lower for ind in error_indicators)


class MicroCompactMiddleware(AgentMiddleware[AgentState]):
    """Compresses old tool_result content to reduce token usage.

    Workflow:
    1. Detect current scene (code_writing, debugging, etc.)
    2. Get scene-specific compression strategy
    3. Build tool_call_id -> tool_name mapping
    4. Keep last N tool results intact
    5. Replace older tool_result content with "[Previous: used {tool_name}]"

    This preserves the tool call history while dramatically reducing token count.
    """

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        config = get_compact_config()
        if not config.micro_enabled:
            return handler(request)

        compressed = self._compress_tool_results(request.messages, config)
        if compressed is not None:
            request = request.override(messages=compressed)
        return handler(request)

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        config = get_compact_config()
        if not config.micro_enabled:
            return await handler(request)

        compressed = self._compress_tool_results(request.messages, config)
        if compressed is not None:
            request = request.override(messages=compressed)
        return await handler(request)

    def _compress_tool_ results(
        self,
        messages: list,
        config: CompactConfig,
    ) -> list | None:
        """Compress old tool results, return None if no compression needed."""
        # 1. Collect all ToolMessage positions
        tool_results: list[tuple[int, ToolMessage]] = []
        for idx, msg in enumerate(messages):
            if isinstance(msg, ToolMessage):
                tool_results.append((idx, msg))

        if len(tool_results) <= config.micro_keep_recent:
            return None  # Not enough tool results to compress

        # 2. Get scene-specific strategy (if smart mode enabled)
        preserve_tools: set[str] = set()
        preserve_errors = False
        keep_recent = config.micro_keep_recent

        if config.micro_smart_mode:
            scene = _detect_scene_from_messages(messages)
            strategy = _get_scene_strategy(config, scene)
            preserve_tools = strategy["preserve_tools"]
            preserve_errors = strategy["preserve_errors"]
            keep_recent = strategy["micro_keep_recent"]

        # 3. Build tool_call_id -> tool_name mapping from AIMessages
        tool_name_map: dict[str, str] = {}
        for msg in messages:
            if isinstance(msg, AIMessage):
                tool_calls = getattr(msg, "tool_calls", None) or []
                for tc in tool_calls:
                    tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                    tc_name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "unknown")
                    if tc_id:
                        tool_name_map[tc_id] = tc_name

        # 4. Identify which tool results to compress (all except last N)
        to_compress = tool_results[:-keep_recent] if keep_recent < len(tool_results) else []

        if not to_compress:
            return None

        # 5. Build compressed message list
        compressed = list(messages)
        compressed_count = 0

        for idx, tool_msg in to_compress:
            content = str(tool_msg.content)

            # Skip if content is too short
            if len(content) < config.micro_min_content_length:
                continue

            # Get tool name
            tool_name = tool_name_map.get(tool_msg.tool_call_id, tool_msg.name or "unknown")

            # Check if should preserve based on strategy
            strategy = get_tool_compact_strategy(tool_name)

            if strategy == "never":
                continue

            if strategy == "cautious":
                # Only compress if very large AND old
                age = len(to_compress) - to_compress.index((idx, tool_msg))
                if len(content) < 5000 or age < 5:
                    continue
                # Preserve if in scene's preserve list
                if tool_name in preserve_tools:
                    continue

            # Preserve error messages if configured
            if preserve_errors and _contains_error(content):
                continue

            # Compress!
            compressed[idx] = ToolMessage(
                content=f"[Previous: used {tool_name}]",
                tool_call_id=tool_msg.tool_call_id,
                name=tool_msg.name,
            )
            compressed_count += 1

        if compressed_count > 0:
            before_tokens = _estimate_tokens(messages)
            after_tokens = _estimate_tokens(compressed)
            logger.debug(
                f"[MicroCompact] Compressed {compressed_count} tool results, "
                f"tokens: {before_tokens} -> {after_tokens} (-{before_tokens - after_tokens})"
            )
            return compressed

        return None
