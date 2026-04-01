"""Middleware to detect and break repetitive tool call loops."""

import hashlib
import json
import logging
from typing import override

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.runtime import Runtime

logger = logging.getLogger(__name__)

# Default thresholds
DEFAULT_WARN_THRESHOLD = 3
DEFAULT_HARD_LIMIT = 5
DEFAULT_WINDOW_SIZE = 20

# Warning messages
WARNING_MESSAGE_CN = "你似乎在重复执行相同的操作。请尝试换一种方法，或者基于现有信息给出回答。"
WARNING_MESSAGE_EN = "You seem to be repeating the same operation. Please try a different approach or provide an answer based on the information you have."

HARD_STOP_MESSAGE_CN = "检测到重复操作已达上限。请立即使用现有信息总结回答，不要再调用工具。"
HARD_STOP_MESSAGE_EN = "Repetitive operations detected. Please summarize with available information immediately. Do not make any more tool calls."


def _get_warning_message(is_chinese: bool) -> str:
    """Get warning message based on language preference."""
    return WARNING_MESSAGE_CN if is_chinese else WARNING_MESSAGE_EN


def _get_hard_stop_message(is_chinese: bool) -> str:
    """Get hard stop message based on language preference."""
    return HARD_STOP_MESSAGE_CN if is_chinese else HARD_STOP_MESSAGE_EN


class LoopDetectionMiddleware(AgentMiddleware[AgentState]):
    """Detects and breaks repetitive tool call loops.

    When an LLM gets stuck calling the same tools with the same arguments
    repeatedly, this middleware:

    1. Tracks recent tool calls in a per-thread sliding window
    2. Hashes tool calls (name + args) to detect repetitions
    3. After `warn_threshold` repetitions: injects a SystemMessage warning
    4. After `hard_limit` repetitions: strips tool_calls, forcing text output

    This prevents infinite loops and token waste while allowing the agent
    to gracefully degrade to partial results.

    Args:
        warn_threshold: Number of repeated calls before warning (default: 3)
        hard_limit: Number of repeated calls before hard stop (default: 5)
        window_size: Size of sliding window for detection (default: 20)
    """

    def __init__(
        self,
        warn_threshold: int = DEFAULT_WARN_THRESHOLD,
        hard_limit: int = DEFAULT_HARD_LIMIT,
        window_size: int = DEFAULT_WINDOW_SIZE,
    ):
        super().__init__()
        self.warn_threshold = warn_threshold
        self.hard_limit = hard_limit
        self.window_size = window_size
        # Per-thread call history: thread_id -> list of hashes
        self._call_history: dict[str, list[str]] = {}

    def _hash_tool_calls(self, tool_calls: list[dict]) -> str:
        """Generate a unique hash for a set of tool calls.

        Args:
            tool_calls: List of tool call dictionaries with 'name' and 'args'

        Returns:
            MD5 hash string representing the tool calls
        """
        # Sort by tool name for consistent ordering, then serialize
        normalized = []
        for tc in tool_calls:
            normalized.append({
                "name": tc.get("name", ""),
                "args": tc.get("args", {}),
            })
        normalized.sort(key=lambda x: x["name"])

        content = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
        return hashlib.md5(content.encode()).hexdigest()

    def _get_thread_id(self, runtime: Runtime) -> str:
        """Get thread ID from runtime context.

        Args:
            runtime: LangGraph runtime

        Returns:
            Thread ID string, or "default" if not found
        """
        return runtime.context.get("thread_id", "default")

    def _detect_loop(self, thread_id: str, call_hash: str) -> int:
        """Detect if current call is part of a loop.

        Args:
            thread_id: Thread identifier
            call_hash: Hash of current tool calls

        Returns:
            Number of times this hash appears in the recent window
        """
        if thread_id not in self._call_history:
            self._call_history[thread_id] = []

        history = self._call_history[thread_id]

        # Add current hash
        history.append(call_hash)

        # Maintain window size
        if len(history) > self.window_size:
            history.pop(0)

        # Count occurrences of current hash in window
        return history.count(call_hash)

    def _contains_chinese(self, text: str) -> bool:
        """Check if text contains Chinese characters."""
        return any("\u4e00" <= char <= "\u9fff" for char in text)

    def _detect_language(self, state: AgentState) -> bool:
        """Detect if the conversation is in Chinese.

        Args:
            state: Current agent state

        Returns:
            True if Chinese is detected, False otherwise
        """
        messages = state.get("messages", [])
        # Check last few messages for Chinese content
        for msg in reversed(messages[-5:]):
            content = getattr(msg, "content", "")
            if isinstance(content, str) and content:
                return self._contains_chinese(content)
        return False

    def _detect_loop_and_handle(self, state: AgentState, runtime: Runtime) -> dict | None:
        """Main detection and handling logic.

        Args:
            state: Current agent state
            runtime: LangGraph runtime

        Returns:
            State updates dict or None if no action needed
        """
        messages = state.get("messages", [])
        if not messages:
            return None

        last_msg = messages[-1]

        # Only process AI messages
        if getattr(last_msg, "type", None) != "ai":
            return None

        tool_calls = getattr(last_msg, "tool_calls", None)
        if not tool_calls:
            # No tool calls, clear history for this thread
            thread_id = self._get_thread_id(runtime)
            self._call_history[thread_id] = []
            return None

        # Generate hash for current tool calls
        call_hash = self._hash_tool_calls(tool_calls)
        thread_id = self._get_thread_id(runtime)

        # Detect loop
        repeat_count = self._detect_loop(thread_id, call_hash)

        is_chinese = self._detect_language(state)

        # Hard stop: strip tool calls and force text output
        if repeat_count >= self.hard_limit:
            logger.warning(
                f"[LoopDetection] Thread {thread_id}: Hard stop triggered after "
                f"{repeat_count} repeated calls (hash: {call_hash[:8]})"
            )

            # Create new AIMessage without tool_calls
            updated_msg = last_msg.model_copy(update={"tool_calls": []})

            # Inject hard stop message
            warning_msg = SystemMessage(content=_get_hard_stop_message(is_chinese))

            return {"messages": [warning_msg, updated_msg]}

        # Warning: inject hint to break loop
        if repeat_count >= self.warn_threshold:
            logger.info(
                f"[LoopDetection] Thread {thread_id}: Warning triggered after "
                f"{repeat_count} repeated calls (hash: {call_hash[:8]})"
            )

            warning_msg = SystemMessage(content=_get_warning_message(is_chinese))
            return {"messages": [warning_msg]}

        return None

    @override
    def after_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        """Sync version of loop detection."""
        return self._detect_loop_and_handle(state, runtime)

    @override
    async def aafter_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        """Async version of loop detection."""
        return self._detect_loop_and_handle(state, runtime)
