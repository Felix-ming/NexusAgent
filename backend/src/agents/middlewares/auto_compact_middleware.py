"""Layer 2: Auto Compact Middleware.

Triggers when token count exceeds threshold:
1. Save full transcript to thread directory
2. Call LLM to generate summary
3. Replace message history with summary

Features:
- Thread-local transcript storage
- Fallback to simple truncation on LLM failure

Design Note: Memory extraction is handled separately by MemoryMiddleware.
Transcript files preserve full conversation for audit and offline processing.
"""

import json
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import override

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelCallResult, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.config.compact_config import CompactConfig, get_compact_config
from src.config.paths import get_paths
from src.models import create_chat_model

logger = logging.getLogger(__name__)

# Summary prompt template
SUMMARY_PROMPT = """You are summarizing a coding agent conversation for context continuity.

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
Be concise but preserve critical details for continuing the work."""


def _estimate_tokens(messages: list) -> int:
    """Rough token estimation: ~4 chars per token."""
    total_chars = sum(len(str(msg.content)) for msg in messages)
    return total_chars // 4


class AutoCompactMiddleware(AgentMiddleware[AgentState]):
    """Auto-triggers conversation compression when token threshold exceeded.

    Workflow:
    1. Estimate token count before each model call
    2. If tokens > threshold:
       a. (Optional) Trigger memory update
       b. Save full transcript to thread directory
       c. Generate summary via LLM (with fallback)
       d. Replace history with summary message pair
    """

    def __init__(self):
        self._model = None

    def _get_model(self, config: CompactConfig):
        """Get the model for summarization."""
        if self._model is None:
            self._model = create_chat_model(
                name=config.auto_model_name,
                thinking_enabled=False,
            )
        return self._model

    def _get_transcript_dir(self, thread_id: str) -> Path:
        """Get transcript directory for a thread."""
        config = get_compact_config()
        base_dir = get_paths().base_dir

        # Support {thread_id} placeholder in path
        transcript_dir = config.auto_transcript_dir.replace("{thread_id}", thread_id)

        # If path starts with ., make it relative to base_dir
        if transcript_dir.startswith("."):
            return base_dir / transcript_dir

        return Path(transcript_dir)

    def _save_transcript(self, messages: list, thread_id: str) -> Path:
        """Save full conversation transcript to disk."""
        transcript_dir = self._get_transcript_dir(thread_id)
        transcript_dir.mkdir(parents=True, exist_ok=True)

        timestamp = int(time.time())
        transcript_path = transcript_dir / f"transcript_{timestamp}.jsonl"

        with open(transcript_path, "w", encoding="utf-8") as f:
            for msg in messages:
                msg_dict = {
                    "role": getattr(msg, "type", "unknown"),
                    "content": str(msg.content),
                    "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                }
                # Add tool_call_id for ToolMessages
                if isinstance(msg, ToolMessage):
                    msg_dict["tool_call_id"] = msg.tool_call_id
                    msg_dict["tool_name"] = msg.name
                f.write(json.dumps(msg_dict, ensure_ascii=False) + "\n")

        logger.info(f"[AutoCompact] Transcript saved: {transcript_path}")
        return transcript_path

    def _generate_summary(self, messages: list, config: CompactConfig) -> str:
        """Call LLM to generate conversation summary."""
        # Serialize messages for prompt
        conversation_parts = []
        for msg in messages:
            role = getattr(msg, "type", "unknown")
            content = str(msg.content)
            # Truncate very long content
            if len(content) > 2000:
                content = content[:2000] + "... (truncated)"
            conversation_parts.append(f"[{role}]: {content}")

        conversation_text = "\n\n".join(conversation_parts)

        # Limit total size
        if len(conversation_text) > 80000:
            conversation_text = conversation_text[:80000] + "\n... (earlier messages truncated)"

        prompt = SUMMARY_PROMPT.format(
            conversation=conversation_text,
            max_tokens=config.auto_max_summary_tokens,
        )

        model = self._get_model(config)
        response = model.invoke(prompt)
        return str(response.content)[:config.auto_max_summary_tokens * 4]  # Rough char limit

    def _fallback_truncate(self, messages: list, config: CompactConfig) -> list:
        """Fallback to simple truncation if LLM fails."""
        logger.warning("[AutoCompact] Falling back to simple truncation")

        keep_count = config.auto_keep_messages
        truncated = list(messages[-keep_count:])

        # Add truncation notice
        notice = HumanMessage(
            content=f"[Conversation truncated due to context limit. Original length: {len(messages)} messages]"
        )
        return [notice] + truncated

    def _build_compressed_history(
        self,
        summary: str,
        messages: list,
        transcript_path: Path,
        config: CompactConfig,
    ) -> list:
        """Build compressed message history."""
        # Create summary message pair
        summary_msg = HumanMessage(
            content=f"[Conversation compressed. Transcript: {transcript_path.name}]\n\n{summary}"
        )
        ack_msg = AIMessage(
            content="Understood. I have the context from the summary. Continuing."
        )

        # Keep recent messages
        keep_count = config.auto_keep_messages
        recent_messages = list(messages[-keep_count:]) if len(messages) > keep_count else []

        return [summary_msg, ack_msg] + recent_messages

    def _compact_messages(self, messages: list, state: dict, config: CompactConfig) -> list:
        """Perform the compact operation."""
        thread_id = state.get("thread_id", "unknown")

        # Step 1: Save transcript (preserves full conversation for audit)
        transcript_path = self._save_transcript(messages, thread_id)

        # Step 2: Generate summary with fallback
        try:
            summary = self._generate_summary(messages, config)
        except Exception as e:
            logger.error(f"[AutoCompact] Summary generation failed: {e}")
            if config.auto_fallback_enabled:
                return self._fallback_truncate(messages, config)
            raise

        # Step 3: Build compressed history
        return self._build_compressed_history(summary, messages, transcript_path, config)

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        config = get_compact_config()
        if not config.auto_enabled:
            return handler(request)

        tokens = _estimate_tokens(request.messages)
        if tokens <= config.auto_token_threshold:
            return handler(request)

        logger.warning(
            f"[AutoCompact] Triggered: {tokens} tokens > {config.auto_token_threshold} threshold"
        )

        # Get state from request
        state = getattr(request, "state", {}) or {}

        compressed = self._compact_messages(request.messages, state, config)
        request = request.override(messages=compressed)
        return handler(request)

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        config = get_compact_config()
        if not config.auto_enabled:
            return await handler(request)

        tokens = _estimate_tokens(request.messages)
        if tokens <= config.auto_token_threshold:
            return await handler(request)

        logger.warning(
            f"[AutoCompact] Triggered: {tokens} tokens > {config.auto_token_threshold} threshold"
        )

        # Get state from request
        state = getattr(request, "state", {}) or {}

        compressed = self._compact_messages(request.messages, state, config)
        request = request.override(messages=compressed)
        return await handler(request)
