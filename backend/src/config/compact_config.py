"""Configuration for three-layer context compression strategy."""

from typing import Literal

from pydantic import BaseModel, Field


class SceneCompactOverride(BaseModel):
    """Scene-specific compression overrides."""

    micro_keep_recent: int | None = None
    preserve_tools: list[str] | None = None
    preserve_errors: bool | None = None


class CompactConfig(BaseModel):
    """Configuration for three-layer context compression strategy.

    This implements a progressive compression pipeline:
    - Layer 1 (micro_compact): Silent compression of old tool results every turn
    - Layer 2 (auto_compact): Threshold-triggered full conversation compression
    - Layer 3 (compact tool): Model-initiated compression via tool call
    """

    # =========================================================================
    # Layer 1: Micro Compact (every turn, silent)
    # =========================================================================
    micro_enabled: bool = Field(
        default=True,
        description="Enable Layer 1: micro_compact for tool result compression",
    )
    micro_keep_recent: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of recent tool results to keep intact",
    )
    micro_min_content_length: int = Field(
        default=100,
        ge=50,
        description="Minimum content length (chars) to trigger compression",
    )
    micro_smart_mode: bool = Field(
        default=True,
        description="Enable scene-aware smart compression",
    )

    # =========================================================================
    # Layer 2: Auto Compact (threshold triggered)
    # =========================================================================
    auto_enabled: bool = Field(
        default=True,
        description="Enable Layer 2: auto_compact when threshold exceeded",
    )
    auto_token_threshold: int = Field(
        default=50000,
        ge=10000,
        le=200000,
        description="Token threshold to trigger auto_compact",
    )
    auto_keep_messages: int = Field(
        default=10,
        ge=5,
        le=30,
        description="Number of recent messages to preserve during compact",
    )
    auto_transcript_dir: str = Field(
        default=".transcripts",
        description="Directory to save conversation transcripts (relative to base_dir or {thread_id} placeholder)",
    )
    auto_model_name: str | None = Field(
        default=None,
        description="Model for summarization (None = use default lightweight model)",
    )
    auto_max_summary_tokens: int = Field(
        default=2000,
        ge=500,
        le=4000,
        description="Max tokens for generated summary",
    )
    auto_fallback_enabled: bool = Field(
        default=True,
        description="Enable fallback to simple truncation if LLM fails",
    )

    # =========================================================================
    # Layer 3: Compact Tool (model-initiated)
    # =========================================================================
    tool_enabled: bool = Field(
        default=True,
        description="Enable compact tool for model-initiated compression",
    )

    # =========================================================================
    # Scene-specific overrides
    # =========================================================================
    scene_overrides: dict[str, dict] = Field(
        default_factory=lambda: {
            "code_writing": {
                "micro_keep_recent": 5,
                "preserve_tools": ["read_file", "str_replace"],
            },
            "debugging": {
                "micro_keep_recent": 10,
                "preserve_tools": ["bash", "read_file"],
                "preserve_errors": True,
            },
        },
        description="Scene-specific compression strategy overrides",
    )


# Tool compression categories
COMPACT_STRATEGY_SAFE: frozenset[str] = frozenset([
    "bash", "ls", "write_file", "edit_file", "present_files", "task"
])

COMPACT_STRATEGY_CAUTIOUS: frozenset[str] = frozenset([
    "read_file", "str_replace", "view_image"
])

COMPACT_STRATEGY_NEVER: frozenset[str] = frozenset([
    "ask_clarification", "write_todos"
])


def get_tool_compact_strategy(tool_name: str) -> Literal["safe", "cautious", "never"]:
    """Get compression strategy for a tool.

    Args:
        tool_name: Name of the tool.

    Returns:
        Strategy: "safe" (always compress), "cautious" (smart compress), "never" (preserve)
    """
    if tool_name in COMPACT_STRATEGY_NEVER:
        return "never"
    if tool_name in COMPACT_STRATEGY_CAUTIOUS:
        return "cautious"
    return "safe"


# Global configuration instance
_compact_config: CompactConfig = CompactConfig()


def get_compact_config() -> CompactConfig:
    """Get the current compact configuration."""
    return _compact_config


def set_compact_config(config: CompactConfig) -> None:
    """Set the compact configuration."""
    global _compact_config
    _compact_config = config


def load_compact_config_from_dict(config_dict: dict) -> None:
    """Load compact configuration from a dictionary."""
    global _compact_config
    _compact_config = CompactConfig(**config_dict)
