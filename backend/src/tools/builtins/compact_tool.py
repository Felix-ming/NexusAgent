"""Layer 3: Compact Tool.

Allows the model to proactively trigger conversation compression.
The model can call this tool when it "feels" the context is getting too long.
"""

import json
from typing import Literal

from langchain_core.tools import tool

from src.config.compact_config import get_compact_config


PriorityType = Literal["aggressive", "balanced", "conservative"]


# Priority strategies configuration
PRIORITY_STRATEGIES: dict[PriorityType, dict] = {
    "aggressive": {
        "keep_recent": 3,
        "preserve_tools": [],
        "description": "Smaller context, start fresh",
    },
    "balanced": {
        "keep_recent": 10,
        "preserve_tools": ["read_file"],
        "description": "Default balanced approach",
    },
    "conservative": {
        "keep_recent": 20,
        "preserve_tools": ["read_file", "bash"],
        "description": "Keep more context for debugging",
    },
}


@tool
def compact(
    focus: str = "",
    priority: PriorityType = "balanced",
) -> str:
    """Trigger conversation compression to reduce context size.

    Use this tool when:
    1. You notice the conversation is very long and performance is degrading
    2. You're about to start a new major task and want a clean slate
    3. You feel you might lose track of earlier context
    4. You've completed a major task and want to archive the history

    Args:
        focus: What to emphasize in the summary. Examples:
               - "API design decisions" - Focus on architectural choices
               - "bug fixes" - Focus on debugging context
               - "file structure" - Focus on codebase organization
               - "" (empty) - General summary
        priority: Compression strategy:
                  - "aggressive": Smaller context, keep only 3 recent messages
                  - "balanced": Default, keep 10 recent messages (recommended)
                  - "conservative": Keep 20 recent messages for debugging

    Returns:
        JSON string with compression status and configuration.
    """
    config = get_compact_config()
    if not config.tool_enabled:
        return json.dumps({
            "status": "disabled",
            "message": "Compact tool is disabled in configuration.",
        })

    # Get strategy configuration
    strategy = PRIORITY_STRATEGIES.get(priority, PRIORITY_STRATEGIES["balanced"])

    return json.dumps({
        "status": "pending",
        "action": "compact_triggered",
        "focus": focus or "general",
        "priority": priority,
        "strategy": {
            "keep_recent": strategy["keep_recent"],
            "preserve_tools": strategy["preserve_tools"],
        },
        "message": (
            f"Compression requested with priority='{priority}'. "
            f"Focus area: '{focus or 'general'}'. "
            f"Will keep {strategy['keep_recent']} recent messages. "
            f"Compression will occur on next turn."
        ),
    })


@tool
def compact_status() -> str:
    """Get current compression status and configuration.

    Returns:
        JSON string with compression configuration and statistics.
    """
    config = get_compact_config()

    return json.dumps({
        "layer1_micro": {
            "enabled": config.micro_enabled,
            "keep_recent": config.micro_keep_recent,
            "smart_mode": config.micro_smart_mode,
        },
        "layer2_auto": {
            "enabled": config.auto_enabled,
            "threshold": config.auto_token_threshold,
            "keep_messages": config.auto_keep_messages,
        },
        "layer3_tool": {
            "enabled": config.tool_enabled,
        },
        "strategies": {
            name: {
                "keep_recent": strat["keep_recent"],
                "description": strat["description"],
            }
            for name, strat in PRIORITY_STRATEGIES.items()
        },
    })
