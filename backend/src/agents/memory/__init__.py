"""Memory module for NexusAgent.

This module provides a global memory mechanism that:
- Stores user context and conversation history in memory.json
- Uses LLM to summarize and extract facts from conversations
- Implements memory decay (fact expiry + score decay) with recall reinforcement
- Injects relevant memory into system prompts for personalized responses

Architecture:
- decay.py: MemoryDecayEngine (pure algorithm, no I/O)
- updater.py: MemoryUpdater (orchestration + write lock for concurrency)
- prompt.py: Formatting and conditional injection
- queue.py: Debounce queue for async updates
- retrieval.py: Hybrid matching retrieval optimization
"""

from src.agents.memory.decay import (
    DecayMetrics,
    MemoryDecayEngine,
    VALIDITY_EPISODIC,
    VALIDITY_PERMANENT,
    VALIDITY_TEMPORARY,
    get_decay_metrics,
)
from src.agents.memory.prompt import (
    FACT_EXTRACTION_PROMPT,
    MEMORY_UPDATE_PROMPT,
    format_conversation_for_update,
    format_memory_for_injection,
    should_inject_memory,
)
from src.agents.memory.queue import (
    ConversationContext,
    MemoryUpdateQueue,
    get_memory_queue,
    reset_memory_queue,
)
from src.agents.memory.retrieval import (
    SceneType,
    calculate_category_score,
    calculate_combined_score,
    calculate_decay_score,
    calculate_keyword_score,
    detect_scene,
    expand_keywords,
    extract_keywords,
    format_memory_with_relevance,
    retrieve_relevant_facts,
    tokenize,
)
from src.agents.memory.updater import (
    MemoryUpdater,
    get_memory_data,
    record_facts_access,
    reload_memory_data,
    run_periodic_decay_cleanup,
    start_periodic_cleanup,
    stop_periodic_cleanup,
    update_memory_from_conversation,
)

__all__ = [
    # Decay engine
    "MemoryDecayEngine",
    "VALIDITY_PERMANENT",
    "VALIDITY_TEMPORARY",
    "VALIDITY_EPISODIC",
    "DecayMetrics",
    "get_decay_metrics",
    # Prompt utilities
    "MEMORY_UPDATE_PROMPT",
    "FACT_EXTRACTION_PROMPT",
    "format_memory_for_injection",
    "format_conversation_for_update",
    "should_inject_memory",
    # Queue
    "ConversationContext",
    "MemoryUpdateQueue",
    "get_memory_queue",
    "reset_memory_queue",
    # Updater
    "MemoryUpdater",
    "get_memory_data",
    "reload_memory_data",
    "update_memory_from_conversation",
    "record_facts_access",
    # Periodic cleanup
    "run_periodic_decay_cleanup",
    "start_periodic_cleanup",
    "stop_periodic_cleanup",
    # Retrieval optimization
    "SceneType",
    "tokenize",
    "extract_keywords",
    "expand_keywords",
    "detect_scene",
    "calculate_keyword_score",
    "calculate_category_score",
    "calculate_decay_score",
    "calculate_combined_score",
    "retrieve_relevant_facts",
    "format_memory_with_relevance",
]
