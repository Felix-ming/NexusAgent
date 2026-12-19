"""Configuration for memory mechanism."""

from pydantic import BaseModel, Field


class MemoryConfig(BaseModel):
    """Configuration for global memory mechanism."""

    enabled: bool = Field(
        default=True,
        description="Whether to enable memory mechanism",
    )
    storage_path: str = Field(
        default="",
        description=(
            "Path to store memory data. "
            "If empty, defaults to `{base_dir}/memory.json` (see Paths.memory_file). "
            "Absolute paths are used as-is. "
            "Relative paths are resolved against `Paths.base_dir` "
            "(not the backend working directory). "
            "Note: if you previously set this to `.nexus-agent/memory.json`, "
            "the file will now be resolved as `{base_dir}/.nexus-agent/memory.json`; "
            "migrate existing data or use an absolute path to preserve the old location."
        ),
    )
    debounce_seconds: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Seconds to wait before processing queued updates (debounce)",
    )
    model_name: str | None = Field(
        default=None,
        description="Model name to use for memory updates (None = use default model)",
    )
    max_facts: int = Field(
        default=100,
        ge=10,
        le=500,
        description="Maximum number of facts to store",
    )
    fact_confidence_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for storing facts",
    )
    injection_enabled: bool = Field(
        default=True,
        description="Whether to inject memory into system prompt",
    )
    max_injection_tokens: int = Field(
        default=2000,
        ge=100,
        le=8000,
        description="Maximum tokens to use for memory injection",
    )

    # ------------------------------------------------------------------
    # Decay configuration
    # ------------------------------------------------------------------
    decay_enabled: bool = Field(
        default=True,
        description="Whether to enable memory decay (fact expiry and score decay)",
    )
    decay_min_score_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Facts with decay score below this threshold are removed",
    )
    decay_half_life_temporary: float = Field(
        default=14.0,
        ge=1.0,
        le=365.0,
        description="Half-life in days for temporary facts (goal/behavior)",
    )
    decay_half_life_episodic: float = Field(
        default=30.0,
        ge=1.0,
        le=365.0,
        description="Half-life in days for episodic facts (knowledge/events)",
    )
    top_of_mind_expiry_days: int = Field(
        default=7,
        ge=1,
        le=90,
        description="Days before topOfMind summary is auto-cleared if not updated",
    )

    # ------------------------------------------------------------------
    # Injection configuration
    # ------------------------------------------------------------------
    injection_skip_trivial: bool = Field(
        default=True,
        description="Skip memory injection for trivial messages (greetings, short ack)",
    )

    # ------------------------------------------------------------------
    # Concurrency configuration
    # ------------------------------------------------------------------
    enable_write_lock: bool = Field(
        default=True,
        description="Enable threading lock for concurrent write safety",
    )

    # ------------------------------------------------------------------
    # Periodic cleanup configuration
    # ------------------------------------------------------------------
    periodic_cleanup_enabled: bool = Field(
        default=True,
        description="Whether to enable periodic decay cleanup task",
    )
    periodic_cleanup_interval_hours: int = Field(
        default=24,
        ge=1,
        le=168,
        description="Hours between periodic decay cleanup runs (default: 24 hours)",
    )

    # ------------------------------------------------------------------
    # Retrieval optimization configuration
    # ------------------------------------------------------------------
    retrieval_hybrid_enabled: bool = Field(
        default=True,
        description="Enable hybrid matching (keyword + category + decay) for retrieval",
    )
    retrieval_keyword_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Weight for keyword matching score in hybrid retrieval",
    )
    retrieval_category_weight: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Weight for category relevance score in hybrid retrieval",
    )
    retrieval_decay_weight: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Weight for decay score in hybrid retrieval",
    )
    retrieval_min_score: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Minimum relevance score for facts to be included",
    )
    retrieval_min_facts: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Minimum number of facts to inject (fallback to top decay)",
    )
    retrieval_max_keywords: int = Field(
        default=20,
        ge=5,
        le=50,
        description="Maximum keywords to extract from context",
    )
    retrieval_synonym_expansion: bool = Field(
        default=True,
        description="Enable synonym expansion for keyword matching",
    )


# Global configuration instance
_memory_config: MemoryConfig = MemoryConfig()


def get_memory_config() -> MemoryConfig:
    """Get the current memory configuration."""
    return _memory_config


def set_memory_config(config: MemoryConfig) -> None:
    """Set the memory configuration."""
    global _memory_config
    _memory_config = config


def load_memory_config_from_dict(config_dict: dict) -> None:
    """Load memory configuration from a dictionary."""
    global _memory_config
    _memory_config = MemoryConfig(**config_dict)
