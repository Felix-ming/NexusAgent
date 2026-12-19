"""Memory API router for retrieving and managing global memory data."""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from src.agents.memory.decay import DecayMetrics, get_decay_metrics
from src.agents.memory.updater import get_memory_data, reload_memory_data
from src.config.memory_config import get_memory_config

router = APIRouter(prefix="/api", tags=["memory"])


class ContextSection(BaseModel):
    """Model for context sections (user and history)."""

    summary: str = Field(default="", description="Summary content")
    updatedAt: str = Field(default="", description="Last update timestamp")


class UserContext(BaseModel):
    """Model for user context."""

    workContext: ContextSection = Field(default_factory=ContextSection)
    personalContext: ContextSection = Field(default_factory=ContextSection)
    topOfMind: ContextSection = Field(default_factory=ContextSection)


class HistoryContext(BaseModel):
    """Model for history context."""

    recentMonths: ContextSection = Field(default_factory=ContextSection)
    earlierContext: ContextSection = Field(default_factory=ContextSection)
    longTermBackground: ContextSection = Field(default_factory=ContextSection)


class Fact(BaseModel):
    """Model for a memory fact."""

    id: str = Field(..., description="Unique identifier for the fact")
    content: str = Field(..., description="Fact content")
    category: str = Field(default="context", description="Fact category")
    confidence: float = Field(default=0.5, description="Confidence score (0-1)")
    createdAt: str = Field(default="", description="Creation timestamp")
    source: str = Field(default="unknown", description="Source thread ID")


class MemoryResponse(BaseModel):
    """Response model for memory data."""

    version: str = Field(default="1.0", description="Memory schema version")
    lastUpdated: str = Field(default="", description="Last update timestamp")
    user: UserContext = Field(default_factory=UserContext)
    history: HistoryContext = Field(default_factory=HistoryContext)
    facts: list[Fact] = Field(default_factory=list)


class MemoryConfigResponse(BaseModel):
    """Response model for memory configuration."""

    enabled: bool = Field(..., description="Whether memory is enabled")
    storage_path: str = Field(..., description="Path to memory storage file")
    debounce_seconds: int = Field(..., description="Debounce time for memory updates")
    max_facts: int = Field(..., description="Maximum number of facts to store")
    fact_confidence_threshold: float = Field(..., description="Minimum confidence threshold for facts")
    injection_enabled: bool = Field(..., description="Whether memory injection is enabled")
    max_injection_tokens: int = Field(..., description="Maximum tokens for memory injection")


class MemoryStatusResponse(BaseModel):
    """Response model for memory status."""

    config: MemoryConfigResponse
    data: MemoryResponse


class DecayMetricsResponse(BaseModel):
    """Response model for decay metrics."""

    total_facts: int = Field(..., description="Total number of facts")
    by_validity: dict[str, int] = Field(..., description="Facts count by validity type")
    avg_score: float = Field(..., description="Average decay score")
    min_score: float = Field(..., description="Minimum decay score")
    max_score: float = Field(..., description="Maximum decay score")
    facts_below_threshold: int = Field(..., description="Facts below removal threshold")
    total_access_count: int = Field(..., description="Total access count across all facts")
    facts_accessed_24h: int = Field(..., description="Facts accessed in last 24 hours")
    facts_never_accessed: int = Field(..., description="Facts never accessed")
    facts_expired: int = Field(..., description="Facts past their expiry date")
    facts_expiring_7d: int = Field(..., description="Facts expiring within 7 days")
    last_decay_at: str | None = Field(None, description="Last decay pass timestamp")


class MemoryStatusWithMetricsResponse(BaseModel):
    """Response model for memory status with decay metrics."""

    config: MemoryConfigResponse
    data: MemoryResponse
    metrics: DecayMetricsResponse | None = Field(None, description="Decay metrics (if enabled)")


@router.get(
    "/memory",
    response_model=MemoryResponse,
    summary="Get Memory Data",
    description="Retrieve the current global memory data including user context, history, and facts.",
)
async def get_memory() -> MemoryResponse:
    """Get the current global memory data.

    Returns:
        The current memory data with user context, history, and facts.

    Example Response:
        ```json
        {
            "version": "1.0",
            "lastUpdated": "2024-01-15T10:30:00Z",
            "user": {
                "workContext": {"summary": "Working on NexusAgent project", "updatedAt": "..."},
                "personalContext": {"summary": "Prefers concise responses", "updatedAt": "..."},
                "topOfMind": {"summary": "Building memory API", "updatedAt": "..."}
            },
            "history": {
                "recentMonths": {"summary": "Recent development activities", "updatedAt": "..."},
                "earlierContext": {"summary": "", "updatedAt": ""},
                "longTermBackground": {"summary": "", "updatedAt": ""}
            },
            "facts": [
                {
                    "id": "fact_abc123",
                    "content": "User prefers TypeScript over JavaScript",
                    "category": "preference",
                    "confidence": 0.9,
                    "createdAt": "2024-01-15T10:30:00Z",
                    "source": "thread_xyz"
                }
            ]
        }
        ```
    """
    memory_data = get_memory_data()
    return MemoryResponse(**memory_data)


@router.post(
    "/memory/reload",
    response_model=MemoryResponse,
    summary="Reload Memory Data",
    description="Reload memory data from the storage file, refreshing the in-memory cache.",
)
async def reload_memory() -> MemoryResponse:
    """Reload memory data from file.

    This forces a reload of the memory data from the storage file,
    useful when the file has been modified externally.

    Returns:
        The reloaded memory data.
    """
    memory_data = reload_memory_data()
    return MemoryResponse(**memory_data)


@router.get(
    "/memory/config",
    response_model=MemoryConfigResponse,
    summary="Get Memory Configuration",
    description="Retrieve the current memory system configuration.",
)
async def get_memory_config_endpoint() -> MemoryConfigResponse:
    """Get the memory system configuration.

    Returns:
        The current memory configuration settings.

    Example Response:
        ```json
        {
            "enabled": true,
            "storage_path": ".nexus-agent/memory.json",
            "debounce_seconds": 30,
            "max_facts": 100,
            "fact_confidence_threshold": 0.7,
            "injection_enabled": true,
            "max_injection_tokens": 2000
        }
        ```
    """
    config = get_memory_config()
    return MemoryConfigResponse(
        enabled=config.enabled,
        storage_path=config.storage_path,
        debounce_seconds=config.debounce_seconds,
        max_facts=config.max_facts,
        fact_confidence_threshold=config.fact_confidence_threshold,
        injection_enabled=config.injection_enabled,
        max_injection_tokens=config.max_injection_tokens,
    )


@router.get(
    "/memory/status",
    response_model=MemoryStatusWithMetricsResponse,
    summary="Get Memory Status",
    description="Retrieve memory configuration, current data, and decay metrics in a single request.",
)
async def get_memory_status() -> MemoryStatusWithMetricsResponse:
    """Get the memory system status including configuration, data, and decay metrics.

    Returns:
        Combined memory configuration, current data, and decay metrics.
    """
    config = get_memory_config()
    memory_data = get_memory_data()

    # Calculate decay metrics if decay is enabled
    metrics_response = None
    if config.decay_enabled:
        metrics = get_decay_metrics(memory_data, config.decay_min_score_threshold)
        metrics_response = DecayMetricsResponse(
            total_facts=metrics.total_facts,
            by_validity=metrics.by_validity,
            avg_score=metrics.avg_score,
            min_score=metrics.min_score,
            max_score=metrics.max_score,
            facts_below_threshold=metrics.facts_below_threshold,
            total_access_count=metrics.total_access_count,
            facts_accessed_24h=metrics.facts_accessed_24h,
            facts_never_accessed=metrics.facts_never_accessed,
            facts_expired=metrics.facts_expired,
            facts_expiring_7d=metrics.facts_expiring_7d,
            last_decay_at=metrics.last_decay_at,
        )

    return MemoryStatusWithMetricsResponse(
        config=MemoryConfigResponse(
            enabled=config.enabled,
            storage_path=config.storage_path,
            debounce_seconds=config.debounce_seconds,
            max_facts=config.max_facts,
            fact_confidence_threshold=config.fact_confidence_threshold,
            injection_enabled=config.injection_enabled,
            max_injection_tokens=config.max_injection_tokens,
        ),
        data=MemoryResponse(**memory_data),
        metrics=metrics_response,
    )


@router.get(
    "/memory/decay-metrics",
    response_model=DecayMetricsResponse,
    summary="Get Decay Metrics",
    description="Retrieve detailed metrics about the memory decay system health and behavior.",
)
async def get_memory_decay_metrics() -> DecayMetricsResponse:
    """Get decay system metrics for observability and debugging.

    Returns:
        DecayMetrics with statistics about fact health, access patterns, and expiry.

    Example Response:
        ```json
        {
            "total_facts": 45,
            "by_validity": {"permanent": 10, "temporary": 15, "episodic": 20},
            "avg_score": 0.72,
            "min_score": 0.35,
            "max_score": 0.95,
            "facts_below_threshold": 3,
            "total_access_count": 120,
            "facts_accessed_24h": 12,
            "facts_never_accessed": 5,
            "facts_expired": 2,
            "facts_expiring_7d": 4,
            "last_decay_at": "2024-01-15T10:30:00Z"
        }
        ```
    """
    config = get_memory_config()
    memory_data = get_memory_data()
    metrics = get_decay_metrics(memory_data, config.decay_min_score_threshold)

    return DecayMetricsResponse(
        total_facts=metrics.total_facts,
        by_validity=metrics.by_validity,
        avg_score=metrics.avg_score,
        min_score=metrics.min_score,
        max_score=metrics.max_score,
        facts_below_threshold=metrics.facts_below_threshold,
        total_access_count=metrics.total_access_count,
        facts_accessed_24h=metrics.facts_accessed_24h,
        facts_never_accessed=metrics.facts_never_accessed,
        facts_expired=metrics.facts_expired,
        facts_expiring_7d=metrics.facts_expiring_7d,
        last_decay_at=metrics.last_decay_at,
    )
