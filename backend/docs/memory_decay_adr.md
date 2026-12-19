# ADR: Memory Decay System

## Status

Accepted

## Context

NexusAgent is a single-user AI assistant that maintains persistent memory across conversations. The memory system extracts facts from conversations and stores them for future personalization.

### The Problem

Facts extracted from conversations have different lifespans:

- **Permanent facts**: "User prefers TypeScript" - likely true for years
- **Temporary states**: "User is learning Rust" - may be completed in months
- **Episodic events**: "User completed a project refactor on 2024-01-15" - becomes less relevant over time

Without a decay mechanism, all facts are retained indefinitely until hitting the 100-fact limit, leading to:

1. **Stale information**: Temporary states persist after they're no longer true
2. **Noise in injection**: Irrelevant facts consume token budget
3. **No prioritization**: Old facts compete with fresh, relevant ones

### Industry Approaches

| System | Core Mechanism | Use Case |
|--------|---------------|----------|
| **Mem0** | Forgetting curve + recall reinforcement | General AI agents |
| **Letta/MemGPT** | Tiered memory + agent-driven management | Long-running agents |
| **Zep** | Dual-temporal knowledge graph + fact expiry | Enterprise multi-user |

## Decision

Implement a **three-tier decay model** based on Ebbinghaus forgetting curve, adapted for NexusAgent's lightweight single-user JSON architecture.

### Three Fact Types

```
┌─────────────────────────────────────────────────────────────────────┐
│                      Facts Lifecycle Classification                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ Permanent (永久事实)                                          │   │
│  │  - category: preference, stable context                      │   │
│  │  - Example: "User is a TypeScript developer"                 │   │
│  │  - Decay: Never decays                                       │   │
│  │  - Retention: Indefinite                                     │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ Temporary (临时状态)                                          │   │
│  │  - category: goal, behavior                                  │   │
│  │  - Example: "User is learning Rust"                          │   │
│  │  - Decay: 14-day half-life + expiry                          │   │
│  │  - Retention: 60 days (extendable via recall)                │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ Episodic (事件记忆)                                           │   │
│  │  - category: knowledge (specific events)                     │   │
│  │  - Example: "Completed memory system refactor on 2024-01-15" │   │
│  │  - Decay: 30-day half-life                                   │   │
│  │  - Retention: 90 days (extendable via recall)                │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Decay Formula

```python
score = base_score * 0.5^(age_days / half_life) * (1 + recall_boost)

where:
  - base_score: Initial confidence (0.5-1.0)
  - half_life: 14 days (temporary) or 30 days (episodic)
  - recall_boost: min(0.5, access_count * 0.1) + recent_access_bonus
```

### Recall Reinforcement

Facts that are frequently injected into prompts get their decay slowed:

- **+0.1** per access (capped at +0.5 total)
- **+0.1** if accessed within last 7 days
- **Expiry extension**: Temporary facts get 14-day extension when recalled (max 180 days)

### Classification Logic

```python
def classify_fact(fact) -> str:
    # 1. LLM hint takes priority
    if fact.get("validity_type"):
        return fact["validity_type"]

    # 2. Keyword detection
    if any(kw in fact.content for kw in ["正在", "最近", "learning", "currently"]):
        return "temporary"

    # 3. Category rules
    if fact.category == "goal": return "temporary"
    if fact.category == "preference": return "permanent"

    # 4. Default
    return "episodic"
```

## Alternatives Considered

### 1. Vector Database + Semantic Retrieval

**Approach**: Store facts as embeddings, retrieve by semantic similarity.

**Pros**:
- Better semantic matching
- Scales to millions of facts

**Cons**:
- Adds infrastructure complexity (Pinecone/Weaviate/Milvus)
- Overkill for single-user, <1000 facts
- Doesn't solve expiry problem

**Decision**: Rejected. JSON file is sufficient for NexusAgent's scale.

### 2. LLM-Based Expiry Judgment

**Approach**: Periodically ask LLM to judge if each fact is still valid.

**Pros**:
- Most accurate expiry detection
- Handles nuanced cases

**Cons**:
- Expensive: ~$0.01 per fact check
- Latency: Requires API call per fact
- Still needs scheduling logic

**Decision**: Rejected. Cost prohibitive for continuous operation.

### 3. Simple TTL Without Decay

**Approach**: All facts expire after fixed time (e.g., 30 days).

**Pros**:
- Simplest implementation
- Predictable behavior

**Cons**:
- Loses nuance between fact types
- No recall reinforcement
- Frequent re-learning of permanent facts

**Decision**: Rejected. Lacks sophistication for good UX.

## Consequences

### Positive

1. **Automatic cleanup**: Stale facts fade away without manual intervention
2. **Smart prioritization**: High-score facts injected first, maximizing relevance
3. **Recall reinforcement**: Frequently-used facts stay longer
4. **Configurable**: Half-lives and thresholds adjustable per deployment
5. **No external dependencies**: Pure Python, works with existing JSON storage

### Negative

1. **Tuning required**: Default half-lives may need adjustment per use case
2. **Classification accuracy**: Keyword-based classification can misclassify edge cases
3. **No semantic grouping**: Related facts decay independently (e.g., "learning Rust" and "Rust book recommendation")

### Mitigations

1. **LLM hints**: Allow LLM to specify `validity_type` during extraction
2. **Metrics API**: `/api/memory/decay-metrics` provides observability for tuning
3. **Backward compatible**: Old facts get auto-classified on first decay pass

## Implementation

### Files Changed

| File | Purpose |
|------|---------|
| `backend/src/agents/memory/decay.py` | Core decay engine + metrics collection |
| `backend/src/agents/memory/updater.py` | Integration with memory updates + recall recording |
| `backend/src/agents/memory/prompt.py` | Fact injection with recall tracking |
| `backend/src/config/memory_config.py` | Decay configuration options |
| `backend/src/gateway/routers/memory.py` | Metrics API endpoint |

### Configuration

```yaml
memory:
  decay_enabled: true
  decay_min_score_threshold: 0.3
  decay_half_life_temporary: 14.0  # days
  decay_half_life_episodic: 30.0   # days
```

### API Endpoints

- `GET /api/memory/decay-metrics` - Detailed decay statistics
- `GET /api/memory/status` - Now includes `metrics` field when decay enabled

## References

- [Ebbinghaus Forgetting Curve](https://en.wikipedia.org/wiki/Forgetting_curve)
- [Mem0 Memory Architecture](https://docs.mem0.ai/overview)
- [Zep Fact Lifecycle](https://www.getzep.com/docs/concepts/knowledge-graph)
