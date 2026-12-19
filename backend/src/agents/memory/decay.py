"""Memory decay engine - based on Ebbinghaus forgetting curve.

This module implements the MemoryDecayEngine which handles:
- Three-tier fact classification (permanent / temporary / episodic)
- Exponential time decay with configurable half-lives
- Recall boost: facts accessed more frequently decay slower
- Automatic expiry setting and cleanup

Design reference:
- Mem0: recall reinforcement
- Zep: fact invalidation / expiry
Adapted for NexusAgent's lightweight single-user JSON architecture.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any


# ---------------------------------------------------------------------------
# Decay Metrics - for observability and debugging
# ---------------------------------------------------------------------------

@dataclass
class DecayMetrics:
    """Metrics for the memory decay system.

    Provides observability into the health and behavior of the decay system.
    Used for debugging, monitoring, and API responses.
    """

    # Fact counts
    total_facts: int = 0
    by_validity: dict[str, int] = field(default_factory=dict)  # {"permanent": N, "temporary": N, "episodic": N}

    # Score statistics
    avg_score: float = 0.0
    min_score: float = 0.0
    max_score: float = 0.0
    facts_below_threshold: int = 0  # Facts that would be removed

    # Activity statistics
    total_access_count: int = 0
    facts_accessed_24h: int = 0  # Facts accessed in last 24 hours
    facts_never_accessed: int = 0  # Facts with accessCount == 0

    # Expiry statistics
    facts_expired: int = 0  # Facts past their expiresAt
    facts_expiring_7d: int = 0  # Facts expiring within 7 days

    # Decay pass metadata
    last_decay_at: str | None = None


# ---------------------------------------------------------------------------
# Validity type constants
# ---------------------------------------------------------------------------

VALIDITY_PERMANENT = "permanent"
VALIDITY_TEMPORARY = "temporary"
VALIDITY_EPISODIC = "episodic"

# Keywords that strongly suggest a fact is a temporary state
_TEMPORARY_KEYWORDS: tuple[str, ...] = (
    "正在", "最近", "目前", "现在", "今天", "本周", "这周", "这个月",
    "learning", "working on", "currently", "current", "recently",
    "this week", "today", "right now",
)


class MemoryDecayEngine:
    """Memory decay engine based on improved Ebbinghaus forgetting curve.

    Fact lifecycle:
    - permanent : preference / stable context facts — never decay
    - temporary : goal / behavior / in-progress states — fast decay (14-day half-life)
    - episodic  : knowledge / event memories — slow decay (30-day half-life)

    Decay formula:
        score = base_score * 0.5^(age_days / half_life) * (1 + recall_boost)

    Recall boost:
        +0.1 per access (capped at +0.5)
        +0.1 if accessed within the last 7 days
    """

    # Half-life in days for each validity type
    HALF_LIFE_DAYS: dict[str, float] = {
        VALIDITY_PERMANENT: float("inf"),  # never decays
        VALIDITY_TEMPORARY: 14.0,          # fast decay
        VALIDITY_EPISODIC: 30.0,           # slow decay
    }

    # Expiry window in days for each validity type (used at creation time)
    EXPIRY_DAYS: dict[str, int] = {
        VALIDITY_TEMPORARY: 60,
        VALIDITY_EPISODIC: 90,
    }

    # Recall boost per access, capped at MAX_RECALL_BOOST
    RECALL_BOOST_PER_ACCESS: float = 0.1
    MAX_RECALL_BOOST: float = 0.5
    RECENT_ACCESS_BONUS: float = 0.1   # bonus if accessed within RECENT_ACCESS_DAYS
    RECENT_ACCESS_DAYS: int = 7

    # Facts with score below this threshold will be removed
    MIN_SCORE_THRESHOLD: float = 0.3

    # When a recalled temporary fact gets its expiry extended (days)
    RECALL_EXPIRY_EXTENSION_DAYS: int = 14
    MAX_EXPIRY_EXTENSION_DAYS: int = 180

    # ---------------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------------

    def classify_fact_validity(self, fact: dict[str, Any]) -> str:
        """Classify a fact into permanent / temporary / episodic.

        Classification priority:
        1. Keyword match in content → temporary
        2. Category-based rule (goal → temporary, preference → permanent)
        3. Default → episodic

        Note: LLM-provided validity_type in the fact dict takes the highest
        priority when present (set by the LLM during extraction).

        Args:
            fact: The fact dictionary.

        Returns:
            One of VALIDITY_PERMANENT, VALIDITY_TEMPORARY, VALIDITY_EPISODIC.
        """
        # If LLM already provided a validity type, trust it
        llm_type = fact.get("validity_type") or (
            fact.get("validity", {}) or {}
        ).get("type")
        if llm_type in (VALIDITY_PERMANENT, VALIDITY_TEMPORARY, VALIDITY_EPISODIC):
            return llm_type

        content = fact.get("content", "").lower()
        category = fact.get("category", "context")

        # Keyword match → temporary
        if any(kw in content for kw in _TEMPORARY_KEYWORDS):
            return VALIDITY_TEMPORARY

        # Category rules
        if category == "goal":
            return VALIDITY_TEMPORARY
        if category == "preference":
            return VALIDITY_PERMANENT

        # Default
        return VALIDITY_EPISODIC

    def set_expiry(self, fact: dict[str, Any], validity_type: str) -> dict[str, Any]:
        """Initialise validity metadata and set expiry time.

        Args:
            fact: The fact dictionary to modify in-place.
            validity_type: One of the VALIDITY_* constants.

        Returns:
            The modified fact dictionary.
        """
        validity: dict[str, Any] = fact.setdefault("validity", {})
        validity["type"] = validity_type

        expiry_days = self.EXPIRY_DAYS.get(validity_type)
        if expiry_days is not None:
            expires = datetime.utcnow() + timedelta(days=expiry_days)
            validity["expiresAt"] = expires.isoformat() + "Z"
        else:
            # permanent — no expiry
            validity.pop("expiresAt", None)

        return fact

    def init_decay_info(self, fact: dict[str, Any]) -> dict[str, Any]:
        """Initialise the decay tracking block for a newly created fact.

        Args:
            fact: The fact dictionary to modify in-place.

        Returns:
            The modified fact dictionary.
        """
        base_score = fact.get("confidence", 0.5)
        fact["decay"] = {
            "baseScore": base_score,
            "currentScore": base_score,
            "lastAccessedAt": fact.get("createdAt"),
            "accessCount": 0,
        }
        return fact

    def calculate_decay_score(self, fact: dict[str, Any]) -> float:
        """Compute the current effective score for a fact.

        Args:
            fact: The fact dictionary.

        Returns:
            Score in [0.0, 1.0].  Returns 0.0 for expired facts.
        """
        validity = fact.get("validity") or {}
        validity_type = validity.get("type", VALIDITY_EPISODIC)

        # Permanent facts never decay
        if validity_type == VALIDITY_PERMANENT:
            return fact.get("decay", {}).get("baseScore") or fact.get("confidence", 0.5)

        # Hard expiry check
        expires_at = validity.get("expiresAt")
        if expires_at:
            try:
                expires = datetime.fromisoformat(expires_at.rstrip("Z"))
                if datetime.utcnow() > expires:
                    return 0.0
            except ValueError:
                pass

        decay_info = fact.get("decay") or {}
        base_score: float = decay_info.get("baseScore") or fact.get("confidence", 0.5)

        # Time decay
        created_str = fact.get("createdAt", "")
        try:
            created = datetime.fromisoformat(created_str.rstrip("Z"))
            age_days = max((datetime.utcnow() - created).days, 0)
        except (ValueError, AttributeError):
            age_days = 0

        half_life = self.HALF_LIFE_DAYS.get(validity_type, 30.0)
        time_decay = math.pow(0.5, age_days / half_life)

        # Recall boost
        access_count: int = decay_info.get("accessCount", 0)
        recall_boost = min(self.MAX_RECALL_BOOST, access_count * self.RECALL_BOOST_PER_ACCESS)

        last_accessed_str = decay_info.get("lastAccessedAt")
        if last_accessed_str:
            try:
                last_accessed = datetime.fromisoformat(last_accessed_str.rstrip("Z"))
                days_since = (datetime.utcnow() - last_accessed).days
                if days_since < self.RECENT_ACCESS_DAYS:
                    recall_boost += self.RECENT_ACCESS_BONUS
            except ValueError:
                pass

        final_score = base_score * time_decay * (1.0 + recall_boost)
        return min(1.0, final_score)

    def update_fact_access(self, fact: dict[str, Any]) -> dict[str, Any]:
        """Record that a fact was accessed (injected into prompt).

        Updates accessCount, lastAccessedAt, and currentScore.
        For temporary facts, also extends the expiry window.

        Args:
            fact: The fact dictionary to modify in-place.

        Returns:
            The modified fact dictionary.
        """
        if "decay" not in fact:
            self.init_decay_info(fact)

        now_str = datetime.utcnow().isoformat() + "Z"
        fact["decay"]["lastAccessedAt"] = now_str
        fact["decay"]["accessCount"] = fact["decay"].get("accessCount", 0) + 1
        fact["decay"]["currentScore"] = self.calculate_decay_score(fact)

        # Extend expiry for temporary facts that are still being used
        validity = fact.get("validity") or {}
        if validity.get("type") == VALIDITY_TEMPORARY and validity.get("expiresAt"):
            try:
                current_expiry = datetime.fromisoformat(validity["expiresAt"].rstrip("Z"))
                extended = current_expiry + timedelta(days=self.RECALL_EXPIRY_EXTENSION_DAYS)
                max_expiry = datetime.utcnow() + timedelta(days=self.MAX_EXPIRY_EXTENSION_DAYS)
                new_expiry = min(extended, max_expiry)
                fact["validity"]["expiresAt"] = new_expiry.isoformat() + "Z"
            except ValueError:
                pass

        return fact

    def prepare_new_fact(self, fact: dict[str, Any]) -> dict[str, Any]:
        """Classify, set expiry, and initialise decay info for a brand-new fact.

        This is the single entry-point called by MemoryUpdater when adding facts.

        Args:
            fact: The newly created fact dictionary.

        Returns:
            The fact with validity and decay fields populated.
        """
        validity_type = self.classify_fact_validity(fact)
        self.set_expiry(fact, validity_type)
        self.init_decay_info(fact)
        return fact

    def process_decay(self, memory_data: dict[str, Any]) -> dict[str, Any]:
        """Refresh decay scores for all facts and remove those below threshold.

        Called once per memory update cycle.  Only runs when
        enough time has elapsed since the last decay pass
        (controlled by ``lastDecayAt`` in the memory root).

        Args:
            memory_data: The full memory dictionary (modified in-place).

        Returns:
            The memory dictionary with stale facts removed.
        """
        facts = memory_data.get("facts", [])
        if not facts:
            return memory_data

        kept: list[dict[str, Any]] = []
        removed_count = 0

        for fact in facts:
            # Back-fill decay info for facts created before this engine was added
            if "decay" not in fact:
                self.init_decay_info(fact)
            if "validity" not in fact:
                validity_type = self.classify_fact_validity(fact)
                self.set_expiry(fact, validity_type)

            current_score = self.calculate_decay_score(fact)
            fact["decay"]["currentScore"] = current_score

            if current_score < self.MIN_SCORE_THRESHOLD:
                removed_count += 1
                print(
                    f"[MemoryDecayEngine] Removing decayed fact '{fact.get('id')}' "
                    f"(score={current_score:.3f}): {fact.get('content', '')[:60]}"
                )
            else:
                kept.append(fact)

        if removed_count:
            print(f"[MemoryDecayEngine] Removed {removed_count} decayed facts, "
                  f"{len(kept)} remaining.")

        memory_data["facts"] = kept
        memory_data["lastDecayAt"] = datetime.utcnow().isoformat() + "Z"
        return memory_data

    def sort_facts_by_score(self, facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return facts sorted by current decay score (highest first).

        Used by the injection layer to prioritise the most relevant facts.

        Args:
            facts: List of fact dictionaries.

        Returns:
            New list sorted descending by currentScore.
        """
        def _score(f: dict[str, Any]) -> float:
            return f.get("decay", {}).get("currentScore") or f.get("confidence", 0.0)

        return sorted(facts, key=_score, reverse=True)


# ---------------------------------------------------------------------------
# Metrics collection function
# ---------------------------------------------------------------------------

def get_decay_metrics(memory_data: dict[str, Any], threshold: float = 0.3) -> DecayMetrics:
    """Collect decay metrics from memory data.

    This function provides observability into the memory decay system,
    useful for debugging, monitoring, and API responses.

    Args:
        memory_data: The full memory dictionary containing facts.
        threshold: The minimum score threshold (default: 0.3).

    Returns:
        DecayMetrics object with computed statistics.
    """
    facts = memory_data.get("facts", [])
    now = datetime.utcnow()
    yesterday = now - timedelta(days=1)
    next_week = now + timedelta(days=7)

    metrics = DecayMetrics()
    metrics.total_facts = len(facts)
    metrics.last_decay_at = memory_data.get("lastDecayAt")

    if not facts:
        return metrics

    scores: list[float] = []
    engine = MemoryDecayEngine()

    for fact in facts:
        # Get validity type
        validity = fact.get("validity") or {}
        validity_type = validity.get("type", VALIDITY_EPISODIC)

        # Count by validity type
        metrics.by_validity[validity_type] = metrics.by_validity.get(validity_type, 0) + 1

        # Calculate current score
        score = engine.calculate_decay_score(fact)
        scores.append(score)

        # Count facts below threshold
        if score < threshold:
            metrics.facts_below_threshold += 1

        # Activity statistics
        decay_info = fact.get("decay") or {}
        access_count = decay_info.get("accessCount", 0)
        metrics.total_access_count += access_count

        if access_count == 0:
            metrics.facts_never_accessed += 1

        last_accessed_str = decay_info.get("lastAccessedAt")
        if last_accessed_str:
            try:
                last_accessed = datetime.fromisoformat(last_accessed_str.rstrip("Z"))
                if last_accessed > yesterday:
                    metrics.facts_accessed_24h += 1
            except ValueError:
                pass

        # Expiry statistics
        expires_at_str = validity.get("expiresAt")
        if expires_at_str:
            try:
                expires_at = datetime.fromisoformat(expires_at_str.rstrip("Z"))
                if expires_at < now:
                    metrics.facts_expired += 1
                elif expires_at < next_week:
                    metrics.facts_expiring_7d += 1
            except ValueError:
                pass

    # Score statistics
    if scores:
        metrics.avg_score = sum(scores) / len(scores)
        metrics.min_score = min(scores)
        metrics.max_score = max(scores)

    return metrics



