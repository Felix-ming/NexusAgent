"""Unit tests for MemoryDecayEngine.

Tests cover:
- Fact classification (permanent/temporary/episodic)
- Decay score calculation
- Recall reinforcement
- Expiry handling
- Metrics collection
"""

import pytest
from datetime import datetime, timedelta

from src.agents.memory.decay import (
    MemoryDecayEngine,
    DecayMetrics,
    get_decay_metrics,
    VALIDITY_PERMANENT,
    VALIDITY_TEMPORARY,
    VALIDITY_EPISODIC,
)


class TestFactClassification:
    """Tests for fact classification logic."""

    def test_permanent_from_preference_category(self):
        """Preference category facts should be classified as permanent."""
        engine = MemoryDecayEngine()
        fact = {
            "id": "fact_001",
            "content": "User prefers dark mode",
            "category": "preference",
            "confidence": 0.9,
        }
        assert engine.classify_fact_validity(fact) == VALIDITY_PERMANENT

    def test_temporary_from_goal_category(self):
        """Goal category facts should be classified as temporary."""
        engine = MemoryDecayEngine()
        fact = {
            "id": "fact_002",
            "content": "User wants to learn Python",
            "category": "goal",
            "confidence": 0.85,
        }
        assert engine.classify_fact_validity(fact) == VALIDITY_TEMPORARY

    def test_temporary_from_keywords_cn(self):
        """Chinese temporary keywords should trigger temporary classification."""
        engine = MemoryDecayEngine()
        fact = {
            "id": "fact_003",
            "content": "用户正在学习 Rust",
            "category": "knowledge",
            "confidence": 0.8,
        }
        assert engine.classify_fact_validity(fact) == VALIDITY_TEMPORARY

    def test_temporary_from_keywords_en(self):
        """English temporary keywords should trigger temporary classification."""
        engine = MemoryDecayEngine()
        fact = {
            "id": "fact_004",
            "content": "User is currently working on a new project",
            "category": "context",
            "confidence": 0.75,
        }
        assert engine.classify_fact_validity(fact) == VALIDITY_TEMPORARY

    def test_episodic_default(self):
        """Default classification should be episodic."""
        engine = MemoryDecayEngine()
        fact = {
            "id": "fact_005",
            "content": "User completed the API integration",
            "category": "knowledge",
            "confidence": 0.7,
        }
        assert engine.classify_fact_validity(fact) == VALIDITY_EPISODIC

    def test_llm_hint_takes_priority(self):
        """LLM-provided validity_type should take highest priority."""
        engine = MemoryDecayEngine()
        fact = {
            "id": "fact_006",
            "content": "User prefers dark mode",  # Would be permanent by category
            "category": "preference",
            "confidence": 0.9,
            "validity_type": VALIDITY_TEMPORARY,  # LLM override
        }
        assert engine.classify_fact_validity(fact) == VALIDITY_TEMPORARY


class TestDecayScore:
    """Tests for decay score calculation."""

    def test_permanent_fact_never_decays(self):
        """Permanent facts should maintain their base score indefinitely."""
        engine = MemoryDecayEngine()

        # Create a fact that's 365 days old
        old_date = (datetime.utcnow() - timedelta(days=365)).isoformat() + "Z"
        fact = {
            "id": "fact_001",
            "content": "User prefers TypeScript",
            "category": "preference",
            "confidence": 0.9,
            "createdAt": old_date,
            "validity": {"type": VALIDITY_PERMANENT},
            "decay": {
                "baseScore": 0.9,
                "currentScore": 0.9,
                "lastAccessedAt": old_date,
                "accessCount": 0,
            },
        }

        score = engine.calculate_decay_score(fact)
        assert score == 0.9  # Should be exactly the base score

    def test_temporary_fact_decays_faster_than_episodic(self):
        """Temporary facts should decay faster than episodic facts."""
        engine = MemoryDecayEngine()

        # Create facts that are 20 days old
        old_date = (datetime.utcnow() - timedelta(days=20)).isoformat() + "Z"

        temporary_fact = {
            "id": "fact_001",
            "content": "User is learning Rust",
            "category": "goal",
            "confidence": 0.8,
            "createdAt": old_date,
            "validity": {"type": VALIDITY_TEMPORARY},
            "decay": {
                "baseScore": 0.8,
                "currentScore": 0.8,
                "lastAccessedAt": old_date,
                "accessCount": 0,
            },
        }

        episodic_fact = {
            "id": "fact_002",
            "content": "User completed a project",
            "category": "knowledge",
            "confidence": 0.8,
            "createdAt": old_date,
            "validity": {"type": VALIDITY_EPISODIC},
            "decay": {
                "baseScore": 0.8,
                "currentScore": 0.8,
                "lastAccessedAt": old_date,
                "accessCount": 0,
            },
        }

        temp_score = engine.calculate_decay_score(temporary_fact)
        epi_score = engine.calculate_decay_score(episodic_fact)

        # At 20 days: temporary (14-day half-life) should be lower than episodic (30-day half-life)
        assert temp_score < epi_score
        assert temp_score > 0  # Should still be above zero

    def test_expired_fact_returns_zero(self):
        """Facts past their expiry date should return score of 0."""
        engine = MemoryDecayEngine()

        # Create a fact that expired yesterday
        expired_date = (datetime.utcnow() - timedelta(days=1)).isoformat() + "Z"
        fact = {
            "id": "fact_001",
            "content": "User is learning Rust",
            "category": "goal",
            "confidence": 0.8,
            "createdAt": expired_date,
            "validity": {
                "type": VALIDITY_TEMPORARY,
                "expiresAt": expired_date,  # Already expired
            },
            "decay": {
                "baseScore": 0.8,
                "currentScore": 0.8,
                "lastAccessedAt": expired_date,
                "accessCount": 0,
            },
        }

        score = engine.calculate_decay_score(fact)
        assert score == 0.0


class TestRecallReinforcement:
    """Tests for recall reinforcement mechanism."""

    def test_access_count_increases_score(self):
        """Facts with more access count should have higher scores."""
        engine = MemoryDecayEngine()

        base_fact = {
            "id": "fact_001",
            "content": "User prefers TypeScript",
            "category": "knowledge",
            "confidence": 0.8,
            "createdAt": datetime.utcnow().isoformat() + "Z",
            "validity": {"type": VALIDITY_EPISODIC},
        }

        # Create two identical facts with different access counts
        fact_low_access = {
            **base_fact,
            "id": "fact_low",
            "decay": {
                "baseScore": 0.8,
                "currentScore": 0.8,
                "lastAccessedAt": datetime.utcnow().isoformat() + "Z",
                "accessCount": 0,
            },
        }

        fact_high_access = {
            **base_fact,
            "id": "fact_high",
            "decay": {
                "baseScore": 0.8,
                "currentScore": 0.8,
                "lastAccessedAt": datetime.utcnow().isoformat() + "Z",
                "accessCount": 5,
            },
        }

        score_low = engine.calculate_decay_score(fact_low_access)
        score_high = engine.calculate_decay_score(fact_high_access)

        # Higher access count should yield higher score
        assert score_high > score_low

    def test_recent_access_bonus(self):
        """Facts accessed within 7 days should get a bonus."""
        engine = MemoryDecayEngine()

        now = datetime.utcnow()
        recent_access = now.isoformat() + "Z"
        old_access = (now - timedelta(days=14)).isoformat() + "Z"

        fact_recent = {
            "id": "fact_recent",
            "content": "User prefers TypeScript",
            "category": "knowledge",
            "confidence": 0.8,
            "createdAt": (now - timedelta(days=30)).isoformat() + "Z",
            "validity": {"type": VALIDITY_EPISODIC},
            "decay": {
                "baseScore": 0.8,
                "currentScore": 0.8,
                "lastAccessedAt": recent_access,
                "accessCount": 0,
            },
        }

        fact_old = {
            "id": "fact_old",
            "content": "User prefers TypeScript",
            "category": "knowledge",
            "confidence": 0.8,
            "createdAt": (now - timedelta(days=30)).isoformat() + "Z",
            "validity": {"type": VALIDITY_EPISODIC},
            "decay": {
                "baseScore": 0.8,
                "currentScore": 0.8,
                "lastAccessedAt": old_access,
                "accessCount": 0,
            },
        }

        score_recent = engine.calculate_decay_score(fact_recent)
        score_old = engine.calculate_decay_score(fact_old)

        # Recent access should yield higher score
        assert score_recent > score_old

    def test_recall_boost_cap(self):
        """Recall boost should be capped at MAX_RECALL_BOOST (0.5)."""
        engine = MemoryDecayEngine()

        fact = {
            "id": "fact_001",
            "content": "User prefers TypeScript",
            "category": "knowledge",
            "confidence": 0.8,
            "createdAt": datetime.utcnow().isoformat() + "Z",
            "validity": {"type": VALIDITY_EPISODIC},
            "decay": {
                "baseScore": 0.8,
                "currentScore": 0.8,
                "lastAccessedAt": datetime.utcnow().isoformat() + "Z",
                "accessCount": 100,  # Very high access count
            },
        }

        score = engine.calculate_decay_score(fact)

        # With cap at 0.5 boost: 0.8 * 1.0 (no time decay) * 1.5 (max boost) = 1.2, capped at 1.0
        # Since fact is fresh, time decay is 1.0, so max possible is 0.8 * 1.5 = 1.2 -> 1.0
        assert score <= 1.0

    def test_update_fact_access_increments_count(self):
        """update_fact_access should increment accessCount."""
        engine = MemoryDecayEngine()

        fact = {
            "id": "fact_001",
            "content": "User prefers TypeScript",
            "category": "knowledge",
            "confidence": 0.8,
            "createdAt": datetime.utcnow().isoformat() + "Z",
            "validity": {"type": VALIDITY_EPISODIC},
            "decay": {
                "baseScore": 0.8,
                "currentScore": 0.8,
                "lastAccessedAt": datetime.utcnow().isoformat() + "Z",
                "accessCount": 0,
            },
        }

        updated = engine.update_fact_access(fact)
        assert updated["decay"]["accessCount"] == 1

        # Call again
        updated = engine.update_fact_access(updated)
        assert updated["decay"]["accessCount"] == 2

    def test_temporary_fact_expiry_extension_on_recall(self):
        """Temporary facts should have expiry extended when recalled."""
        engine = MemoryDecayEngine()

        original_expiry = (datetime.utcnow() + timedelta(days=10)).isoformat() + "Z"
        fact = {
            "id": "fact_001",
            "content": "User is learning Rust",
            "category": "goal",
            "confidence": 0.8,
            "createdAt": datetime.utcnow().isoformat() + "Z",
            "validity": {
                "type": VALIDITY_TEMPORARY,
                "expiresAt": original_expiry,
            },
            "decay": {
                "baseScore": 0.8,
                "currentScore": 0.8,
                "lastAccessedAt": datetime.utcnow().isoformat() + "Z",
                "accessCount": 0,
            },
        }

        updated = engine.update_fact_access(fact)

        # Expiry should be extended by 14 days
        new_expiry = datetime.fromisoformat(updated["validity"]["expiresAt"].rstrip("Z"))
        original = datetime.fromisoformat(original_expiry.rstrip("Z"))

        assert new_expiry > original


class TestProcessDecay:
    """Tests for decay processing and fact removal."""

    def test_removes_facts_below_threshold(self):
        """process_decay should remove facts with score below threshold."""
        engine = MemoryDecayEngine()

        # Create a fact that will be below threshold (expired)
        expired_date = (datetime.utcnow() - timedelta(days=1)).isoformat() + "Z"
        expired_fact = {
            "id": "fact_expired",
            "content": "Old goal",
            "category": "goal",
            "confidence": 0.8,
            "createdAt": expired_date,
            "validity": {
                "type": VALIDITY_TEMPORARY,
                "expiresAt": expired_date,
            },
            "decay": {
                "baseScore": 0.8,
                "currentScore": 0.0,
                "lastAccessedAt": expired_date,
                "accessCount": 0,
            },
        }

        # Create a healthy fact
        healthy_fact = {
            "id": "fact_healthy",
            "content": "User prefers TypeScript",
            "category": "preference",
            "confidence": 0.9,
            "createdAt": datetime.utcnow().isoformat() + "Z",
            "validity": {"type": VALIDITY_PERMANENT},
            "decay": {
                "baseScore": 0.9,
                "currentScore": 0.9,
                "lastAccessedAt": datetime.utcnow().isoformat() + "Z",
                "accessCount": 0,
            },
        }

        memory_data = {
            "facts": [expired_fact, healthy_fact],
            "lastDecayAt": None,
        }

        result = engine.process_decay(memory_data)

        assert len(result["facts"]) == 1
        assert result["facts"][0]["id"] == "fact_healthy"

    def test_backfills_missing_decay_info(self):
        """process_decay should add decay info to facts that lack it."""
        engine = MemoryDecayEngine()

        # Old-style fact without decay info
        old_fact = {
            "id": "fact_old",
            "content": "User prefers dark mode",
            "category": "preference",
            "confidence": 0.9,
            "createdAt": datetime.utcnow().isoformat() + "Z",
        }

        memory_data = {
            "facts": [old_fact],
            "lastDecayAt": None,
        }

        result = engine.process_decay(memory_data)

        assert "decay" in result["facts"][0]
        assert "validity" in result["facts"][0]
        assert result["facts"][0]["validity"]["type"] == VALIDITY_PERMANENT


class TestMetrics:
    """Tests for decay metrics collection."""

    def test_empty_memory_metrics(self):
        """get_decay_metrics should handle empty memory gracefully."""
        memory_data = {"facts": [], "lastDecayAt": None}
        metrics = get_decay_metrics(memory_data)

        assert metrics.total_facts == 0
        assert metrics.avg_score == 0.0
        assert metrics.by_validity == {}

    def test_counts_by_validity(self):
        """get_decay_metrics should correctly count facts by validity type."""
        facts = [
            {
                "id": "fact_1",
                "content": "Preference 1",
                "category": "preference",
                "confidence": 0.9,
                "createdAt": datetime.utcnow().isoformat() + "Z",
                "validity": {"type": VALIDITY_PERMANENT},
                "decay": {"baseScore": 0.9, "currentScore": 0.9, "accessCount": 0},
            },
            {
                "id": "fact_2",
                "content": "Goal 1",
                "category": "goal",
                "confidence": 0.8,
                "createdAt": datetime.utcnow().isoformat() + "Z",
                "validity": {"type": VALIDITY_TEMPORARY},
                "decay": {"baseScore": 0.8, "currentScore": 0.8, "accessCount": 0},
            },
            {
                "id": "fact_3",
                "content": "Knowledge 1",
                "category": "knowledge",
                "confidence": 0.7,
                "createdAt": datetime.utcnow().isoformat() + "Z",
                "validity": {"type": VALIDITY_EPISODIC},
                "decay": {"baseScore": 0.7, "currentScore": 0.7, "accessCount": 0},
            },
        ]

        memory_data = {"facts": facts, "lastDecayAt": "2024-01-01T00:00:00Z"}
        metrics = get_decay_metrics(memory_data)

        assert metrics.total_facts == 3
        assert metrics.by_validity.get(VALIDITY_PERMANENT) == 1
        assert metrics.by_validity.get(VALIDITY_TEMPORARY) == 1
        assert metrics.by_validity.get(VALIDITY_EPISODIC) == 1
        assert metrics.last_decay_at == "2024-01-01T00:00:00Z"

    def test_access_statistics(self):
        """get_decay_metrics should correctly compute access statistics."""
        now = datetime.utcnow()
        yesterday = (now - timedelta(days=2)).isoformat() + "Z"

        facts = [
            {
                "id": "fact_1",
                "content": "Fact with access",
                "category": "preference",
                "confidence": 0.9,
                "createdAt": now.isoformat() + "Z",
                "validity": {"type": VALIDITY_PERMANENT},
                "decay": {
                    "baseScore": 0.9,
                    "currentScore": 0.9,
                    "accessCount": 5,
                    "lastAccessedAt": now.isoformat() + "Z",
                },
            },
            {
                "id": "fact_2",
                "content": "Fact never accessed",
                "category": "preference",
                "confidence": 0.9,
                "createdAt": now.isoformat() + "Z",
                "validity": {"type": VALIDITY_PERMANENT},
                "decay": {
                    "baseScore": 0.9,
                    "currentScore": 0.9,
                    "accessCount": 0,
                    "lastAccessedAt": now.isoformat() + "Z",
                },
            },
            {
                "id": "fact_3",
                "content": "Fact accessed long ago",
                "category": "preference",
                "confidence": 0.9,
                "createdAt": now.isoformat() + "Z",
                "validity": {"type": VALIDITY_PERMANENT},
                "decay": {
                    "baseScore": 0.9,
                    "currentScore": 0.9,
                    "accessCount": 3,
                    "lastAccessedAt": yesterday,
                },
            },
        ]

        memory_data = {"facts": facts, "lastDecayAt": None}
        metrics = get_decay_metrics(memory_data)

        assert metrics.total_access_count == 8  # 5 + 0 + 3
        assert metrics.facts_never_accessed == 1
        assert metrics.facts_accessed_24h == 2  # fact_1 and fact_2 accessed recently

    def test_expiry_statistics(self):
        """get_decay_metrics should correctly compute expiry statistics."""
        now = datetime.utcnow()

        facts = [
            {
                "id": "fact_1",
                "content": "Expired fact",
                "category": "goal",
                "confidence": 0.8,
                "createdAt": now.isoformat() + "Z",
                "validity": {
                    "type": VALIDITY_TEMPORARY,
                    "expiresAt": (now - timedelta(days=1)).isoformat() + "Z",
                },
                "decay": {"baseScore": 0.8, "currentScore": 0.0, "accessCount": 0},
            },
            {
                "id": "fact_2",
                "content": "Expiring soon",
                "category": "goal",
                "confidence": 0.8,
                "createdAt": now.isoformat() + "Z",
                "validity": {
                    "type": VALIDITY_TEMPORARY,
                    "expiresAt": (now + timedelta(days=3)).isoformat() + "Z",
                },
                "decay": {"baseScore": 0.8, "currentScore": 0.8, "accessCount": 0},
            },
            {
                "id": "fact_3",
                "content": "No expiry (permanent)",
                "category": "preference",
                "confidence": 0.9,
                "createdAt": now.isoformat() + "Z",
                "validity": {"type": VALIDITY_PERMANENT},
                "decay": {"baseScore": 0.9, "currentScore": 0.9, "accessCount": 0},
            },
        ]

        memory_data = {"facts": facts, "lastDecayAt": None}
        metrics = get_decay_metrics(memory_data)

        assert metrics.facts_expired == 1
        assert metrics.facts_expiring_7d == 1


class TestSortFactsByScore:
    """Tests for fact sorting by decay score."""

    def test_sorts_descending(self):
        """sort_facts_by_score should return facts sorted by score descending."""
        engine = MemoryDecayEngine()

        facts = [
            {
                "id": "fact_low",
                "content": "Low score",
                "decay": {"currentScore": 0.3},
            },
            {
                "id": "fact_high",
                "content": "High score",
                "decay": {"currentScore": 0.9},
            },
            {
                "id": "fact_mid",
                "content": "Mid score",
                "decay": {"currentScore": 0.6},
            },
        ]

        sorted_facts = engine.sort_facts_by_score(facts)

        assert sorted_facts[0]["id"] == "fact_high"
        assert sorted_facts[1]["id"] == "fact_mid"
        assert sorted_facts[2]["id"] == "fact_low"

    def test_fallback_to_confidence(self):
        """sort_facts_by_score should fall back to confidence if decay score missing."""
        engine = MemoryDecayEngine()

        facts = [
            {"id": "fact_1", "content": "No decay", "confidence": 0.5},
            {"id": "fact_2", "content": "Has decay", "confidence": 0.9, "decay": {"currentScore": 0.7}},
        ]

        sorted_facts = engine.sort_facts_by_score(facts)

        # fact_2 has 0.7, fact_1 has 0.5
        assert sorted_facts[0]["id"] == "fact_2"
        assert sorted_facts[1]["id"] == "fact_1"
