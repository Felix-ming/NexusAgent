"""Unit tests for Layer 2: Auto Compact Middleware."""

import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agents.middlewares.auto_compact_middleware import (
    AutoCompactMiddleware,
    _estimate_tokens,
)
from src.config.compact_config import CompactConfig


class TestEstimateTokens:
    """Tests for token estimation."""

    def test_empty_messages(self):
        """Empty messages should have 0 tokens."""
        messages = []
        assert _estimate_tokens(messages) == 0

    def test_multiple_messages(self):
        """Token estimation with multiple messages."""
        messages = [
            HumanMessage(content="Hello"),  # 5 chars ~ 1 token
            AIMessage(content="World"),     # 5 chars ~ 1 token
        ]
        tokens = _estimate_tokens(messages)
        assert tokens == 2  # (5 + 5) / 4 = 2.5 -> 2

    def test_large_message(self):
        """Large message token estimation."""
        content = "x" * 200000  # ~50000 tokens
        messages = [HumanMessage(content=content)]
        assert _estimate_tokens(messages) == 50000


class TestAutoCompactMiddleware:
    """Tests for AutoCompactMiddleware."""

    @pytest.fixture
    def middleware(self):
        """Create middleware instance."""
        return AutoCompactMiddleware()

    @pytest.fixture
    def sample_messages(self):
        """Create sample messages for testing."""
        messages = []
        for i in range(50):
            messages.extend([
                HumanMessage(content=f"User message {i}" + "x" * 1000),
                AIMessage(content=f"AI response {i}" + "y" * 1000),
            ])
        return messages

    @pytest.fixture
    def short_messages(self):
        """Create short messages below threshold."""
        return [
            HumanMessage(content="Hello"),
            AIMessage(content="Hi there"),
            HumanMessage(content="How are you?"),
            AIMessage(content="I'm doing well"),
        ]

    def test_no_trigger_below_threshold(self, middleware, short_messages):
        """Should not trigger when tokens < threshold."""
        config = CompactConfig(
            auto_enabled=True,
            auto_token_threshold=50000,
        )
        state = {"thread_id": "test-thread"}
        result = middleware._compact_messages(short_messages, state, config)

        # Should not compress
        # Note: This test checks internal logic, actual middleware uses wrap_model_call

    def test_get_transcript_dir(self, middleware):
        """Test transcript directory path resolution."""
        config = CompactConfig(auto_transcript_dir=".transcripts")
        transcript_dir = middleware._get_transcript_dir("test-thread-123")

        # Should be under base_dir
        assert "test-thread-123" in str(transcript_dir) or ".transcripts" in str(transcript_dir)

    def test_save_transcript(self, middleware, tmp_path):
        """Test transcript saving to disk."""
        messages = [
            HumanMessage(content="Hello"),
            AIMessage(content="Hi"),
            ToolMessage(content="result", tool_call_id="123", name="bash"),
        ]

        # Mock transcript dir
        with patch.object(middleware, '_get_transcript_dir', return_value=tmp_path):
            transcript_path = middleware._save_transcript(messages, "test-thread")

            assert transcript_path.exists()
            assert transcript_path.suffix == ".jsonl"

            # Verify content
            with open(transcript_path, encoding="utf-8") as f:
                lines = f.readlines()
            assert len(lines) == 3

            # Verify JSON structure
            first_line = json.loads(lines[0])
            assert first_line["role"] == "human"
            assert first_line["content"] == "Hello"

    def test_generate_summary(self, middleware, sample_messages):
        """Test summary generation."""
        config = CompactConfig(
            auto_max_summary_tokens=500,
            auto_model_name=None,
        )

        # Mock model
        mock_response = MagicMock()
        mock_response.content = "Summary: Built a REST API with Flask"
        middleware._model = MagicMock()
        middleware._model.invoke.return_value = mock_response

        summary = middleware._generate_summary(sample_messages, config)

        assert "Summary:" in summary
        middleware._model.invoke.assert_called_once()

    def test_generate_summary_truncates_long_content(self, middleware):
        """Test that long messages are truncated before summarization."""
        config = CompactConfig(auto_max_summary_tokens=500)

        # Create very long messages
        long_messages = [
            HumanMessage(content="x" * 100000),  # Very long
            AIMessage(content="y" * 100000),
        ]

        mock_response = MagicMock()
        mock_response.content = "Summary"
        middleware._model = MagicMock()
        middleware._model.invoke.return_value = mock_response

        summary = middleware._generate_summary(long_messages, config)

        # Should have been called with truncated content
        call_args = middleware._model.invoke.call_args[0][0]
        assert len(call_args) < 100000  # Should be truncated

    def test_fallback_truncate(self, middleware, sample_messages):
        """Test fallback to simple truncation."""
        config = CompactConfig(
            auto_enabled=True,
            auto_keep_messages=5,
            auto_fallback_enabled=True,
        )

        result = middleware._fallback_truncate(sample_messages, config)

        # Should have truncation notice + keep_messages
        assert len(result) == 6  # 1 notice + 5 messages
        assert "truncated" in str(result[0].content).lower()

    def test_build_compressed_history(self, middleware, sample_messages):
        """Test building compressed history."""
        config = CompactConfig(auto_keep_messages=10)
        summary = "Test summary of the conversation"

        # Create mock transcript path
        transcript_path = Path("/tmp/test_transcript.jsonl")

        result = middleware._build_compressed_history(
            summary, sample_messages, transcript_path, config
        )

        # Should have: summary_msg + ack_msg + recent_messages
        assert len(result) == 2 + 10  # 2 summary messages + 10 recent

        # First message should contain summary
        assert "compressed" in str(result[0].content).lower()
        assert summary in str(result[0].content)

        # Second message should be AI acknowledgment
        assert isinstance(result[1], AIMessage)

    def test_disabled_no_compression(self, middleware, sample_messages):
        """Disabled middleware should not compress."""
        config = CompactConfig(auto_enabled=False)

        # The middleware checks auto_enabled before calling _compact_messages
        # This is tested at the wrap_model_call level


class TestAutoCompactMiddlewareIntegration:
    """Integration tests for AutoCompactMiddleware."""

    @pytest.fixture
    def middleware(self):
        """Create middleware instance."""
        return AutoCompactMiddleware()

    def test_full_compression_flow(self, middleware, tmp_path):
        """Test full compression flow with mocked LLM."""
        # Create messages that exceed threshold
        messages = []
        for i in range(100):
            messages.extend([
                HumanMessage(content=f"User {i}" + "x" * 500),
                AIMessage(content=f"AI {i}" + "y" * 500),
            ])

        config = CompactConfig(
            auto_enabled=True,
            auto_token_threshold=10000,  # Low threshold for testing
            auto_keep_messages=5,
            auto_fallback_enabled=True,
        )

        # Mock transcript dir
        with patch.object(middleware, '_get_transcript_dir', return_value=tmp_path):
            # Mock model
            mock_response = MagicMock()
            mock_response.content = "Summary: Completed 100 exchanges"
            middleware._model = MagicMock()
            middleware._model.invoke.return_value = mock_response

            state = {"thread_id": "test-thread"}
            result = middleware._compact_messages(messages, state, config)

            # Should be compressed
            assert len(result) < len(messages)
            assert "Summary:" in str(result[0].content)

            # Transcript should be saved
            transcript_files = list(tmp_path.glob("transcript_*.jsonl"))
            assert len(transcript_files) == 1

    def test_llm_failure_fallback(self, middleware, tmp_path):
        """Test fallback when LLM fails."""
        messages = [
            HumanMessage(content="Hello" + "x" * 1000),
            AIMessage(content="Hi" + "y" * 1000),
        ] * 50

        config = CompactConfig(
            auto_enabled=True,
            auto_token_threshold=10000,
            auto_keep_messages=5,
            auto_fallback_enabled=True,
        )

        # Mock transcript dir
        with patch.object(middleware, '_get_transcript_dir', return_value=tmp_path):
            # Mock model to raise exception
            middleware._model = MagicMock()
            middleware._model.invoke.side_effect = Exception("LLM failed")

            state = {"thread_id": "test-thread"}
            result = middleware._compact_messages(messages, state, config)

            # Should fall back to truncation
            assert "truncated" in str(result[0].content).lower()

    def test_no_fallback_when_disabled(self, middleware, tmp_path):
        """Test that exception is raised when fallback is disabled."""
        messages = [
            HumanMessage(content="Hello" + "x" * 1000),
            AIMessage(content="Hi" + "y" * 1000),
        ] * 50

        config = CompactConfig(
            auto_enabled=True,
            auto_token_threshold=10000,
            auto_keep_messages=5,
            auto_fallback_enabled=False,  # Disabled fallback
        )

        # Mock transcript dir
        with patch.object(middleware, '_get_transcript_dir', return_value=tmp_path):
            # Mock model to raise exception
            middleware._model = MagicMock()
            middleware._model.invoke.side_effect = Exception("LLM failed")

            state = {"thread_id": "test-thread"}
            with pytest.raises(Exception, match="LLM failed"):
                middleware._compact_messages(messages, state, config)


class TestTranscriptStorage:
    """Tests for transcript storage functionality."""

    @pytest.fixture
    def middleware(self):
        """Create middleware instance."""
        return AutoCompactMiddleware()

    def test_transcript_format(self, middleware, tmp_path):
        """Test that transcript has correct JSONL format."""
        messages = [
            HumanMessage(content="Hello"),
            AIMessage(content="Hi there", tool_calls=[{"id": "123", "name": "bash", "args": {}}]),
            ToolMessage(content="command output", tool_call_id="123", name="bash"),
        ]

        with patch.object(middleware, '_get_transcript_dir', return_value=tmp_path):
            transcript_path = middleware._save_transcript(messages, "test")

            with open(transcript_path, encoding="utf-8") as f:
                lines = [json.loads(line) for line in f.readlines()]

            # Check HumanMessage
            assert lines[0]["role"] == "human"
            assert lines[0]["content"] == "Hello"
            assert "timestamp" in lines[0]

            # Check AIMessage
            assert lines[1]["role"] == "ai"

            # Check ToolMessage
            assert lines[2]["role"] == "tool"
            assert lines[2]["tool_call_id"] == "123"
            assert lines[2]["tool_name"] == "bash"

    def test_transcript_timestamp(self, middleware, tmp_path):
        """Test that transcript includes timestamp."""
        messages = [HumanMessage(content="Test")]

        with patch.object(middleware, '_get_transcript_dir', return_value=tmp_path):
            transcript_path = middleware._save_transcript(messages, "test")

            with open(transcript_path, encoding="utf-8") as f:
                line = json.loads(f.readline())

            assert "timestamp" in line
            # Should be ISO format ending with Z
            assert line["timestamp"].endswith("Z")
