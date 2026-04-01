"""Unit tests for Layer 1: Micro Compact Middleware."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agents.middlewares.micro_compact_middleware import (
    MicroCompactMiddleware,
    _contains_error,
    _detect_scene_from_messages,
    _estimate_tokens,
    _get_scene_strategy,
)
from src.agents.memory.retrieval import SceneType
from src.config.compact_config import CompactConfig, get_tool_compact_strategy


class TestEstimateTokens:
    """Tests for token estimation."""

    def test_empty_messages(self):
        """Empty messages should have 0 tokens."""
        messages = []
        assert _estimate_tokens(messages) == 0

    def test_short_message(self):
        """Short message token estimation."""
        messages = [HumanMessage(content="Hello world")]  # 11 chars ~ 2-3 tokens
        tokens = _estimate_tokens(messages)
        assert 2 <= tokens <= 3

    def test_long_message(self):
        """Long message token estimation."""
        content = "x" * 4000  # ~1000 tokens
        messages = [HumanMessage(content=content)]
        assert _estimate_tokens(messages) == 1000


class TestContainsError:
    """Tests for error detection in content."""

    def test_no_error(self):
        """Normal content should not be detected as error."""
        assert not _contains_error("This is a normal output")
        assert not _contains_error("Success: operation completed")

    def test_error_indicators(self):
        """Content with error indicators should be detected."""
        assert _contains_error("Error: file not found")
        assert _contains_error("Exception: ValueError")
        assert _contains_error("Traceback (most recent call last)")
        assert _contains_error("Failed to connect")

    def test_chinese_errors(self):
        """Chinese error indicators should be detected."""
        assert _contains_error("错误：文件不存在")
        assert _contains_error("发生异常")
        assert _contains_error("操作失败")


class TestGetToolCompactStrategy:
    """Tests for tool compression strategy."""

    def test_never_compress_tools(self):
        """Tools in never list should return 'never'."""
        assert get_tool_compact_strategy("ask_clarification") == "never"
        assert get_tool_compact_strategy("write_todos") == "never"

    def test_cautious_compress_tools(self):
        """Tools in cautious list should return 'cautious'."""
        assert get_tool_compact_strategy("read_file") == "cautious"
        assert get_tool_compact_strategy("str_replace") == "cautious"
        assert get_tool_compact_strategy("view_image") == "cautious"

    def test_safe_compress_tools(self):
        """Tools not in cautious or never should return 'safe'."""
        assert get_tool_compact_strategy("bash") == "safe"
        assert get_tool_compact_strategy("ls") == "safe"
        assert get_tool_compact_strategy("write_file") == "safe"
        assert get_tool_compact_strategy("unknown_tool") == "safe"


class TestDetectSceneFromMessages:
    """Tests for scene detection from messages."""

    def test_code_writing_scene(self):
        """Code writing scene detection."""
        messages = [
            HumanMessage(content="帮我写个登录接口"),
        ]
        scene = _detect_scene_from_messages(messages)
        assert scene == SceneType.CODE_WRITING

    def test_debugging_scene(self):
        """Debugging scene detection."""
        messages = [
            HumanMessage(content="这个bug怎么修"),
        ]
        scene = _detect_scene_from_messages(messages)
        assert scene == SceneType.DEBUGGING

    def test_learning_scene(self):
        """Learning scene detection."""
        messages = [
            HumanMessage(content="怎么学习Rust"),
        ]
        scene = _detect_scene_from_messages(messages)
        assert scene == SceneType.LEARNING

    def test_general_scene(self):
        """General scene for unclear input."""
        messages = [
            HumanMessage(content="你好"),
        ]
        scene = _detect_scene_from_messages(messages)
        assert scene == SceneType.GENERAL


class TestGetSceneStrategy:
    """Tests for scene-specific strategy."""

    def test_code_writing_strategy(self):
        """Code writing scene should preserve read_file."""
        config = CompactConfig()
        strategy = _get_scene_strategy(config, SceneType.CODE_WRITING)
        assert "read_file" in strategy["preserve_tools"]
        assert strategy["micro_keep_recent"] == 5

    def test_debugging_strategy(self):
        """Debugging scene should preserve errors."""
        config = CompactConfig()
        strategy = _get_scene_strategy(config, SceneType.DEBUGGING)
        assert strategy["preserve_errors"] is True
        assert strategy["micro_keep_recent"] == 10

    def test_default_strategy(self):
        """General scene uses default config."""
        config = CompactConfig()
        strategy = _get_scene_strategy(config, SceneType.GENERAL)
        assert strategy["micro_keep_recent"] == config.micro_keep_recent


class TestMicroCompactMiddleware:
    """Tests for MicroCompactMiddleware compression logic."""

    @pytest.fixture
    def middleware(self):
        """Create middleware instance."""
        return MicroCompactMiddleware()

    @pytest.fixture
    def sample_messages_with_tool_results(self):
        """Create sample messages with multiple tool results."""
        return [
            HumanMessage(content="Read a file"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "read_file", "args": {"path": "test.py"}}]
            ),
            ToolMessage(
                content="x" * 1000,  # Long content
                tool_call_id="call_1",
                name="read_file",
            ),
            AIMessage(content="I read the file"),
            HumanMessage(content="Run a command"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_2", "name": "bash", "args": {"command": "ls"}}]
            ),
            ToolMessage(
                content="y" * 1000,  # Long content
                tool_call_id="call_2",
                name="bash",
            ),
            AIMessage(content="Command executed"),
            HumanMessage(content="Read another file"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_3", "name": "read_file", "args": {"path": "test2.py"}}]
            ),
            ToolMessage(
                content="z" * 1000,  # Long content
                tool_call_id="call_3",
                name="read_file",
            ),
            AIMessage(content="Done"),
        ]

    def test_no_compression_few_results(self, middleware):
        """Should not compress if there are few tool results."""
        messages = [
            HumanMessage(content="Read a file"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "read_file", "args": {}}]
            ),
            ToolMessage(content="short", tool_call_id="call_1"),
        ]
        config = CompactConfig(micro_keep_recent=3)
        result = middleware._compress_tool_results(messages, config)
        assert result is None  # No compression needed

    def test_compress_old_results(self, middleware, sample_messages_with_tool_results):
        """Old tool results should be compressed."""
        config = CompactConfig(
            micro_enabled=True,
            micro_keep_recent=2,
            micro_min_content_length=100,
            micro_smart_mode=False,  # Disable smart mode for predictable behavior
        )
        result = middleware._compress_tool_results(sample_messages_with_tool_results, config)

        assert result is not None
        # First tool result should be compressed
        assert "[Previous: used read_file]" in str(result[2].content)
        # Recent tool results should be intact
        assert "[Previous:" not in str(result[6].content)
        assert "[Previous:" not in str(result[10].content)

    def test_short_content_not_compressed(self, middleware):
        """Short content should not be compressed."""
        messages = [
            HumanMessage(content="Read"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "bash", "args": {}}]
            ),
            ToolMessage(content="OK", tool_call_id="call_1"),  # Short content
            HumanMessage(content="Read again"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_2", "name": "bash", "args": {}}]
            ),
            ToolMessage(content="Done", tool_call_id="call_2"),
            HumanMessage(content="Read more"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_3", "name": "bash", "args": {}}]
            ),
            ToolMessage(content="End", tool_call_id="call_3"),
        ]
        config = CompactConfig(
            micro_enabled=True,
            micro_keep_recent=1,
            micro_min_content_length=100,
        )
        result = middleware._compress_tool_results(messages, config)

        # All tool results are short, should not compress
        if result is not None:
            assert "[Previous:" not in str(result[2].content)

    def test_never_compress_tools_preserved(self, middleware):
        """Tools with 'never' strategy should not be compressed."""
        messages = [
            HumanMessage(content="Ask"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "ask_clarification", "args": {}}]
            ),
            ToolMessage(
                content="x" * 1000,  # Long content
                tool_call_id="call_1",
                name="ask_clarification",
            ),
            HumanMessage(content="Another"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_2", "name": "bash", "args": {}}]
            ),
            ToolMessage(
                content="y" * 1000,
                tool_call_id="call_2",
                name="bash",
            ),
        ]
        config = CompactConfig(
            micro_enabled=True,
            micro_keep_recent=1,
            micro_min_content_length=100,
            micro_smart_mode=False,
        )
        result = middleware._compress_tool_results(messages, config)

        assert result is not None
        # ask_clarification should NOT be compressed
        assert "[Previous:" not in str(result[2].content)
        # bash should be compressed
        assert "[Previous: used bash]" in str(result[5].content)

    def test_disabled_no_compression(self, middleware, sample_messages_with_tool_results):
        """Disabled middleware should not compress."""
        config = CompactConfig(micro_enabled=False)
        result = middleware._compress_tool_results(sample_messages_with_tool_results, config)
        assert result is None


class TestMicroCompactSmartMode:
    """Tests for smart mode compression."""

    @pytest.fixture
    def middleware(self):
        """Create middleware instance."""
        return MicroCompactMiddleware()

    def test_code_writing_preserves_read_file(self, middleware):
        """In code writing mode, read_file should be preserved."""
        messages = [
            HumanMessage(content="帮我写个登录接口"),  # Code writing scene
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "read_file", "args": {}}]
            ),
            ToolMessage(
                content="x" * 6000,  # Large content
                tool_call_id="call_1",
                name="read_file",
            ),
            HumanMessage(content="Continue"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_2", "name": "bash", "args": {}}]
            ),
            ToolMessage(
                content="y" * 6000,
                tool_call_id="call_2",
                name="bash",
            ),
        ]
        config = CompactConfig(
            micro_enabled=True,
            micro_keep_recent=1,
            micro_min_content_length=100,
            micro_smart_mode=True,
        )
        result = middleware._compress_tool_results(messages, config)

        assert result is not None
        # read_file should be preserved in code writing mode
        assert "[Previous:" not in str(result[2].content)
        # bash should be compressed
        assert "[Previous: used bash]" in str(result[5].content)

    def test_debugging_preserves_errors(self, middleware):
        """In debugging mode, error messages should be preserved."""
        messages = [
            HumanMessage(content="这个bug怎么修"),  # Debugging scene
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "bash", "args": {}}]
            ),
            ToolMessage(
                content="Error: something went wrong" + "x" * 6000,  # Error + large content
                tool_call_id="call_1",
                name="bash",
            ),
            HumanMessage(content="Continue"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_2", "name": "bash", "args": {}}]
            ),
            ToolMessage(
                content="Success" + "y" * 6000,
                tool_call_id="call_2",
                name="bash",
            ),
        ]
        config = CompactConfig(
            micro_enabled=True,
            micro_keep_recent=1,
            micro_min_content_length=100,
            micro_smart_mode=True,
        )
        result = middleware._compress_tool_results(messages, config)

        assert result is not None
        # Error message should be preserved
        assert "Error:" in str(result[2].content)
        assert "[Previous:" not in str(result[2].content)
