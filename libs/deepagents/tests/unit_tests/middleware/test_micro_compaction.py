"""Unit tests for ``MicroCompactionMiddleware``."""

import asyncio
import time
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from deepagents.middleware.micro_compaction import (
    CLEARED_CONTENT,
    DEFAULT_AGE_THRESHOLD_SECONDS,
    DEFAULT_COMPACTABLE_TOOLS,
    DEFAULT_KEEP_RECENT,
    MicroCompactionMiddleware,
    _is_already_cleared,
    _is_error_result,
)

if TYPE_CHECKING:
    from langchain.agents.middleware.types import AgentState


def _make_tool_pair(
    tool_call_id: str,
    tool_name: str,
    result_content: str = "some result",
    *,
    error: bool = False,
) -> tuple[AIMessage, ToolMessage]:
    """Create an AIMessage with a tool call and its corresponding ToolMessage."""
    ai = AIMessage(
        content="",
        id=f"ai-{tool_call_id}",
        tool_calls=[{"id": tool_call_id, "name": tool_name, "args": {}}],
    )
    tm = ToolMessage(
        content=result_content,
        tool_call_id=tool_call_id,
        name=tool_name,
        id=f"tool-{tool_call_id}",
        status="error" if error else "success",
    )
    return ai, tm


def _build_conversation(
    tool_pairs: list[tuple[str, str]],
    *,
    extra_recent_human: int = 0,
    errors: set[str] | None = None,
) -> list[BaseMessage]:
    """Build a conversation from (tool_call_id, tool_name) pairs.

    Args:
        tool_pairs: List of (tool_call_id, tool_name) tuples.
        extra_recent_human: Number of trailing HumanMessages to add.
        errors: Set of tool_call_ids that should be error results.
    """
    errors = errors or set()
    messages: list[BaseMessage] = [HumanMessage(content="Hello", id="h-0")]
    for tid, tname in tool_pairs:
        ai, tm = _make_tool_pair(tid, tname, error=(tid in errors))
        messages.extend([ai, tm])
    messages.extend(HumanMessage(content=f"Follow-up {i}", id=f"h-follow-{i}") for i in range(extra_recent_human))
    return messages


def _make_request(messages: list[BaseMessage]) -> ModelRequest:
    """Create a minimal ModelRequest for testing."""
    state = cast("AgentState[Any]", {"messages": messages})
    runtime = MagicMock()
    runtime.context = {}
    runtime.stream_writer = MagicMock()
    runtime.store = None
    del runtime.config
    model = MagicMock()
    model._llm_type = "test"
    return ModelRequest(
        model=model,
        messages=messages,
        system_message=None,
        tools=[],
        runtime=runtime,
        state=state,
    )


def _passthrough_handler(request: ModelRequest) -> ModelResponse:
    """Handler that records the request it receives and returns a mock response."""
    response = MagicMock(spec=ModelResponse)
    response._request = request
    return response


async def _async_passthrough_handler(request: ModelRequest) -> ModelResponse:
    """Async version of passthrough handler."""
    return _passthrough_handler(request)


def _run_middleware(
    mw: MicroCompactionMiddleware,
    messages: list[BaseMessage],
) -> list[BaseMessage]:
    """Run the middleware and return the messages passed to the handler."""
    request = _make_request(messages)
    result = mw.wrap_model_call(request, _passthrough_handler)
    return result._request.messages


def _run_middleware_async(
    mw: MicroCompactionMiddleware,
    messages: list[BaseMessage],
) -> list[BaseMessage]:
    """Async variant of ``_run_middleware``."""
    request = _make_request(messages)
    result = asyncio.run(mw.awrap_model_call(request, _async_passthrough_handler))
    return result._request.messages


class TestConstruction:
    """Tests for middleware initialization."""

    def test_defaults(self) -> None:
        mw = MicroCompactionMiddleware()
        assert mw._age_threshold == DEFAULT_AGE_THRESHOLD_SECONDS
        assert mw._keep_recent == DEFAULT_KEEP_RECENT
        assert mw._compactable_tools == DEFAULT_COMPACTABLE_TOOLS

    def test_custom_params(self) -> None:
        tools = frozenset({"custom_tool"})
        mw = MicroCompactionMiddleware(
            age_threshold_seconds=60.0,
            keep_recent=3,
            compactable_tools=tools,
        )
        assert mw._age_threshold == 60.0
        assert mw._keep_recent == 3
        assert mw._compactable_tools == tools

    def test_keep_recent_minimum_is_one(self) -> None:
        mw = MicroCompactionMiddleware(keep_recent=0)
        assert mw._keep_recent == 1

        mw2 = MicroCompactionMiddleware(keep_recent=-5)
        assert mw2._keep_recent == 1


class TestTimestampRegistration:
    """Tests for _register_timestamps."""

    def test_registers_new_tool_messages(self) -> None:
        mw = MicroCompactionMiddleware()
        _, tm1 = _make_tool_pair("tc-1", "read_file")
        _, tm2 = _make_tool_pair("tc-2", "grep")
        mw._register_timestamps([tm1, tm2], 100.0)
        assert mw._tool_timestamps == {"tc-1": 100.0, "tc-2": 100.0}

    def test_does_not_overwrite_existing(self) -> None:
        mw = MicroCompactionMiddleware()
        _, tm = _make_tool_pair("tc-1", "read_file")
        mw._register_timestamps([tm], 100.0)
        mw._register_timestamps([tm], 200.0)
        assert mw._tool_timestamps["tc-1"] == 100.0

    def test_ignores_non_tool_messages(self) -> None:
        mw = MicroCompactionMiddleware()
        mw._register_timestamps(
            [HumanMessage(content="hi"), AIMessage(content="hello")],
            100.0,
        )
        assert mw._tool_timestamps == {}


class TestTimestampPruning:
    """Tests for _prune_stale_timestamps."""

    def test_prunes_evicted_ids(self) -> None:
        """Timestamps for messages no longer in the conversation are removed."""
        mw = MicroCompactionMiddleware()
        mw._tool_timestamps = {"tc-1": 10.0, "tc-2": 20.0, "tc-3": 30.0}
        _, tm2 = _make_tool_pair("tc-2", "read_file")
        _, tm3 = _make_tool_pair("tc-3", "grep")
        mw._prune_stale_timestamps([tm2, tm3])
        assert mw._tool_timestamps == {"tc-2": 20.0, "tc-3": 30.0}

    def test_noop_when_all_live(self) -> None:
        mw = MicroCompactionMiddleware()
        mw._tool_timestamps = {"tc-1": 10.0}
        _, tm = _make_tool_pair("tc-1", "read_file")
        mw._prune_stale_timestamps([tm])
        assert mw._tool_timestamps == {"tc-1": 10.0}

    def test_noop_on_empty_timestamps(self) -> None:
        mw = MicroCompactionMiddleware()
        _, tm = _make_tool_pair("tc-1", "read_file")
        mw._prune_stale_timestamps([tm])
        assert mw._tool_timestamps == {}

    def test_prunes_when_cardinality_equal_but_ids_differ(self) -> None:
        """One ID evicted, one new ID added — same count but stale entry must be pruned."""
        mw = MicroCompactionMiddleware()
        mw._tool_timestamps = {"tc-old": 10.0, "tc-active": 20.0}
        _, tm_active = _make_tool_pair("tc-active", "read_file")
        _, tm_new = _make_tool_pair("tc-new", "grep")
        mw._prune_stale_timestamps([tm_active, tm_new])
        assert "tc-old" not in mw._tool_timestamps
        assert mw._tool_timestamps == {"tc-active": 20.0}

    def test_pruning_in_full_pipeline(self) -> None:
        """After compaction clears messages, a subsequent call prunes timestamps."""
        mw = MicroCompactionMiddleware(age_threshold_seconds=0, keep_recent=1)
        msgs = _build_conversation([("tc-1", "read_file"), ("tc-2", "grep")])
        mw._tool_timestamps = {"tc-1": 0.0, "tc-2": 0.0}
        _run_middleware(mw, msgs)
        # Both IDs still in messages, so both timestamps still tracked
        assert "tc-1" in mw._tool_timestamps
        assert "tc-2" in mw._tool_timestamps

        # Simulate summarization evicting tc-1 from the conversation
        msgs_after_eviction = [m for m in msgs if not (isinstance(m, ToolMessage) and m.tool_call_id == "tc-1")]
        msgs_after_eviction = [
            m for m in msgs_after_eviction if not (isinstance(m, AIMessage) and any(tc["id"] == "tc-1" for tc in getattr(m, "tool_calls", [])))
        ]
        _run_middleware(mw, msgs_after_eviction)
        assert "tc-1" not in mw._tool_timestamps
        assert "tc-2" in mw._tool_timestamps


class TestCollectCompactableIds:
    """Tests for _collect_compactable_ids."""

    def test_collects_compactable_tools(self) -> None:
        mw = MicroCompactionMiddleware()
        msgs = _build_conversation(
            [
                ("tc-1", "read_file"),
                ("tc-2", "grep"),
                ("tc-3", "execute"),
            ]
        )
        ids = mw._collect_compactable_ids(msgs)
        assert ids == ["tc-1", "tc-2", "tc-3"]

    def test_skips_non_compactable_tools(self) -> None:
        mw = MicroCompactionMiddleware()
        msgs = _build_conversation(
            [
                ("tc-1", "read_file"),
                ("tc-2", "compact_conversation"),
                ("tc-3", "ask_user"),
            ]
        )
        ids = mw._collect_compactable_ids(msgs)
        assert ids == ["tc-1"]

    def test_preserves_encounter_order(self) -> None:
        mw = MicroCompactionMiddleware()
        msgs = _build_conversation(
            [
                ("tc-a", "glob"),
                ("tc-b", "read_file"),
                ("tc-c", "grep"),
            ]
        )
        ids = mw._collect_compactable_ids(msgs)
        assert ids == ["tc-a", "tc-b", "tc-c"]

    def test_deduplicates_tool_call_ids(self) -> None:
        """If the same tool_call_id appears twice, only count it once."""
        mw = MicroCompactionMiddleware()
        ai, tm = _make_tool_pair("tc-1", "read_file")
        msgs: list[BaseMessage] = [HumanMessage(content="hi"), ai, tm, tm]
        ids = mw._collect_compactable_ids(msgs)
        assert ids == ["tc-1"]

    def test_resolves_name_from_tool_message_fallback(self) -> None:
        """When AIMessage is missing, fall back to ToolMessage.name."""
        mw = MicroCompactionMiddleware()
        tm = ToolMessage(
            content="result",
            tool_call_id="tc-orphan",
            name="read_file",
            id="tm-orphan",
        )
        ids = mw._collect_compactable_ids([tm])
        assert ids == ["tc-orphan"]


class TestSelectIdsToClear:
    """Tests for _select_ids_to_clear."""

    def test_keeps_recent_n(self) -> None:
        mw = MicroCompactionMiddleware(keep_recent=2, age_threshold_seconds=0)
        mw._tool_timestamps = {"a": 0, "b": 0, "c": 0, "d": 0}
        clear = mw._select_ids_to_clear(["a", "b", "c", "d"], now=100.0)
        assert clear == {"a", "b"}

    def test_respects_age_threshold(self) -> None:
        mw = MicroCompactionMiddleware(keep_recent=1, age_threshold_seconds=60)
        mw._tool_timestamps = {"a": 50.0, "b": 80.0, "c": 95.0}
        # now=100: a=50s old (<60 threshold), b=20s, c protected by keep_recent=1
        clear = mw._select_ids_to_clear(["a", "b", "c"], now=100.0)
        assert clear == set()

        # now=120: a is 70s (>=60 → clear), b is 40s (<60 → skip)
        clear = mw._select_ids_to_clear(["a", "b", "c"], now=120.0)
        assert clear == {"a"}

    def test_empty_compactable_ids(self) -> None:
        mw = MicroCompactionMiddleware()
        clear = mw._select_ids_to_clear([], now=999.0)
        assert clear == set()

    def test_all_in_keep_window(self) -> None:
        mw = MicroCompactionMiddleware(keep_recent=5, age_threshold_seconds=0)
        mw._tool_timestamps = {"a": 0, "b": 0, "c": 0}
        clear = mw._select_ids_to_clear(["a", "b", "c"], now=100.0)
        assert clear == set()


class TestClearToolResults:
    """Tests for _clear_tool_results."""

    def test_clears_targeted_results(self) -> None:
        mw = MicroCompactionMiddleware()
        _, tm1 = _make_tool_pair("tc-1", "read_file", "big content")
        _, tm2 = _make_tool_pair("tc-2", "grep", "grep output")
        result = mw._clear_tool_results([tm1, tm2], {"tc-1"})
        assert result[0].content == CLEARED_CONTENT
        assert result[1].content == "grep output"

    def test_preserves_message_metadata(self) -> None:
        mw = MicroCompactionMiddleware()
        _, tm = _make_tool_pair("tc-1", "read_file", "big content")
        result = mw._clear_tool_results([tm], {"tc-1"})
        cleared = result[0]
        assert isinstance(cleared, ToolMessage)
        assert cleared.tool_call_id == "tc-1"
        assert cleared.name == "read_file"
        assert cleared.id == "tool-tc-1"

    def test_preserves_artifact(self) -> None:
        """The artifact field must survive clearing."""
        mw = MicroCompactionMiddleware()
        tm = ToolMessage(
            content="big content",
            tool_call_id="tc-1",
            name="read_file",
            id="tm-1",
            artifact={"full_output": "detailed data"},
        )
        result = mw._clear_tool_results([tm], {"tc-1"})
        assert result[0].content == CLEARED_CONTENT
        assert result[0].artifact == {"full_output": "detailed data"}

    def test_skips_already_cleared(self) -> None:
        mw = MicroCompactionMiddleware()
        tm = ToolMessage(
            content=CLEARED_CONTENT,
            tool_call_id="tc-1",
            name="read_file",
            id="tm-1",
        )
        result = mw._clear_tool_results([tm], {"tc-1"})
        assert result[0] is tm  # same object, not replaced

    def test_preserves_error_results(self) -> None:
        mw = MicroCompactionMiddleware()
        _, tm = _make_tool_pair("tc-1", "execute", "command failed", error=True)
        result = mw._clear_tool_results([tm], {"tc-1"})
        assert result[0].content == "command failed"

    def test_non_tool_messages_pass_through(self) -> None:
        mw = MicroCompactionMiddleware()
        human = HumanMessage(content="hi")
        ai = AIMessage(content="hello")
        result = mw._clear_tool_results([human, ai], {"tc-1"})
        assert result[0] is human
        assert result[1] is ai


class TestFullPipeline:
    """Integration tests for the complete middleware flow."""

    def test_no_change_when_no_compactable_tools(self) -> None:
        mw = MicroCompactionMiddleware(age_threshold_seconds=0, keep_recent=1)
        msgs = _build_conversation([("tc-1", "ask_user")])
        result = _run_middleware(mw, msgs)
        assert result == msgs

    def test_no_change_when_all_in_keep_window(self) -> None:
        mw = MicroCompactionMiddleware(age_threshold_seconds=0, keep_recent=10)
        msgs = _build_conversation(
            [
                ("tc-1", "read_file"),
                ("tc-2", "grep"),
            ]
        )
        result = _run_middleware(mw, msgs)
        assert result == msgs

    def test_clears_old_results_after_threshold(self) -> None:
        mw = MicroCompactionMiddleware(age_threshold_seconds=1, keep_recent=1)
        msgs = _build_conversation(
            [
                ("tc-1", "read_file"),
                ("tc-2", "grep"),
                ("tc-3", "glob"),
            ]
        )

        # First call: registers timestamps, nothing old enough yet
        result1 = _run_middleware(mw, msgs)
        assert all(m.content != CLEARED_CONTENT for m in result1 if isinstance(m, ToolMessage))

        # Wait for threshold
        time.sleep(1.1)

        # Second call: tc-1 and tc-2 should be cleared (tc-3 is keep_recent=1)
        result2 = _run_middleware(mw, msgs)
        tool_msgs = [m for m in result2 if isinstance(m, ToolMessage)]
        assert tool_msgs[0].content == CLEARED_CONTENT  # tc-1
        assert tool_msgs[1].content == CLEARED_CONTENT  # tc-2
        assert tool_msgs[2].content != CLEARED_CONTENT  # tc-3 kept

    def test_idempotent_on_repeated_calls(self) -> None:
        mw = MicroCompactionMiddleware(age_threshold_seconds=0, keep_recent=1)
        msgs = _build_conversation([("tc-1", "read_file"), ("tc-2", "grep")])

        # Force old timestamps
        mw._tool_timestamps = {"tc-1": 0, "tc-2": 0}
        result1 = _run_middleware(mw, msgs)
        # Run again with already-cleared messages
        result2 = _run_middleware(mw, result1)
        tool_msgs = [m for m in result2 if isinstance(m, ToolMessage)]
        assert tool_msgs[0].content == CLEARED_CONTENT
        assert tool_msgs[1].content != CLEARED_CONTENT  # kept

    def test_error_results_never_cleared(self) -> None:
        mw = MicroCompactionMiddleware(age_threshold_seconds=0, keep_recent=1)
        msgs = _build_conversation(
            [("tc-1", "execute"), ("tc-2", "read_file")],
            errors={"tc-1"},
        )
        mw._tool_timestamps = {"tc-1": 0, "tc-2": 0}
        result = _run_middleware(mw, msgs)
        tool_msgs = [m for m in result if isinstance(m, ToolMessage)]
        # tc-1 is error → preserved; tc-2 is keep_recent=1 → preserved
        assert tool_msgs[0].content != CLEARED_CONTENT
        assert tool_msgs[1].content != CLEARED_CONTENT

    def test_mixed_compactable_and_non_compactable(self) -> None:
        mw = MicroCompactionMiddleware(age_threshold_seconds=0, keep_recent=1)
        msgs = _build_conversation(
            [
                ("tc-1", "read_file"),
                ("tc-2", "ask_user"),
                ("tc-3", "grep"),
            ]
        )
        mw._tool_timestamps = {"tc-1": 0, "tc-2": 0, "tc-3": 0}
        result = _run_middleware(mw, msgs)
        tool_msgs = [m for m in result if isinstance(m, ToolMessage)]
        # tc-1: compactable, old → cleared
        assert tool_msgs[0].content == CLEARED_CONTENT
        # tc-2: non-compactable → untouched
        assert tool_msgs[1].content == "some result"
        # tc-3: compactable, keep_recent=1 → preserved
        assert tool_msgs[2].content != CLEARED_CONTENT

    def test_all_errors_nothing_cleared(self) -> None:
        """When all compactable results are errors, nothing is cleared."""
        mw = MicroCompactionMiddleware(age_threshold_seconds=0, keep_recent=1)
        msgs = _build_conversation(
            [("tc-1", "execute"), ("tc-2", "read_file"), ("tc-3", "grep")],
            errors={"tc-1", "tc-2"},
        )
        mw._tool_timestamps = {"tc-1": 0, "tc-2": 0, "tc-3": 0}
        result = _run_middleware(mw, msgs)
        tool_msgs = [m for m in result if isinstance(m, ToolMessage)]
        # tc-1, tc-2 are errors → preserved; tc-3 is keep_recent=1 → preserved
        assert all(m.content != CLEARED_CONTENT for m in tool_msgs)

    def test_list_content_tool_message_cleared(self) -> None:
        """ToolMessages with list content (multi-modal) are also clearable."""
        mw = MicroCompactionMiddleware(age_threshold_seconds=0, keep_recent=1)
        ai = AIMessage(
            content="",
            id="ai-1",
            tool_calls=[
                {"id": "tc-1", "name": "read_file", "args": {}},
                {"id": "tc-2", "name": "read_file", "args": {}},
            ],
        )
        tm1 = ToolMessage(
            content=[{"type": "text", "text": "large file contents here..."}],
            tool_call_id="tc-1",
            name="read_file",
            id="tm-1",
        )
        tm2 = ToolMessage(
            content="small result",
            tool_call_id="tc-2",
            name="read_file",
            id="tm-2",
        )
        msgs: list[BaseMessage] = [HumanMessage(content="hi"), ai, tm1, tm2]
        mw._tool_timestamps = {"tc-1": 0, "tc-2": 0}
        result = _run_middleware(mw, msgs)
        tool_msgs = [m for m in result if isinstance(m, ToolMessage)]
        assert tool_msgs[0].content == CLEARED_CONTENT  # list content → cleared
        assert tool_msgs[1].content == "small result"  # keep_recent=1

    def test_empty_messages(self) -> None:
        mw = MicroCompactionMiddleware()
        result = _run_middleware(mw, [])
        assert result == []

    def test_human_only_messages(self) -> None:
        mw = MicroCompactionMiddleware()
        msgs: list[BaseMessage] = [
            HumanMessage(content="hi"),
            AIMessage(content="hello"),
        ]
        result = _run_middleware(mw, msgs)
        assert result == msgs


class TestAsyncPath:
    """Tests that the async path matches sync behavior."""

    def test_async_clears_same_as_sync(self) -> None:
        msgs = _build_conversation(
            [
                ("tc-1", "read_file"),
                ("tc-2", "grep"),
                ("tc-3", "glob"),
            ]
        )

        mw_sync = MicroCompactionMiddleware(age_threshold_seconds=0, keep_recent=1)
        mw_sync._tool_timestamps = {"tc-1": 0, "tc-2": 0, "tc-3": 0}
        sync_result = _run_middleware(mw_sync, msgs)

        mw_async = MicroCompactionMiddleware(age_threshold_seconds=0, keep_recent=1)
        mw_async._tool_timestamps = {"tc-1": 0, "tc-2": 0, "tc-3": 0}
        async_result = _run_middleware_async(mw_async, msgs)

        sync_contents = [m.content for m in sync_result if isinstance(m, ToolMessage)]
        async_contents = [m.content for m in async_result if isinstance(m, ToolMessage)]
        assert sync_contents == async_contents


class TestHelperFunctions:
    """Tests for module-level helper functions."""

    def test_is_already_cleared_true(self) -> None:
        tm = ToolMessage(content=CLEARED_CONTENT, tool_call_id="x")
        assert _is_already_cleared(tm) is True

    def test_is_already_cleared_false(self) -> None:
        tm = ToolMessage(content="real content", tool_call_id="x")
        assert _is_already_cleared(tm) is False

    def test_is_already_cleared_non_string_content(self) -> None:
        tm = ToolMessage(content=[{"type": "text", "text": "hi"}], tool_call_id="x")
        assert _is_already_cleared(tm) is False

    def test_is_error_result_true(self) -> None:
        tm = ToolMessage(content="err", tool_call_id="x", status="error")
        assert _is_error_result(tm) is True

    def test_is_error_result_false(self) -> None:
        tm = ToolMessage(content="ok", tool_call_id="x", status="success")
        assert _is_error_result(tm) is False

    def test_is_error_result_no_status(self) -> None:
        tm = ToolMessage(content="ok", tool_call_id="x")
        assert _is_error_result(tm) is False


class TestDefaultCompactableTools:
    """Tests for the default tool list."""

    def test_includes_expected_tools(self) -> None:
        expected = {"read_file", "execute", "grep", "glob", "web_search", "fetch_url", "edit_file", "write_file"}
        assert expected == DEFAULT_COMPACTABLE_TOOLS

    def test_is_frozen(self) -> None:
        assert isinstance(DEFAULT_COMPACTABLE_TOOLS, frozenset)
