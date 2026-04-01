"""Micro compaction middleware for lightweight, LLM-free token savings.

Clears the content of old ``ToolMessage`` results based on elapsed time,
preserving message structure (role, ``tool_call_id``) for API compatibility.
Runs before full summarization to reduce compaction frequency and cost.

Unlike full conversation compaction, micro compaction:

- Makes **zero** LLM calls (cost and latency = 0).
- Only touches ``ToolMessage.content``, leaving metadata intact.
- Preserves error results for debugging.
- Is idempotent — already-cleared messages are skipped.

Typical token savings are 30-50% in long sessions where tool results
dominate the context window.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.types import (
        ExtendedModelResponse,
        ModelRequest,
        ModelResponse,
    )

logger = logging.getLogger(__name__)

CLEARED_CONTENT = "[Old tool result content cleared]"
"""Replacement text for cleared tool results."""

# Tool names whose results are eligible for micro compaction.
# These produce large, read-heavy output that becomes stale quickly.
DEFAULT_COMPACTABLE_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "execute",
        "grep",
        "glob",
        "web_search",
        "fetch_url",
        "edit_file",
        "write_file",
    }
)

DEFAULT_AGE_THRESHOLD_SECONDS: float = 300.0
"""Default minimum age (seconds) before a tool result becomes eligible."""

DEFAULT_KEEP_RECENT: int = 5
"""Default number of most-recent compactable results to always preserve."""


class MicroCompactionMiddleware(AgentMiddleware):
    """Clears old tool result content to save tokens without LLM calls.

    On each model call the middleware:

    1. Records timestamps for newly-seen ``ToolMessage`` instances.
    2. Identifies compactable tool results (by tool name).
    3. Protects the *keep_recent* most-recent results from clearing.
    4. Replaces the ``content`` of eligible, aged-out results with a short
       stub while preserving all other fields.

    """

    def __init__(
        self,
        *,
        age_threshold_seconds: float = DEFAULT_AGE_THRESHOLD_SECONDS,
        keep_recent: int = DEFAULT_KEEP_RECENT,
        compactable_tools: frozenset[str] | None = None,
    ) -> None:
        """Initialize the middleware.

        Args:
            age_threshold_seconds: Minimum age in seconds before a tool result
                is eligible for clearing.  Defaults to 300 (5 minutes).
            keep_recent: Number of most-recent compactable results to always
                preserve regardless of age.  Minimum 1.
            compactable_tools: Tool names whose results may be cleared.
                Defaults to ``DEFAULT_COMPACTABLE_TOOLS``.
        """
        self._age_threshold = age_threshold_seconds
        self._keep_recent = max(1, keep_recent)
        self._compactable_tools = compactable_tools or DEFAULT_COMPACTABLE_TOOLS
        # tool_call_id → monotonic timestamp of first observation
        self._tool_timestamps: dict[str, float] = {}

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse | ExtendedModelResponse],
    ) -> ModelResponse | ExtendedModelResponse:
        """Clear old tool results before the model call.

        Args:
            request: The incoming model request.
            handler: The next handler in the middleware chain.

        Returns:
            The model response from *handler*, with old tool results cleared.
        """
        modified = self._apply(request)
        return handler(modified)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse | ExtendedModelResponse]],
    ) -> ModelResponse | ExtendedModelResponse:
        """Clear old tool results before the model call (async).

        Args:
            request: The incoming model request.
            handler: The next async handler in the middleware chain.

        Returns:
            The model response from *handler*, with old tool results cleared.
        """
        modified = self._apply(request)
        return await handler(modified)

    def _apply(self, request: ModelRequest) -> ModelRequest:
        """Core micro compaction logic shared by sync and async paths."""
        messages = request.messages
        now = time.monotonic()

        self._register_timestamps(messages, now)
        self._prune_stale_timestamps(messages)

        compactable_ids = self._collect_compactable_ids(messages)
        if not compactable_ids:
            return request

        clear_ids = self._select_ids_to_clear(compactable_ids, now)
        if not clear_ids:
            return request

        new_messages = self._clear_tool_results(messages, clear_ids)
        logger.debug(
            "Micro compaction cleared %d / %d compactable tool results",
            len(clear_ids),
            len(compactable_ids),
        )
        return request.override(messages=new_messages)

    def _register_timestamps(self, messages: list[AnyMessage], now: float) -> None:
        """Record the first-seen time for each ``ToolMessage``.

        Tool results from a prior session (e.g. checkpoint restore) will not
        have an entry yet.  Register them at ``now`` so they begin aging from
        the moment the new middleware instance first observes them.
        """
        for msg in messages:
            if isinstance(msg, ToolMessage) and msg.tool_call_id and msg.tool_call_id not in self._tool_timestamps:
                self._tool_timestamps[msg.tool_call_id] = now

    def _prune_stale_timestamps(self, messages: list[AnyMessage]) -> None:
        """Remove timestamps for tool_call_ids no longer in the conversation.

        Summarization may evict old messages from the history.  Without
        pruning, ``_tool_timestamps`` would grow without bound over long
        sessions.
        """
        live_ids = {msg.tool_call_id for msg in messages if isinstance(msg, ToolMessage) and msg.tool_call_id}
        if not self._tool_timestamps.keys() <= live_ids:
            self._tool_timestamps = {k: v for k, v in self._tool_timestamps.items() if k in live_ids}

    def _collect_compactable_ids(self, messages: list[AnyMessage]) -> list[str]:
        """Return tool_call_ids for compactable tools in encounter order.

        Builds a map from ``AIMessage.tool_calls`` to resolve tool names,
        then collects matching ``ToolMessage`` ids.
        """
        # Map tool_call_id → tool_name from AIMessage tool_calls
        tool_name_by_id: dict[str, str] = {}
        for msg in messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    tc_id = tc["id"]
                    if tc_id is not None:
                        tool_name_by_id[tc_id] = tc["name"]

        ids: list[str] = []
        seen: set[str] = set()
        for msg in messages:
            if not isinstance(msg, ToolMessage) or not msg.tool_call_id:
                continue
            tid = msg.tool_call_id
            if tid in seen:
                continue
            seen.add(tid)
            tool_name = tool_name_by_id.get(tid, msg.name or "")
            if tool_name in self._compactable_tools:
                ids.append(tid)
        return ids

    def _select_ids_to_clear(
        self,
        compactable_ids: list[str],
        now: float,
    ) -> set[str]:
        """Determine which tool results to clear.

        The most-recent *keep_recent* ids are always preserved.  Of the
        remaining, only those older than *age_threshold* are cleared.
        """
        keep_set = set(compactable_ids[-self._keep_recent :])
        clear_ids: set[str] = set()
        for tid in compactable_ids:
            if tid in keep_set:
                continue
            ts = self._tool_timestamps.get(tid)
            if ts is not None and (now - ts) >= self._age_threshold:
                clear_ids.add(tid)
        return clear_ids

    def _clear_tool_results(
        self,
        messages: list[AnyMessage],
        clear_ids: set[str],
    ) -> list[AnyMessage]:
        """Replace content of targeted tool results with a short stub.

        Skips messages that are already cleared (idempotent) or that
        represent error results (preserved for debugging).
        """
        new_messages: list[AnyMessage] = []
        for msg in messages:
            if isinstance(msg, ToolMessage) and msg.tool_call_id in clear_ids and not _is_already_cleared(msg) and not _is_error_result(msg):
                new_messages.append(
                    ToolMessage(
                        content=CLEARED_CONTENT,
                        tool_call_id=msg.tool_call_id,
                        name=msg.name,
                        status=msg.status,
                        id=msg.id,
                        artifact=msg.artifact,
                    )
                )
            else:
                new_messages.append(msg)
        return new_messages


def _is_already_cleared(msg: ToolMessage) -> bool:
    """Return ``True`` if the message content was already cleared."""
    return isinstance(msg.content, str) and msg.content == CLEARED_CONTENT


def _is_error_result(msg: ToolMessage) -> bool:
    """Return ``True`` if the message represents a tool error."""
    return getattr(msg, "status", None) == "error"
