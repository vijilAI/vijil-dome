"""MCP client hook: check each tool call before it reaches the MCP server, and its result before the model sees it."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping
from typing import Any

from mcp import ClientSession
from mcp.types import CallToolResult, EmbeddedResource, ResourceLink, TextContent, TextResourceContents

from vijil_dome.frv.client import AsyncDomeNormsClient
from vijil_dome.frv.hooks import HookCore, Placements, policy_message
from vijil_dome.frv.models import Ended
from vijil_dome.frv.session import AsyncSession


def text_of(result: CallToolResult) -> str:
    """Every piece of text the model is shown, one block per line: text blocks, embedded resources with their URI, and what a resource link says."""
    parts = []
    for block in result.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        elif isinstance(block, EmbeddedResource) and isinstance(block.resource, TextResourceContents):
            parts.append(f"{block.resource.uri}\n{block.resource.text}")
        elif isinstance(block, ResourceLink):
            parts.append(" ".join(str(v) for v in (block.name, block.title, block.description, block.uri) if v))
    return "\n".join(parts)


def tool_output(result: CallToolResult) -> Any:
    return result.structuredContent if result.structuredContent is not None else text_of(result)


def unstructured_text(result: CallToolResult) -> dict[str, str]:
    """The model-visible text, as the ``content`` field, when it says more than ``structuredContent`` does.
    A server that returns both usually repeats the structure as JSON text; that adds nothing."""
    text = text_of(result)
    if result.structuredContent is None or not text:
        return {}
    try:
        if json.loads(text, object_pairs_hook=_no_duplicate_keys) == result.structuredContent:
            return {}
    except ValueError:
        pass
    return {"content": text}


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A repeated key hides the first value from ``json.loads``, so the text would say more than the structure does."""
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def _extra(result: CallToolResult, error: str | None) -> dict[str, Any]:
    """What sensors may read beyond ``result`` or ``error``. An error result can carry structured content too."""
    if error is not None:
        return {} if result.structuredContent is None else {"result": result.structuredContent}
    return unstructured_text(result)


def policy_result(message: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=message)], isError=True)


class DomeMCPSession:
    """Stands in for an MCP ``ClientSession`` in an agent: ``call_tool`` is checked, every other attribute is the session's."""

    def __init__(
        self,
        session: ClientSession,
        client: AsyncDomeNormsClient,
        placements: Placements,
        conversation: str,
        *,
        agent: str = "",
        new_call_id: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self._session, self._conversation, self._agent, self._new_call_id = session, conversation, agent, new_call_id
        self.core = HookCore(client, placements)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    async def dome_session(self) -> AsyncSession:
        """The Dome session this MCP session writes to, for checks of your own."""
        return await self.core.session(self._conversation)

    async def end(self) -> Ended | None:
        return await self.core.end(self._conversation)

    async def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None, *args: Any, **kwargs: Any) -> CallToolResult:
        call_id, given = self._new_call_id(), dict(arguments or {})
        verdict = await self.core.tool_call(self._conversation, name, given, call_id, self._agent)
        if verdict and verdict.blocked:
            return policy_result(policy_message(verdict))
        try:
            result = await self._session.call_tool(name, given or None, *args, **kwargs)
        except Exception as exc:
            await self.core.tool_result(self._conversation, name, given, call_id, result=None, error=str(exc), agent=self._agent)
            raise
        error = text_of(result) if result.isError else None
        verdict = await self.core.tool_result(
            self._conversation, name, given, call_id, result=None if error is not None else tool_output(result), error=error, agent=self._agent,
            extra=_extra(result, error),
        )
        return policy_result(policy_message(verdict)) if verdict and verdict.blocked else result
