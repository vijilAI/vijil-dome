"""Framework-neutral core for hook-based adapters: where checks run, and one Dome session per conversation."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from vijil_dome.frv.checkpoints import AsyncCheckpoint
from vijil_dome.frv.client import AsyncDomeNormsClient
from vijil_dome.frv.langgraph import AsyncDomeGuard
from vijil_dome.frv.models import BLOCKED_MESSAGE, Ended, Verdict
from vijil_dome.frv.session import AsyncSession

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Placement:
    before: AsyncCheckpoint | None = None
    after: AsyncCheckpoint | None = None


@dataclass(frozen=True)
class Placements:
    """Which checkpoint runs where: on the user's message, on the final reply, and around each tool."""

    user_input: AsyncCheckpoint | None = None
    final_response: AsyncCheckpoint | None = None
    tool: Placement = Placement()
    tools: Mapping[str, Placement] = field(default_factory=dict)

    def for_tool(self, name: str) -> Placement:
        return self.tools.get(name, self.tool)


def policy_message(verdict: Verdict) -> str:
    return f"[Policy] {verdict.message}"


def shared_guard(client: AsyncDomeNormsClient) -> AsyncDomeGuard:
    if not hasattr(client, "_hook_guard"):
        client._hook_guard = AsyncDomeGuard(client)  # type: ignore[attr-defined]
    return client._hook_guard  # type: ignore[attr-defined, no-any-return]


class HookCore:
    """Runs the checkpoints of a :class:`Placements` in the conversation's Dome session. Every core on one client shares
    its sessions, so several agents with the same conversation id write to one session."""

    def __init__(self, client: AsyncDomeNormsClient, placements: Placements, blocked_message: str = BLOCKED_MESSAGE) -> None:
        self.client, self.placements, self.blocked_message = client, placements, blocked_message
        self._guard = shared_guard(client)

    @staticmethod
    def _config(conversation: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": conversation}}

    def user_message(self, verdict: Verdict) -> str:
        """The text a user gets for a blocked message or reply; the log keeps which rules denied it."""
        if verdict.denied:
            logger.warning("dome denied a message or reply: %s", verdict.message)
        return verdict.user_message(self.blocked_message)

    async def session(self, conversation: str) -> AsyncSession:
        return await self._guard.session(self._config(conversation))

    async def end(self, conversation: str) -> Ended | None:
        return await self._guard.end(self._config(conversation))

    async def _check(self, conversation: str, checkpoint: AsyncCheckpoint | None, agent: str = "", **event: Any) -> Verdict | None:
        if checkpoint is None:
            return None
        session = await self._guard.session(self._config(conversation))
        fields: dict[str, Any] = {"agent": agent, **event} if agent else event
        return await checkpoint.check(session=session, **fields)

    async def user_input(self, conversation: str, text: str, agent: str = "") -> Verdict | None:
        return await self._check(conversation, self.placements.user_input, agent, text=text)

    async def final_response(self, conversation: str, text: str, agent: str = "") -> Verdict | None:
        return await self._check(conversation, self.placements.final_response, agent, text=text)

    async def tool_call(self, conversation: str, tool: str, args: Mapping[str, Any], call_id: str, agent: str = "") -> Verdict | None:
        return await self._check(conversation, self.placements.for_tool(tool).before, agent, tool=tool, args=dict(args), call_id=call_id)

    async def tool_result(self, conversation: str, tool: str, args: Mapping[str, Any], call_id: str, *,
                          result: Any = None, error: str | None = None, agent: str = "",
                          extra: Mapping[str, Any] | None = None) -> Verdict | None:
        fields = {"error": error} if error is not None else {"result": result}
        fields.update(extra or {})
        return await self._check(conversation, self.placements.for_tool(tool).after, agent, tool=tool, args=dict(args), call_id=call_id, **fields)
