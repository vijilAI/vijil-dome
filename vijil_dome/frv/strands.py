"""Strands intervention handler: check the user's message, each tool call and result, and the final reply."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from strands.hooks import AfterModelCallEvent, AfterToolCallEvent, BeforeInvocationEvent, BeforeToolCallEvent
from strands.interventions import Deny, Guide, InterventionHandler, Proceed, Transform

from vijil_dome.frv.client import AsyncDomeNormsClient
from vijil_dome.frv.hooks import HookCore, Placements
from vijil_dome.frv.models import BLOCKED_MESSAGE, Ended, Verdict
from vijil_dome.frv.session import AsyncSession, new_session_id


def message_text(message: Mapping[str, Any]) -> str:
    return "".join(block["text"] for block in message.get("content", []) if "text" in block)


def tool_output(result: Mapping[str, Any]) -> Any:
    values = [block["json"] if "json" in block else block.get("text", "") for block in result.get("content", [])]
    value = values[0] if len(values) == 1 else values
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def replace_result(message: str) -> Transform:
    def apply(event: Any) -> None:
        event.result = {**event.result, "status": "error", "content": [{"text": message}]}

    return Transform(apply=apply)


def replace_reply(message: str) -> Transform:
    def apply(event: Any) -> None:
        event.stop_response.message["content"] = [{"text": message}]

    return Transform(apply=apply)


def cancel_run(message: str) -> Transform:
    """End the run with ``message`` as written: Strands puts ``DENIED:`` or ``GUIDANCE:`` before a Deny or a Guide."""
    def apply(event: Any) -> None:
        event.cancel = message

    return Transform(apply=apply)


class DomeIntervention(InterventionHandler):
    """One Dome session per ``conversation`` (default: one per handler). A steered reply is retried with the
    guidance up to ``max_reply_retries`` times, then replaced by it. ``blocked_message`` is what
    the user reads when their message or the reply is denied."""

    name = "dome"
    on_error = "deny"

    def __init__(self, client: AsyncDomeNormsClient, placements: Placements, *,
                 conversation: str | Callable[[Any], str] | None = None, max_reply_retries: int = 2,
                 blocked_message: str = BLOCKED_MESSAGE) -> None:
        self.core = HookCore(client, placements, blocked_message)
        self._conversation = conversation or new_session_id()
        self._max_reply_retries = max_reply_retries
        self._reply_retries: dict[int, int] = {}

    def conversation(self, event: Any) -> str:
        return self._conversation(event) if callable(self._conversation) else self._conversation

    async def session(self, event: Any = None) -> AsyncSession:
        """The Dome session the hooks use, for checks of your own that belong to the same conversation."""
        return await self.core.session(self.conversation(event))

    async def end(self, event: Any = None) -> Ended | None:
        return await self.core.end(self.conversation(event))

    async def before_invocation(self, event: BeforeInvocationEvent, **kwargs: Any) -> Proceed | Transform:  # type: ignore[override]
        self._reply_retries[id(event.agent)] = 0
        messages = [m for m in event.messages or [] if m.get("role") == "user"]
        verdict = await self.core.user_input(self.conversation(event), message_text(messages[-1]), event.agent.name) if messages else None
        return cancel_run(self.core.user_message(verdict)) if verdict and verdict.blocked else Proceed()

    async def before_tool_call(self, event: BeforeToolCallEvent, **kwargs: Any) -> Proceed | Deny | Guide:  # type: ignore[override]
        use = event.tool_use
        verdict = await self.core.tool_call(self.conversation(event), use["name"], use["input"], use["toolUseId"], event.agent.name)
        return self._refuse(verdict)

    async def after_tool_call(self, event: AfterToolCallEvent, **kwargs: Any) -> Proceed | Transform:  # type: ignore[override]
        if event.cancel_message is not None:
            return Proceed()
        use, result = event.tool_use, event.result
        failed = result.get("status") == "error"
        output = tool_output(result)
        verdict = await self.core.tool_result(
            self.conversation(event), use["name"], use["input"], use["toolUseId"],
            result=None if failed else output, error=str(output) if failed else None, agent=event.agent.name,
        )
        return replace_result(verdict.message) if verdict and verdict.blocked else Proceed()

    async def after_model_call(self, event: AfterModelCallEvent, **kwargs: Any) -> Proceed | Guide | Transform:  # type: ignore[override]
        response = event.stop_response
        if response is None or response.stop_reason not in ("end_turn", "stop_sequence"):
            return Proceed()
        verdict = await self.core.final_response(self.conversation(event), message_text(response.message), event.agent.name)
        if verdict is None or verdict.allowed:
            return Proceed()
        if verdict.steered and self._reply_retries.get(id(event.agent), 0) < self._max_reply_retries:
            self._reply_retries[id(event.agent)] = self._reply_retries.get(id(event.agent), 0) + 1
            return Guide(feedback=verdict.message)
        return replace_reply(self.core.user_message(verdict))

    @staticmethod
    def _refuse(verdict: Verdict | None) -> Proceed | Deny | Guide:
        if verdict is None or verdict.allowed:
            return Proceed()
        return Guide(feedback=verdict.message) if verdict.steered else Deny(reason=verdict.message)
