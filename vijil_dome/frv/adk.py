"""Google ADK plugin: check the user's message, each tool call and result, and the final reply."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from google.adk.agents import SequentialAgent
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from vijil_dome.frv.client import AsyncDomeNormsClient
from vijil_dome.frv.hooks import HookCore, Placements, policy_message
from vijil_dome.frv.models import BLOCKED_MESSAGE, Ended
from vijil_dome.frv.session import AsyncSession


def text_of(content: types.Content | None) -> str:
    return "".join(part.text or "" for part in (content.parts if content else None) or [])


def is_final_reply(response: LlmResponse) -> bool:
    parts = (response.content.parts if response.content else None) or []
    return not response.partial and bool(text_of(response.content)) and not any(part.function_call for part in parts)


def ends_invocation(agent: Any) -> bool:
    """False for a non-last step of a sequential pipeline; loop and parallel children are checked, since any may be the last."""
    while (parent := agent.parent_agent) is not None:
        if isinstance(parent, SequentialAgent) and parent.sub_agents[-1] is not agent:
            return False
        agent = parent
    return True


def conversation_key(app_name: str, user_id: str, session_id: str) -> str:
    """A server session ID for an ADK session: its readable ID, and a digest of all three parts so that equal
    session IDs under different apps or users, or IDs with characters the server refuses, never collide."""
    digest = hashlib.sha256(json.dumps([app_name, user_id, session_id]).encode()).hexdigest()[:24]
    return f"{re.sub(r'[^A-Za-z0-9._:-]', '_', session_id)[:64]}-{digest}"


def model_text(message: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part(text=message)])


class DomePlugin(BasePlugin):
    """One Dome session per ADK session; ``unwrap_result`` shows sensors a tool's bare return, not ADK's ``{"result": v}``.
    ``blocked_message`` is what the user reads when their message or the reply is denied."""

    def __init__(self, client: AsyncDomeNormsClient, placements: Placements, *, name: str = "dome", unwrap_result: bool = False,
                 blocked_message: str = BLOCKED_MESSAGE) -> None:
        super().__init__(name=name)
        self._unwrap_result = unwrap_result
        self.core = HookCore(client, placements, blocked_message)
        self._held_back: set[tuple[str, str]] = set()
        self._input_checked: set[str] = set()

    @staticmethod
    def _key(context: CallbackContext) -> str:
        session = context.session
        return conversation_key(session.app_name, session.user_id, session.id)

    @classmethod
    def _call(cls, tool_context: ToolContext) -> tuple[str, str]:
        return cls._key(tool_context), tool_context.function_call_id or ""

    def _shown(self, result: Any) -> Any:
        return result["result"] if self._unwrap_result and isinstance(result, dict) and list(result) == ["result"] else result

    async def session(self, session_id: str, *, app_name: str, user_id: str) -> AsyncSession:
        """The Dome session the plugin uses for an ADK session, for checks of your own."""
        return await self.core.session(conversation_key(app_name, user_id, session_id))

    async def end(self, session_id: str, *, app_name: str, user_id: str) -> Ended | None:
        return await self.core.end(conversation_key(app_name, user_id, session_id))

    async def before_agent_callback(self, *, agent: BaseAgent, callback_context: CallbackContext) -> types.Content | None:
        if callback_context.invocation_id in self._input_checked:
            return None
        self._input_checked.add(callback_context.invocation_id)
        verdict = await self.core.user_input(self._key(callback_context), text_of(callback_context.user_content), agent.name)
        return model_text(self.core.user_message(verdict)) if verdict and verdict.blocked else None

    async def before_tool_callback(self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext) -> dict | None:
        verdict = await self.core.tool_call(self._key(tool_context), tool.name, tool_args, tool_context.function_call_id or "", tool_context.agent_name)
        if verdict and verdict.blocked:
            self._held_back.add(self._call(tool_context))
            return {"error": policy_message(verdict)}
        return None

    async def after_tool_callback(self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext, result: Any) -> dict | None:
        if self._call(tool_context) in self._held_back:
            self._held_back.discard(self._call(tool_context))
            return None
        error = result.get("error") if isinstance(result, dict) else None
        verdict = await self.core.tool_result(
            self._key(tool_context), tool.name, tool_args, tool_context.function_call_id or "",
            result=None if error else self._shown(result), error=str(error) if error else None, agent=tool_context.agent_name,
        )
        return {"error": policy_message(verdict)} if verdict and verdict.blocked else None

    async def after_model_callback(self, *, callback_context: CallbackContext, llm_response: LlmResponse) -> LlmResponse | None:
        if not is_final_reply(llm_response) or not ends_invocation(callback_context._invocation_context.agent):
            return None
        verdict = await self.core.final_response(self._key(callback_context), text_of(llm_response.content), callback_context.agent_name)
        return LlmResponse(content=model_text(self.core.user_message(verdict))) if verdict and verdict.blocked else None

    async def after_run_callback(self, *, invocation_context: Any) -> None:
        self._input_checked.discard(invocation_context.invocation_id)
