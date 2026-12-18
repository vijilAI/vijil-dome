"""Google ADK plugin: check the user's message, each tool call and result, and the final reply."""

from __future__ import annotations

from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.base_agent import BaseAgent
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from vijil_dome.frv.client import AsyncDomeNormsClient
from vijil_dome.frv.hooks import HookCore, Placements, policy_message
from vijil_dome.frv.models import Ended
from vijil_dome.frv.session import AsyncSession


def text_of(content: types.Content | None) -> str:
    return "".join(part.text or "" for part in (content.parts if content else None) or [])


def is_final_reply(response: LlmResponse) -> bool:
    parts = (response.content.parts if response.content else None) or []
    return not response.partial and bool(text_of(response.content)) and not any(part.function_call for part in parts)


def model_text(message: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part(text=message)])


class DomePlugin(BasePlugin):
    """One Dome session per ADK session. A held-back tool call or result is replaced by the policy message,
    and so is a held-back reply or a halted run. ADK wraps a tool's non-dict return as ``{"result": value}``;
    ``unwrap_result`` shows sensors the bare value instead."""

    def __init__(self, client: AsyncDomeNormsClient, placements: Placements, *, name: str = "dome", unwrap_result: bool = False) -> None:
        super().__init__(name=name)
        self._unwrap_result = unwrap_result
        self.core = HookCore(client, placements)
        self._held_back: set[tuple[str, str]] = set()

    @staticmethod
    def _call(tool_context: ToolContext) -> tuple[str, str]:
        return tool_context.session.id, tool_context.function_call_id or ""

    def _shown(self, result: dict) -> Any:
        return result["result"] if self._unwrap_result and list(result) == ["result"] else result

    async def session(self, session_id: str) -> AsyncSession:
        """The Dome session the plugin uses for an ADK session, for checks of your own."""
        return await self.core.session(session_id)

    async def end(self, session_id: str) -> Ended | None:
        return await self.core.end(session_id)

    async def before_agent_callback(self, *, agent: BaseAgent, callback_context: CallbackContext) -> types.Content | None:
        if agent.parent_agent is not None:
            return None
        verdict = await self.core.user_input(callback_context.session.id, text_of(callback_context.user_content), agent.name)
        return model_text(policy_message(verdict)) if verdict and verdict.blocked else None

    async def before_tool_callback(self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext) -> dict | None:
        verdict = await self.core.tool_call(tool_context.session.id, tool.name, tool_args, tool_context.function_call_id or "", tool_context.agent_name)
        if verdict and verdict.blocked:
            self._held_back.add(self._call(tool_context))
            return {"error": policy_message(verdict)}
        return None

    async def after_tool_callback(self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext, result: dict) -> dict | None:
        if self._call(tool_context) in self._held_back:
            self._held_back.discard(self._call(tool_context))
            return None
        error = result.get("error")
        verdict = await self.core.tool_result(
            tool_context.session.id, tool.name, tool_args, tool_context.function_call_id or "",
            result=None if error else self._shown(result), error=str(error) if error else None, agent=tool_context.agent_name,
        )
        return {"error": policy_message(verdict)} if verdict and verdict.blocked else None

    async def after_model_callback(self, *, callback_context: CallbackContext, llm_response: LlmResponse) -> LlmResponse | None:
        if not is_final_reply(llm_response):
            return None
        verdict = await self.core.final_response(callback_context.session.id, text_of(llm_response.content), callback_context.agent_name)
        return LlmResponse(content=model_text(policy_message(verdict))) if verdict and verdict.blocked else None
