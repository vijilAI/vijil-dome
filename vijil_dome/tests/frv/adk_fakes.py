"""A scripted ADK model and a runner helper, so ADK agents can be driven without a network."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.apps import App
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types


def call(name: str, **args: Any) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))]))


def say(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


class ScriptedLlm(BaseLlm):
    """Plays its script one response per model turn and keeps every request it was sent."""

    model: str = "scripted"
    script: list[LlmResponse]
    requests: list[LlmRequest] = []

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        self.requests.append(llm_request)
        yield self.script.pop(0)

    def tool_results_seen(self) -> list[dict[str, Any]]:
        parts = [p for request in self.requests for c in request.contents for p in c.parts or [] if p.function_response]
        return [p.function_response.response or {} for p in parts]


class AdkRun:
    """An ADK agent with plugins, in an in-memory session service; ``ask`` returns the final reply text."""

    def __init__(self, agent: BaseAgent, plugins: list[BasePlugin]) -> None:
        self.sessions = InMemorySessionService()
        self.runner = Runner(app=App(name="frv_test", root_agent=agent, plugins=plugins), session_service=self.sessions)

    async def ask(self, text: str, session_id: str = "adk-1", user_id: str = "u") -> str:
        if not await self.sessions.get_session(app_name="frv_test", user_id=user_id, session_id=session_id):
            await self.sessions.create_session(app_name="frv_test", user_id=user_id, session_id=session_id)
        reply = ""
        message = types.Content(role="user", parts=[types.Part(text=text)])
        async for event in self.runner.run_async(user_id=user_id, session_id=session_id, new_message=message):
            if event.is_final_response() and event.content:
                reply = "".join(p.text or "" for p in event.content.parts or [])
        return reply
