"""A scripted Strands model: each model call plays the next step, a tool call or a reply."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterable
from typing import Any

from strands.models.model import Model


def call(name: str, **args: Any) -> tuple[str, str, dict[str, Any]]:
    return ("tool", name, args)


def say(text: str, stop_reason: str = "end_turn") -> tuple[str, str, dict[str, Any]]:
    return ("say", text, {"stop_reason": stop_reason})


class ScriptedModel(Model):
    def __init__(self, script: list[tuple[str, str, dict[str, Any]]]) -> None:
        self.script, self.calls = list(script), 0
        self.seen: list[Any] = []

    def update_config(self, **model_config: Any) -> None:
        return None

    def get_config(self) -> dict[str, Any]:
        return {}

    async def structured_output(self, output_model: Any, prompt: Any, system_prompt: Any = None, **kwargs: Any) -> AsyncGenerator[dict[str, Any], None]:
        raise NotImplementedError
        yield

    async def stream(self, messages: Any, tool_specs: Any = None, system_prompt: Any = None, **kwargs: Any) -> AsyncIterable[Any]:
        self.seen.append(json.loads(json.dumps(messages)))
        kind, text, args = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        yield {"messageStart": {"role": "assistant"}}
        if kind == "tool":
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"t{self.calls}", "name": text}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(args)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": text}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": args.get("stop_reason", "end_turn")}}
        yield {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}}
