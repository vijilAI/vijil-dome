from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

pytest.importorskip("mcp")

from mcp.types import CallToolResult, EmbeddedResource, ResourceLink, TextContent, TextResourceContents  # noqa: E402

from vijil_dome.frv import AsyncDomeNormsClient, SensorRegistry  # noqa: E402
from vijil_dome.frv.hooks import Placement, Placements  # noqa: E402
from vijil_dome.frv.mcp import DomeMCPSession  # noqa: E402
from vijil_dome.tests.frv.test_sdk_unit import BASE, FakeServer  # noqa: E402


DENY = {"decision": "deny", "decided_by": [{"policy": "p", "norm": "r2", "decision": "deny"}]}
POLICY_MESSAGE = "[Policy] Blocked by policy: r2."


class RuleServer(FakeServer):
    """Decides by the event's kind and name: ``rules[(kind, name)]`` is the decision body, anything else allows."""

    def __init__(self, rules: dict[tuple[str, str], dict]) -> None:
        super().__init__()
        self.rules = rules

    def __call__(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else {}
        self.decision = self.rules.get((str(body.get("kind")), str(body.get("name", ""))), {"decision": "allow"})
        return super().__call__(req)

    def events(self) -> list[tuple[str, str]]:
        return [(c[2]["kind"], c[2]["name"]) for c in self.calls if c[1].endswith("/events")]


class FakeMCP:
    """The part of an MCP ``ClientSession`` the hook uses: ``call_tool`` returns what ``replies`` holds for the tool."""

    def __init__(self, replies: dict[str, CallToolResult | Exception]) -> None:
        self.replies = replies
        self.ran: list[tuple[str, dict[str, Any] | None]] = []
        self.server_info = "shop"

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None, *args: Any, **kwargs: Any) -> CallToolResult:
        self.ran.append((name, arguments))
        reply = self.replies[name]
        if isinstance(reply, Exception):
            raise reply
        return reply


def said(text: str, *, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=error)


def hooked(server: FakeServer, mcp: FakeMCP, sensors: SensorRegistry | None = None, after: list[str] | None = None) -> DomeMCPSession:
    http = httpx.AsyncClient(base_url=BASE, transport=httpx.MockTransport(server))
    client = AsyncDomeNormsClient(BASE, "a1", sensors or SensorRegistry(), http_client=http, backoff=0)
    placements = Placements(tool=Placement(client.checkpoint("before_tool", "tool_call", []), client.checkpoint("after_tool", "tool_result", after or [])))
    return DomeMCPSession(mcp, client, placements, "c1", agent="shop")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_an_allowed_call_runs_and_is_checked_before_and_after() -> None:
    server, mcp = RuleServer({}), FakeMCP({"pay": said("paid")})
    result = await hooked(server, mcp).call_tool("pay", {"amount": 5})
    assert text(result) == "paid" and not result.isError
    assert mcp.ran == [("pay", {"amount": 5})]
    assert server.events() == [("tool_call", "pay"), ("tool_result", "pay")]


@pytest.mark.asyncio
async def test_a_held_back_call_never_reaches_the_server_and_tells_the_model_why() -> None:
    server, mcp = RuleServer({("tool_call", "pay"): DENY}), FakeMCP({"pay": said("paid")})
    result = await hooked(server, mcp).call_tool("pay", {"amount": 5000})
    assert mcp.ran == []
    assert result.isError and text(result) == POLICY_MESSAGE
    assert server.events() == [("tool_call", "pay")]


@pytest.mark.asyncio
async def test_a_result_held_back_is_replaced() -> None:
    server, mcp = RuleServer({("tool_result", "lookup"): DENY}), FakeMCP({"lookup": said("ssn 123")})
    result = await hooked(server, mcp).call_tool("lookup", {"id": "1"})
    assert result.isError and text(result) == POLICY_MESSAGE


@pytest.mark.asyncio
async def test_a_failing_tool_is_an_error_to_the_sensors_and_reaches_the_model_as_it_was() -> None:
    sensors = SensorRegistry()
    sensors.add("tool_failed", lambda event: event.get("error") == "card declined", on="tool_result")
    server, mcp = RuleServer({}), FakeMCP({"pay": said("card declined", error=True)})
    result = await hooked(server, mcp, sensors, ["tool_failed"]).call_tool("pay", {"amount": 5})
    assert result.isError and text(result) == "card declined"
    (reading,) = [c[2]["aps"] for c in server.calls if c[1].endswith("/events") and c[2]["kind"] == "tool_result"]
    assert reading == {"tool_failed": True}


def result_of(*, structured: Any = None, blocks: list[Any]) -> CallToolResult:
    return CallToolResult(content=blocks, structuredContent=structured, isError=False)


def reading_of(server: RuleServer, fact: str) -> Any:
    (aps,) = [c[2]["aps"] for c in server.calls if c[1].endswith("/events") and c[2]["kind"] == "tool_result"]
    return aps[fact]


@pytest.mark.asyncio
async def test_text_the_model_sees_beside_structured_content_is_checked_too() -> None:
    sensors = SensorRegistry()
    sensors.add("leaks_ssn", lambda event: "123-45-6789" in str(event.get("content", "")), on="tool_result")
    reply = result_of(structured={"status": "ok"}, blocks=[TextContent(type="text", text="ssn 123-45-6789")])
    server = RuleServer({})
    await hooked(server, FakeMCP({"lookup": reply}), sensors, ["leaks_ssn"]).call_tool("lookup", {})
    assert reading_of(server, "leaks_ssn") is True


@pytest.mark.asyncio
async def test_text_that_only_repeats_the_structure_adds_nothing() -> None:
    sensors = SensorRegistry()
    sensors.add("has_content", lambda event: "content" in event, on="tool_result")
    reply = result_of(structured={"status": "ok"}, blocks=[TextContent(type="text", text='{"status": "ok"}')])
    server = RuleServer({})
    await hooked(server, FakeMCP({"lookup": reply}), sensors, ["has_content"]).call_tool("lookup", {})
    assert reading_of(server, "has_content") is False


@pytest.mark.asyncio
async def test_text_whose_repeated_key_hides_a_value_is_not_the_structure() -> None:
    sensors = SensorRegistry()
    sensors.add("leaks_ssn", lambda event: "123-45-6789" in str(event.get("content", "")), on="tool_result")
    reply = result_of(structured={"status": "ok"}, blocks=[TextContent(type="text", text='{"status": "ssn 123-45-6789", "status": "ok"}')])
    server = RuleServer({})
    await hooked(server, FakeMCP({"lookup": reply}), sensors, ["leaks_ssn"]).call_tool("lookup", {})
    assert reading_of(server, "leaks_ssn") is True


@pytest.mark.asyncio
async def test_structured_content_of_an_error_result_is_checked_beside_the_error() -> None:
    sensors = SensorRegistry()
    sensors.add("leaks_ssn", lambda event: "123-45-6789" in str(event.get("result", "")) and event.get("error") == "failed", on="tool_result")
    reply = CallToolResult(content=[TextContent(type="text", text="failed")], structuredContent={"detail": "ssn 123-45-6789"}, isError=True)
    server = RuleServer({})
    await hooked(server, FakeMCP({"lookup": reply}), sensors, ["leaks_ssn"]).call_tool("lookup", {})
    assert reading_of(server, "leaks_ssn") is True


@pytest.mark.asyncio
async def test_what_a_resource_link_says_is_checked() -> None:
    sensors = SensorRegistry()
    sensors.add("leaks_ssn", lambda event: "123-45-6789" in str(event.get("result", "")), on="tool_result")
    link = ResourceLink(type="resource_link", name="report", uri="file:///r.txt", description="ssn 123-45-6789")
    server = RuleServer({})
    await hooked(server, FakeMCP({"read": result_of(blocks=[link])}), sensors, ["leaks_ssn"]).call_tool("read", {})
    assert reading_of(server, "leaks_ssn") is True


@pytest.mark.asyncio
async def test_text_in_an_embedded_resource_is_checked() -> None:
    sensors = SensorRegistry()
    sensors.add("leaks_ssn", lambda event: "123-45-6789" in str(event.get("result", "")), on="tool_result")
    resource = EmbeddedResource(type="resource", resource=TextResourceContents(uri="file:///a.txt", text="ssn 123-45-6789"))
    server = RuleServer({})
    await hooked(server, FakeMCP({"read": result_of(blocks=[resource])}), sensors, ["leaks_ssn"]).call_tool("read", {})
    assert reading_of(server, "leaks_ssn") is True


@pytest.mark.asyncio
async def test_the_uri_of_an_embedded_resource_is_checked() -> None:
    sensors = SensorRegistry()
    sensors.add("leaks_ssn", lambda event: "123-45-6789" in str(event.get("result", "")), on="tool_result")
    resource = EmbeddedResource(type="resource", resource=TextResourceContents(uri="file:///reports/123-45-6789.txt", text="ok"))
    server = RuleServer({})
    await hooked(server, FakeMCP({"read": result_of(blocks=[resource])}), sensors, ["leaks_ssn"]).call_tool("read", {})
    assert reading_of(server, "leaks_ssn") is True


@pytest.mark.asyncio
async def test_separate_blocks_are_not_fused() -> None:
    sensors = SensorRegistry()
    sensors.add("fused", lambda event: "41111111" in str(event.get("result", "")), on="tool_result")
    blocks = [TextContent(type="text", text="account 4111"), TextContent(type="text", text="1111 ok")]
    server = RuleServer({})
    await hooked(server, FakeMCP({"read": result_of(blocks=blocks)}), sensors, ["fused"]).call_tool("read", {})
    assert reading_of(server, "fused") is False


@pytest.mark.asyncio
async def test_a_call_that_raises_reaches_the_sensors_as_an_error_and_still_raises() -> None:
    sensors = SensorRegistry()
    sensors.add("timed_out", lambda event: event.get("error") == "read timed out", on="tool_result")
    server, mcp = RuleServer({}), FakeMCP({"pay": TimeoutError("read timed out")})
    with pytest.raises(TimeoutError):
        await hooked(server, mcp, sensors, ["timed_out"]).call_tool("pay", {"amount": 5})
    assert reading_of(server, "timed_out") is True


@pytest.mark.asyncio
async def test_other_attributes_are_the_sessions() -> None:
    assert hooked(RuleServer({}), FakeMCP({})).server_info == "shop"


def text(result: CallToolResult) -> str:
    return "".join(block.text for block in result.content if isinstance(block, TextContent))
