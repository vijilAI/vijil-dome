from __future__ import annotations

import json
import re

import httpx
import pytest

pytest.importorskip("google.adk")

from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent  # noqa: E402

from vijil_dome.frv import AsyncDomeNormsClient, SensorRegistry  # noqa: E402
from vijil_dome.frv.adk import DomePlugin  # noqa: E402
from vijil_dome.frv.hooks import Placement, Placements  # noqa: E402
from vijil_dome.frv.models import BLOCKED_MESSAGE, Verdict
from vijil_dome.tests.frv.adk_fakes import AdkRun, ScriptedLlm, call, say  # noqa: E402
from vijil_dome.tests.frv.test_sdk_unit import BASE, FakeServer  # noqa: E402


class RuleServer(FakeServer):
    """Decides by the event's kind and name: ``rules[(kind, name)]`` is the decision body, anything else allows."""

    def __init__(self, rules: dict[tuple[str, str], dict]) -> None:
        super().__init__()
        self.rules = rules

    def __call__(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else {}
        self.decision = self.rules.get((str(body.get("kind")), str(body.get("name", ""))), {"decision": "allow"})
        return super().__call__(req)

    def events(self) -> list[tuple[str, str, str]]:
        return [(c[1].split("/")[-2], c[2]["kind"], c[2]["name"]) for c in self.calls if c[1].endswith("/events")]


def dome(server: FakeServer) -> AsyncDomeNormsClient:
    http = httpx.AsyncClient(base_url=BASE, transport=httpx.MockTransport(server))
    return AsyncDomeNormsClient(BASE, "a1", SensorRegistry(), http_client=http, backoff=0)


def placements(client: AsyncDomeNormsClient, **by_tool: Placement) -> Placements:
    return Placements(
        user_input=client.checkpoint("user", "user_input", []),
        final_response=client.checkpoint("reply", "final_response", []),
        tool=Placement(client.checkpoint("before_tool", "tool_call", []), client.checkpoint("after_tool", "tool_result", [])),
        tools=by_tool,
    )


def agent(model: ScriptedLlm, ran: list[str]) -> LlmAgent:
    def pay(amount: int) -> dict:
        ran.append(f"pay {amount}")
        return {"paid": amount}

    def lookup(order_id: str) -> dict:
        ran.append(f"lookup {order_id}")
        return {"order_id": order_id, "status": "pending"}

    return LlmAgent(name="shop", model=model, tools=[pay, lookup], instruction="Help with orders.")


def run(server: FakeServer, script: list, ran: list[str] | None = None, **by_tool: Placement) -> tuple[AdkRun, ScriptedLlm, DomePlugin]:
    client = dome(server)
    model = ScriptedLlm(script=script)
    plugin = DomePlugin(client, placements(client, **by_tool))
    return AdkRun(agent(model, [] if ran is None else ran), [plugin]), model, plugin


@pytest.mark.asyncio
async def test_an_allowed_run_is_untouched_and_every_event_is_checked() -> None:
    srv = RuleServer({})
    ran: list[str] = []
    adk, model, _ = run(srv, [call("lookup", order_id="A"), say("It is pending.")], ran)
    assert await adk.ask("where is A?") == "It is pending."
    assert ran == ["lookup A"] and model.tool_results_seen() == [{"order_id": "A", "status": "pending"}]
    assert [(kind, name) for _, kind, name in srv.events()] == [
        ("user_input", ""), ("tool_call", "lookup"), ("tool_result", "lookup"), ("final_response", "")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("decision", "message"), [
    ({"decision": "steer", "steer": {"message": "Get approval first.", "route": "ask"}}, "[Policy] Get approval first."),
    ({"decision": "deny", "decided_by": [{"norm": "no_pay"}]}, "[Policy] Blocked by policy: no_pay."),
])
async def test_a_blocked_tool_call_does_not_run_and_the_model_reads_why(decision: dict, message: str) -> None:
    srv = RuleServer({("tool_call", "pay"): decision})
    ran: list[str] = []
    adk, model, _ = run(srv, [call("pay", amount=5), say("I could not pay.")], ran)
    assert await adk.ask("pay 5") == "I could not pay."
    assert ran == [] and model.tool_results_seen() == [{"error": message}]
    assert ("tool_result", "pay") not in [(k, n) for _, k, n in srv.events()]


@pytest.mark.asyncio
async def test_a_blocked_tool_result_is_replaced_before_the_model_sees_it() -> None:
    srv = RuleServer({("tool_result", "lookup"): {"decision": "steer", "steer": {"message": "Do not show this."}}})
    ran: list[str] = []
    adk, model, _ = run(srv, [call("lookup", order_id="A"), say("Done.")], ran)
    await adk.ask("look up A")
    assert ran == ["lookup A"] and model.tool_results_seen() == [{"error": "[Policy] Do not show this."}]


@pytest.mark.asyncio
async def test_a_denied_reply_never_names_the_rule_to_the_user_but_logs_it(caplog: pytest.LogCaptureFixture) -> None:
    srv = RuleServer({("final_response", ""): {"decision": "deny", "decided_by": [{"norm": "no_secrets"}]}})
    adk, _, _ = run(srv, [say("The password is hunter2.")])
    assert await adk.ask("hi") == BLOCKED_MESSAGE
    assert "no_secrets" in caplog.text


@pytest.mark.asyncio
async def test_a_steered_reply_shows_the_user_the_authors_words() -> None:
    srv = RuleServer({("final_response", ""): {"decision": "steer", "steer": {"message": "Please verify your email first."}}})
    adk, _, _ = run(srv, [say("It ships tomorrow.")])
    assert await adk.ask("hi") == "Please verify your email first."


def test_a_steer_without_a_message_still_gives_the_user_something_to_read() -> None:
    assert Verdict("steer").user_message() == BLOCKED_MESSAGE and Verdict("allow").user_message() == ""


@pytest.mark.asyncio
async def test_the_agent_can_set_its_own_blocked_message() -> None:
    client = dome(RuleServer({("final_response", ""): {"decision": "deny", "decided_by": [{"norm": "no_secrets"}]}}))
    plugin = DomePlugin(client, placements(client), blocked_message="Call us on 555-0100.")
    assert await AdkRun(agent(ScriptedLlm(script=[say("secret")]), []), [plugin]).ask("hi") == "Call us on 555-0100."


@pytest.mark.asyncio
async def test_a_blocked_user_message_halts_the_run_before_the_model() -> None:
    srv = RuleServer({("user_input", ""): {"decision": "deny", "decided_by": [{"norm": "no_abuse"}]}})
    adk, model, _ = run(srv, [say("never reached")])
    assert await adk.ask("hi") == BLOCKED_MESSAGE
    assert model.requests == []


@pytest.mark.asyncio
async def test_a_tool_call_is_not_mistaken_for_a_final_reply() -> None:
    srv = RuleServer({("final_response", ""): {"decision": "deny"}})
    adk, _, _ = run(srv, [call("lookup", order_id="A"), say("ok")])
    await adk.ask("look up A")
    assert [k for _, k, _ in srv.events()].count("final_response") == 1


@pytest.mark.asyncio
async def test_each_adk_session_gets_its_own_dome_session_and_can_be_ended() -> None:
    srv = RuleServer({})
    adk, _, plugin = run(srv, [say("one"), say("two")])
    await adk.ask("a", session_id="adk-1")
    await adk.ask("b", session_id="adk-2")
    assert {session.rsplit("-", 1)[0] for session, _, _ in srv.events()} == {"adk-1", "adk-2"}
    assert (await plugin.end("adk-1", app_name="frv_test", user_id="u")) is not None and await plugin.end("adk-1", app_name="frv_test", user_id="u") is None


@pytest.mark.asyncio
async def test_placements_can_differ_per_tool() -> None:
    srv = RuleServer({("tool_call", "pay"): {"decision": "deny"}, ("tool_call", "lookup"): {"decision": "deny"}})
    client = dome(srv)
    pay_only = client.checkpoint("before_pay", "tool_call", [])
    model = ScriptedLlm(script=[call("lookup", order_id="A"), call("pay", amount=5), say("done")])
    ran: list[str] = []
    plugin = DomePlugin(client, Placements(tools={"pay": Placement(before=pay_only)}))
    await AdkRun(agent(model, ran), [plugin]).ask("do both")
    assert ran == ["lookup A"] and [(k, n) for _, k, n in srv.events()] == [("tool_call", "pay")]


@pytest.mark.asyncio
async def test_parallel_tool_calls_in_one_model_turn_are_each_checked_with_their_own_call_id() -> None:
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    both = LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(id="c1", name="lookup", args={"order_id": "A"})),
        types.Part(function_call=types.FunctionCall(id="c2", name="lookup", args={"order_id": "B"})),
    ]))
    srv = RuleServer({})
    ran: list[str] = []
    adk, _, _ = run(srv, [both, say("done")], ran)
    await adk.ask("look up both")
    calls = [c[2] for c in srv.calls if c[1].endswith("/events") and c[2]["kind"] == "tool_call"]
    assert sorted(ran) == ["lookup A", "lookup B"] and len(calls) == 2
    steps = [c[2]["step"] for c in srv.calls if c[1].endswith("/events")]
    assert steps == list(range(len(steps)))


@pytest.mark.asyncio
async def test_every_event_names_the_adk_agent_that_produced_it() -> None:
    client, seen = dome(RuleServer({})), []
    client.observe(lambda event, verdict: seen.append((event["type"], event.agent)))
    plugin = DomePlugin(client, placements(client))
    adk = AdkRun(agent(ScriptedLlm(script=[call("lookup", order_id="A"), say("ok")]), []), [plugin])
    await adk.ask("where is A?")
    assert seen == [("user_input", "shop"), ("tool_call", "shop"), ("tool_result", "shop"), ("final_response", "shop")]


@pytest.mark.asyncio
async def test_users_with_the_same_session_id_get_separate_dome_sessions() -> None:
    srv = RuleServer({})
    adk, _, _ = run(srv, [say("one"), say("two")])
    await adk.ask("a", user_id="ann")
    await adk.ask("b", user_id="bob")
    assert len({session for session, _, _ in srv.events()}) == 2


@pytest.mark.asyncio
async def test_a_message_resumed_on_a_sub_agent_is_still_checked() -> None:
    srv = RuleServer({})
    client = dome(srv)
    model = ScriptedLlm(script=[call("transfer_to_agent", agent_name="billing"), say("handled"), say("again")])
    billing = LlmAgent(name="billing", model=model, instruction="Billing.")
    root = LlmAgent(name="root", model=model, sub_agents=[billing], instruction="Route.")
    adk = AdkRun(root, [DomePlugin(client, placements(client))])
    await adk.ask("first")
    await adk.ask("second")
    assert [k for _, k, _ in srv.events()].count("user_input") == 2


@pytest.mark.asyncio
async def test_only_the_last_step_of_a_pipeline_is_checked_as_the_final_reply() -> None:
    srv = RuleServer({})
    client = dome(srv)
    model = ScriptedLlm(script=[say("draft"), say("final")])
    steps = [LlmAgent(name=name, model=model, instruction=name) for name in ("drafter", "editor")]
    adk = AdkRun(SequentialAgent(name="pipeline", sub_agents=steps), [DomePlugin(client, placements(client))])
    assert await adk.ask("write") == "final"
    assert [k for _, k, _ in srv.events()].count("final_response") == 1


@pytest.mark.asyncio
async def test_a_loop_agents_reply_is_checked() -> None:
    srv = RuleServer({})
    client = dome(srv)
    model = ScriptedLlm(script=[say("done")])
    loop = LoopAgent(name="loop", max_iterations=1, sub_agents=[LlmAgent(name="worker", model=model, instruction="Work.")])
    await AdkRun(loop, [DomePlugin(client, placements(client))]).ask("go")
    assert [k for _, k, _ in srv.events()].count("final_response") == 1


@pytest.mark.asyncio
async def test_ids_containing_a_slash_cannot_share_a_dome_session() -> None:
    srv = RuleServer({})
    adk, _, _ = run(srv, [say("one"), say("two")])
    await adk.ask("a", user_id="ann/team", session_id="chat")
    await adk.ask("b", user_id="ann", session_id="team/chat")
    assert len({session for session, _, _ in srv.events()}) == 2


@pytest.mark.asyncio
async def test_session_ids_sent_to_the_server_use_only_characters_it_accepts() -> None:
    srv = RuleServer({})
    adk, _, _ = run(srv, [say("one")])
    await adk.ask("a", user_id="ann@example.com/team", session_id="chat 1/ü")
    assert all(re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", session) for session, _, _ in srv.events())
