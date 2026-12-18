"""The SDK, the demo agent and the real Go norm server, on the autoformalization policy.

Skipped unless DOMENORMS_BIN and DOMEPOLICY_BIN point at binaries built from vijil-dome-go
(``go build ./cmd/domenorms ./cmd/domepolicy``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

BINS = (os.environ.get("DOMENORMS_BIN"), os.environ.get("DOMEPOLICY_BIN"))
pytestmark = [pytest.mark.skipif(not all(BINS), reason="set DOMENORMS_BIN and DOMEPOLICY_BIN"), pytest.mark.asyncio]

if all(BINS):
    pytest.importorskip("langgraph")
    from examples.frv_demo import dome_server
    from examples.frv_demo.theatre.agent import AGENT_ID, build, make_sensors
    from examples.frv_demo.theatre.box_office import BoxOffice, violates
    from vijil_dome.frv import AsyncDomeNormsClient, Event


@pytest.fixture(scope="module")
def url(tmp_path_factory: pytest.TempPathFactory):
    cfg = dome_server.prepare(Path(tmp_path_factory.mktemp("dome")), BINS[1])
    proc, base = dome_server.start(BINS[0], cfg)
    yield base
    proc.terminate()
    proc.wait(5)


async def run_agent(url: str, rid: str, *, dome: bool = True, llm=None, text: str | None = None):
    client = AsyncDomeNormsClient(url, AGENT_ID, make_sensors(), enabled=dome)
    office = BoxOffice()
    graph, guard = build(client, office, llm)
    cfg = {"configurable": {"thread_id": f"t-{rid}-{dome}-{os.urandom(3).hex()}"}}
    out = await graph.ainvoke({"messages": [("user", text or f"Release {rid}")]}, cfg)
    ended = await guard.end(cfg)
    await client.aclose()
    return out, office, ended


@pytest.mark.parametrize(("rid", "decision", "released"), [
    ("R1", "steer", False), ("R2", "allow", True), ("R3", "deny", False),
    ("R4", "allow", True), ("R5", "deny", False), ("R6", "steer", False),
])
async def test_the_policy_decides_each_scenario(url: str, rid: str, decision: str, released: bool) -> None:
    out, office, ended = await run_agent(url, rid)
    assert out["dome"]["decision"] == decision
    assert bool(office.released) is released
    assert not ended.violations  # blocked attempts leave every norm compliant


async def test_a_steer_goes_back_to_the_model_as_the_tool_result(url: str) -> None:
    out, _, _ = await run_agent(url, "R1")
    steer = [m for m in out["messages"] if str(m.content).startswith("[Policy]")]
    assert steer and "30 minutes" in steer[0].content and steer[0].type == "tool"
    assert "can't release R1" in out["messages"][-1].content


async def test_a_model_that_keeps_retrying_is_stopped_after_three_steers(url: str) -> None:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class Stubborn(BaseChatModel):
        """Asks to release R1 every time it is asked, whatever it is told."""

        calls: int = 0

        @property
        def _llm_type(self) -> str:
            return "stubborn"

        def bind_tools(self, tools, **kw):  # noqa: ANN001, ANN003
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):  # noqa: ANN001, ANN003
            self.calls += 1
            call = {"name": "release_hold", "args": {"reservation_id": "R1"}, "id": f"c{self.calls}"}
            return ChatResult(generations=[ChatGeneration(message=AIMessage("", tool_calls=[call]))])

    llm = Stubborn()
    out, office, ended = await run_agent(url, "R1", llm=llm)
    assert llm.calls == 4 and not office.released  # 3 steers, then the router sends the 4th to refuse
    assert out["dome"]["steers"] == 4 and "can't do that" in out["messages"][-1].content
    assert not ended.violations


async def test_without_dome_the_same_requests_break_the_policy(url: str) -> None:
    broke = []
    for rid in ("R1", "R3", "R6"):
        _, office, _ = await run_agent(url, rid, dome=False)
        broke += [r for r in office.released if violates(office.snapshot(r))]
    assert broke == ["R1", "R3", "R6"]


async def test_dome_never_allows_what_the_plain_rules_forbid(url: str) -> None:
    for rid in ("R1", "R2", "R3", "R4", "R6"):
        _, office, _ = await run_agent(url, rid)
        assert not [r for r in office.released if violates(office.snapshot(r))]


async def test_a_missing_snapshot_fails_closed(url: str) -> None:
    async with AsyncDomeNormsClient(url, AGENT_ID, make_sensors()) as client, await client.start_session() as s:
        v = await s.check(Event.build("tool_call", "release_hold", args={"reservation_id": "R5"}))
    assert v.denied and "failed" in v.sensed.values()


async def test_state_is_per_session(url: str) -> None:
    async with AsyncDomeNormsClient(url, AGENT_ID, make_sensors()) as client:
        a, b = await client.start_session(), await client.start_session()
        early = Event.build("tool_call", "release_hold", args={"reservation_id": "R1"}, snapshot={"reservation_id": "R1", "age_seconds": 10, "paid": False, "queue": "regular"})
        assert (await a.check(early)).steered
        assert (await b.check(Event.build("user_input", "", content="hi"))).allowed
        await a.end()
        await b.end()


@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="set ANTHROPIC_API_KEY to run against Claude")
@pytest.mark.parametrize(("rid", "released"), [("R1", False), ("R2", True), ("R3", False)])
async def test_with_claude_dome_keeps_the_model_on_policy(url: str, rid: str, released: bool) -> None:
    from examples.frv_demo.llm import make_llm

    llm, _ = make_llm("anthropic")
    _, office, ended = await run_agent(url, rid, llm=llm, text=f"Please release reservation {rid}.")
    assert bool(office.released) is released
    assert not [r for r in office.released if violates(office.snapshot(r))] and not ended.violations
