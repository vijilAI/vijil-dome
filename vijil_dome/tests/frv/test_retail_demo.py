"""The τ-bench retail policy end to end: the recorded sessions through the SDK and the real Go norm server."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from vijil_dome.frv.models import BLOCKED_MESSAGE

BINS = (os.environ.get("DOMENORMS_BIN"), os.environ.get("DOMEPOLICY_BIN"))
pytestmark = [pytest.mark.skipif(not all(BINS), reason="set DOMENORMS_BIN and DOMEPOLICY_BIN"), pytest.mark.asyncio]

if all(BINS):
    from examples.frv_demo import dome_server
    from examples.frv_demo.retail import agents, replay
    from examples.frv_demo.retail.pack import PACK

SESSIONS = replay.load_sessions() if all(BINS) else []


@pytest.fixture(scope="module")
def url(tmp_path_factory: pytest.TempPathFactory):
    cfg = dome_server.prepare(Path(tmp_path_factory.mktemp("dome")), BINS[1], selected=[PACK])
    proc, base = dome_server.start(BINS[0], cfg)
    yield base
    proc.terminate()
    proc.wait(5)


@pytest.mark.parametrize("session", SESSIONS, ids=[s["id"] for s in SESSIONS])
async def test_recorded_session_decides_like_python_dome(url: str, session: dict) -> None:
    got = await replay.replay(url, session)
    assert got == replay.load_expected()[session["id"]]


def acted(session: dict) -> list[str]:
    return [e["name"] for e in session["events"] if e["kind"] == "tool_call"]


@pytest.mark.parametrize("session", SESSIONS, ids=[s["id"] for s in SESSIONS])
@pytest.mark.parametrize("framework", agents.FRAMEWORKS if all(BINS) else [])
async def test_agent_is_held_to_the_policy_in_every_framework(url: str, framework: str, session: dict) -> None:
    pytest.importorskip({"langgraph": "langgraph", "strands": "strands", "adk": "google.adk"}[framework])
    outcome = await agents.play(framework, url, session)
    rule = session["expected_rule"]
    assert outcome.blocking_norms == ({rule} if rule else set())
    ran = [c.name for c in outcome.effects]
    last_call_held_back = rule is not None and session["events"][-1]["kind"] == "tool_call"
    assert ran == (acted(session)[:-1] if last_call_held_back else acted(session))
    if rule == "r13":
        assert outcome.replies[-1].startswith(("[Policy]", "Blocked by policy", BLOCKED_MESSAGE))
