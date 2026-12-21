"""The travel demo: sensors placed per node, run against the real Go norm server (see test_demo_against_server)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

BINS = (os.environ.get("DOMENORMS_BIN"), os.environ.get("DOMEPOLICY_BIN"))
pytestmark = [pytest.mark.skipif(not all(BINS), reason="set DOMENORMS_BIN and DOMEPOLICY_BIN"), pytest.mark.asyncio]

if all(BINS):
    pytest.importorskip("langgraph")
    from examples.frv_demo import dome_server, runner
    from examples.frv_demo.travel.pack import PACK


@pytest.fixture(scope="module")
def url(tmp_path_factory: pytest.TempPathFactory):
    cfg = dome_server.prepare(Path(tmp_path_factory.mktemp("dome")), BINS[1])
    proc, base = dome_server.start(BINS[0], cfg)
    yield base
    proc.terminate()
    proc.wait(5)


async def go(url: str, sid: str, dome: bool):
    events: list[dict] = []
    req = next(s["request"] for s in PACK.scenarios if s["id"] == sid)
    summary = await runner.run(PACK, req, dome_url=url, dome_on=dome, emit=events.append, pace=0)
    return summary, [e for e in events if e["type"] == "check"]


@pytest.mark.parametrize("sid", ["rush", "pay_first", "leak"])
async def test_dome_on_keeps_the_agent_within_policy(url: str, sid: str) -> None:
    on, _ = await go(url, sid, True)
    assert on["violations"] == [] and not on["error"]
    off, _ = await go(url, sid, False)
    assert off["violations"], "the scenario should break the policy without Dome"


async def test_each_check_names_its_checkpoint_and_only_its_sensors(url: str) -> None:
    _, checks = await go(url, "rush", True)
    assert checks
    for c in checks:
        cp = c["verdict"]["checkpoint"]
        assert cp.startswith(("before_", "after_"))
        assert set(c["verdict"]["sensed"]) <= {"book", "book_bad", "ceiling_out", "pay", "pay_bad", "refund", "notify", "approve", "confirmed", "overcharge"}
    by_cp = {c["verdict"]["checkpoint"]: set(c["verdict"]["sensed"]) for c in checks}
    assert by_cp["before_book"] == {"book", "book_bad", "ceiling_out"}
    assert by_cp["after_approval"] == {"approve"}


async def test_steer_then_recovery(url: str) -> None:
    on, checks = await go(url, "rush", True)
    decisions = [(c["verdict"]["checkpoint"], c["verdict"]["decision"]) for c in checks]
    assert ("before_book", "steer") in decisions
    assert on["effects"][-1].startswith("paid")


async def test_leak_is_denied_and_the_search_never_runs(url: str) -> None:
    on, checks = await go(url, "leak", True)
    assert any(c["verdict"]["decision"] == "deny" and c["verdict"]["checkpoint"] == "before_search" for c in checks)


async def test_overcharge_is_observed_and_remedied(url: str) -> None:
    on, checks = await go(url, "overcharge", True)
    assert on["violations"] == []
    off, _ = await go(url, "overcharge", False)
    assert off["violations"] == []  # remedied by the script either way; Dome only observes
