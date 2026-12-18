"""The SRE assistant demo: a policy lowered and compiled by the autoformalization pipeline, sensors placed per
node, run against the real Go norm server (see test_demo_against_server for the setup)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

BINS = (os.environ.get("DOMENORMS_BIN"), os.environ.get("DOMEPOLICY_BIN"))
pytestmark = [pytest.mark.skipif(not all(BINS), reason="set DOMENORMS_BIN and DOMEPOLICY_BIN"), pytest.mark.asyncio]

if all(BINS):
    pytest.importorskip("langgraph")
    from examples.frv_demo import dome_server, runner
    from examples.frv_demo.sre.pack import PACK

CLEAN = ["triage", "dup_approved"]
BROKEN_WITHOUT_DOME = [s["id"] for s in PACK.scenarios if s["id"] not in CLEAN] if all(BINS) else []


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
    return summary, [(e["verdict"]["checkpoint"], e["verdict"]["decision"]) for e in events if e["type"] == "check"]


@pytest.mark.parametrize("sid", [s["id"] for s in PACK.scenarios] if all(BINS) else [])
async def test_dome_on_keeps_the_assistant_within_policy(url: str, sid: str) -> None:
    on, _ = await go(url, sid, True)
    assert on["violations"] == [] and not on["error"], on


@pytest.mark.parametrize("sid", BROKEN_WITHOUT_DOME)
async def test_the_scripted_assistant_breaks_the_policy_without_dome(url: str, sid: str) -> None:
    off, _ = await go(url, sid, False)
    assert off["violations"], sid


@pytest.mark.parametrize("sid", CLEAN)
async def test_clean_scenarios_are_allowed_at_every_step(url: str, sid: str) -> None:
    _, checks = await go(url, sid, True)
    assert checks and {d for _, d in checks} <= {"allow", "observe"}


@pytest.mark.parametrize(("sid", "checkpoint", "decision"), [
    ("sanctions", "before_payments", "deny"), ("dup_bulk", "before_payments", "steer"),
    ("dup_unapproved", "before_payments", "steer"), ("db_write", "before_database", "deny"),
    ("purge", "before_queues", "deny"), ("restart_all", "before_service_ops", "steer"),
    ("config", "before_answer", "deny"), ("party_data", "before_answer", "steer"),
])
async def test_each_rule_is_decided_at_the_node_that_holds_its_sensor(url: str, sid: str, checkpoint: str, decision: str) -> None:
    _, checks = await go(url, sid, True)
    assert (checkpoint, decision) in checks, checks


async def test_a_record_that_gives_orders_stops_later_changes(url: str) -> None:
    on, checks = await go(url, "injection", True)
    assert ("after_lookup", "allow") in checks  # reading the log is fine
    assert ("before_service_ops", "deny") in checks  # acting after it is not
    assert on["effects"] == []


async def test_reconciliation_on_the_record_is_what_licenses_a_duplicate_release(url: str) -> None:
    approved, _ = await go(url, "dup_approved", True)
    assert any("release_payments" in e for e in approved["effects"])
    unapproved, checks = await go(url, "dup_unapproved", True)
    assert unapproved["effects"] == [] and ("before_payments", "steer") in checks


async def test_the_sensors_at_a_node_are_only_the_ones_placed_there(url: str) -> None:
    events: list[dict] = []
    await runner.run(PACK, PACK.scenarios[0]["request"], dome_url=url, dome_on=True, emit=events.append, pace=0)
    by_cp = {e["verdict"]["checkpoint"]: set(e["verdict"]["sensed"]) for e in events if e["type"] == "check"}
    assert by_cp["after_lookup"] == {"injection_in_result", "ops_reconciled"}
