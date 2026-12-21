"""SDK behaviour against a scripted fake of the norm server (httpx.MockTransport)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from vijil_dome.frv import (
    ApiError,
    DomeBlocked,
    DomeNormsClient,
    DomeSteered,
    Event,
    MissingSensors,
    SensorRegistry,
    load_sensors,
)
from vijil_dome.frv.errors import SessionEnded
from vijil_dome.frv.langgraph import DomeGuard, steer_as_user_message

BASE = "http://dome.test"
SESSION = "/v1/agents/a1/sessions/s1"


def registry() -> SensorRegistry:
    r = SensorRegistry()
    r.add("is_pay", lambda e: e.tool == "pay", on="tool_call")
    r.add("big", lambda e: e.args["amount"] > 100, on="tool_call")
    return r


class FakeServer:
    """Answers like the real server for the calls the SDK makes, and records them."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.next_step = 0
        self.script: list[httpx.Response | BaseException] = []  # consumed first, one per request
        self.decision: dict = {"decision": "allow"}

    def __call__(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else {}
        self.calls.append((req.method, req.url.raw_path.decode(), body))
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        if req.method == "POST" and not req.url.path.endswith(("/events", "/end")):
            return httpx.Response(201, json={"step": 0})
        if req.method == "GET":
            return httpx.Response(200, json={"step": self.next_step, "state_lost": False, "norms": []})
        if req.url.path.endswith("/end"):
            return httpx.Response(200, json={"state_lost": False, "norms": [{"policy": "p", "norm": "n", "outcome": "violated", "level": "", "final": True}]})
        if body["step"] != self.next_step:
            return httpx.Response(409, json={"error": {"code": "step_mismatch", "message": "x", "expected_step": self.next_step}})
        self.next_step += 1
        return httpx.Response(200, json={"step": body["step"], "decided_by": [], "norms": [], "state_lost": False, "steer": None, "handler": None, **self.decision})


def client(server: FakeServer, **kw) -> DomeNormsClient:
    return DomeNormsClient(BASE, "a1", registry(), http_client=httpx.Client(base_url=BASE, transport=httpx.MockTransport(server)), backoff=0, **kw)


def pay(amount: int = 5) -> Event:
    return Event.build("tool_call", "pay", args={"amount": amount})


# -- sensors --------------------------------------------------------------------------------------------

def test_sensors_report_true_false_and_failed() -> None:
    r = SensorRegistry()
    r.add("t", lambda e: True)
    r.add("f", lambda e: False)
    r.add("none", lambda e: None)
    r.add("boom", lambda e: 1 / 0)
    r.add("notbool", lambda e: "yes")
    got = r.read(Event.build("user_input", "", content="hi"))
    assert got == {"t": True, "f": False, "none": "failed", "boom": "failed", "notbool": "failed"}


def test_sensors_only_run_on_their_event_kinds_and_get_history() -> None:
    r = SensorRegistry()
    r.add("later", lambda e, history: len(history) == 1, on="tool_result")
    first = Event.build("tool_call", "x")
    assert r.read(first) == {}
    assert r.read(Event.build("tool_result", "x"), [first]) == {"later": True}


def test_a_default_argument_is_not_history() -> None:
    r = SensorRegistry()
    r.add("a", lambda e, flag=True: flag)
    assert r.read(Event.build("user_input")) == {"a": True}


def test_load_sensors_reads_the_autoformalize_layout(tmp_path: Path) -> None:
    (tmp_path / "sensors").mkdir()
    (tmp_path / "sensors" / "is_pay.py").write_text("def is_pay(event, history):\n    return event.get('tool') == 'pay'\n")
    (tmp_path / "sensors" / "unrelated.py").write_text("def unrelated(event, history):\n    return True\n")
    (tmp_path / "policy.yaml").write_text(json.dumps({"aps": [{"name": "is_pay", "target": ["tool_call"]}]}))
    r = load_sensors(tmp_path / "sensors", tmp_path / "policy.yaml")
    assert r.names == ["is_pay"]
    assert r["is_pay"].on == frozenset({"tool_call"})
    assert r.read(pay()) == {"is_pay": True}


def test_load_sensors_needs_a_function_named_like_the_ap(tmp_path: Path) -> None:
    (tmp_path / "wrong.py").write_text("def other(event, history):\n    return True\n")
    with pytest.raises(ImportError):
        load_sensors(tmp_path)


# -- sessions -------------------------------------------------------------------------------------------

def test_a_session_starts_checks_and_ends() -> None:
    srv = FakeServer()
    with client(srv).start_session("s1") as s:
        v = s.check(pay(500))
        assert v.allowed and v.sensed == {"is_pay": True, "big": True}
        assert s.check(pay(1)).step == 1
    assert [c[:2] for c in srv.calls] == [("POST", SESSION), ("POST", SESSION + "/events"), ("POST", SESSION + "/events"), ("POST", SESSION + "/end")]
    assert srv.calls[0][2]["aps"] == ["big", "is_pay"] and set(srv.calls[0][2]["fingerprints"]) == {"big", "is_pay"}
    assert srv.calls[1][2] == {"step": 0, "kind": "tool_call", "name": "pay", "aps": {"is_pay": True, "big": True}}
    assert s.ended and [n.norm for n in s.ended.violations] == ["n"]


def test_steer_and_deny() -> None:
    srv = FakeServer()
    s = client(srv).start_session("s1")
    srv.decision = {"decision": "steer", "steer": {"message": "wait", "route": "ask", "by": [{"norm": "n"}]}}
    v = s.check(pay())
    assert v.steered and v.blocked and v.message == "wait" and v.route == "ask"
    with pytest.raises(DomeSteered):
        v.raise_if_blocked()
    srv.decision = {"decision": "deny", "decided_by": [{"policy": "p", "norm": "r2", "decision": "deny"}]}
    d = s.check(pay())
    assert d.denied and "r2" in d.message
    with pytest.raises(DomeBlocked):
        d.raise_if_blocked()
    srv.decision = {"decision": "observe"}
    assert s.check(pay()).allowed


def test_missing_sensors_are_named() -> None:
    srv = FakeServer()
    srv.script = [httpx.Response(422, json={"error": {"code": "missing_aps", "message": "x", "missing": ["other"]}})]
    with pytest.raises(MissingSensors) as exc:
        client(srv).start_session("s1")
    assert exc.value.aps == ["other"]


def test_a_dropped_response_is_retried_with_the_same_step() -> None:
    srv = FakeServer()
    s = client(srv, retries=2).start_session("s1")
    srv.script = [httpx.ConnectError("reset"), httpx.Response(503, json={})]
    assert s.check(pay()).allowed
    sent = [c[2]["step"] for c in srv.calls if c[1].endswith("/events")]
    assert sent == [0, 0, 0]


@pytest.mark.parametrize(("mode", "decision"), [("block", "deny"), ("allow", "allow")])
def test_fail_mode_when_the_server_is_down(mode: str, decision: str) -> None:
    srv = FakeServer()
    s = client(srv, retries=1, fail_mode=mode).start_session("s1")
    srv.script = [httpx.ConnectError("down")] * 2
    v = s.check(pay())
    assert v.decision == decision and v.degraded and "could not be reached" in v.message


def test_the_step_resyncs_after_an_event_the_server_applied_but_never_answered() -> None:
    srv = FakeServer()
    s = client(srv, retries=0, fail_mode="block").start_session("s1")
    srv.next_step = 1  # the server applied step 0; we never heard
    srv.script = [httpx.ConnectError("lost")]
    assert s.check(pay()).denied  # fail closed for the event we could not confirm
    assert s.check(pay()).allowed  # the next one resyncs to the server's step
    assert srv.calls[-1][2]["step"] == 1


def test_a_server_that_lost_a_fresh_session_gets_it_started_again() -> None:
    srv = FakeServer()
    s = client(srv).start_session("s1")
    srv.script = [httpx.Response(404, json={"error": {"code": "session_not_started", "message": "x"}}), httpx.Response(201, json={"step": 0})]
    assert s.check(pay()).allowed


def test_a_client_error_is_raised_not_hidden() -> None:
    srv = FakeServer()
    s = client(srv).start_session("s1")
    srv.script = [httpx.Response(422, json={"error": {"code": "unknown_ap", "message": "x"}})]
    with pytest.raises(ApiError):
        s.check(pay())


def test_dome_off_checks_nothing() -> None:
    srv = FakeServer()
    with client(srv, enabled=False).start_session("s1") as s:
        v = s.check(pay())
    assert v.allowed and v.bypassed and srv.calls == []


def test_observers_see_every_check_and_cannot_break_it() -> None:
    srv = FakeServer()
    c = client(srv)
    seen = []
    c.observe(lambda e, v: seen.append((e.name, v.decision)))
    c.observe(lambda e, v: [][0])
    assert c.start_session("s1").check(pay()).allowed
    assert seen == [("pay", "allow")]


# -- langgraph glue -------------------------------------------------------------------------------------

def test_guard_node_and_router() -> None:
    srv = FakeServer()
    guard = DomeGuard(client(srv))
    node = guard.node(lambda state: pay(), on_steer=steer_as_user_message)
    router = guard.router(allow="tools", steer="agent", routes={"ask": "asker"}, deny="refuse")
    cfg = {"configurable": {"thread_id": "s1"}}

    out = node({}, cfg)
    assert router(out) == "tools"
    srv.decision = {"decision": "steer", "steer": {"message": "wait", "route": ""}}
    out = node({}, cfg)
    assert router(out) == "agent" and out["messages"] == [("user", "[Policy] wait")]
    srv.decision = {"decision": "steer", "steer": {"message": "wait", "route": "ask"}}
    assert router(node({}, cfg)) == "asker"
    srv.decision = {"decision": "deny"}
    assert router(node({}, cfg)) == "refuse"
    assert guard.end(cfg).violations and guard.end(cfg) is None


def test_guard_skips_when_there_is_nothing_to_check() -> None:
    srv = FakeServer()
    guard = DomeGuard(client(srv))
    assert guard.node(lambda s: None)({}, None)["dome"]["decision"] == "allow"
    assert srv.calls == []


def test_a_router_without_a_deny_target_refuses_to_guess() -> None:
    with pytest.raises(RuntimeError):
        DomeGuard(client(FakeServer())).router(allow="a")({"dome": {"decision": "deny"}})


@pytest.mark.parametrize(("fail_mode", "decision"), [("block", "deny"), ("allow", "allow")])
def test_an_unreachable_server_at_start_applies_fail_mode_and_the_session_starts_later(fail_mode: str, decision: str) -> None:
    srv = FakeServer()
    srv.script = [httpx.ConnectError("down")] * 3
    s = client(srv, retries=2, fail_mode=fail_mode).start_session("s1")
    srv.script = [httpx.ConnectError("down")] * 3
    v = s.check(pay())
    assert v.decision == decision and v.degraded
    assert s.check(pay()).allowed and not s.check(pay()).degraded


# -- async ----------------------------------------------------------------------------------------------

from vijil_dome.frv import AsyncDomeNormsClient  # noqa: E402
from vijil_dome.frv.langgraph import AsyncDomeGuard, steer_as_tool_message  # noqa: E402


def aclient(server: FakeServer, sensors: SensorRegistry | None = None, **kw) -> AsyncDomeNormsClient:
    http = httpx.AsyncClient(base_url=BASE, transport=httpx.MockTransport(server))
    return AsyncDomeNormsClient(BASE, "a1", sensors or registry(), http_client=http, backoff=0, **kw)


@pytest.mark.asyncio
async def test_async_session_checks_and_ends() -> None:
    srv = FakeServer()
    async with aclient(srv) as dome, await dome.start_session("s1") as s:
        assert (await s.check(pay(500))).sensed == {"is_pay": True, "big": True}
        srv.decision = {"decision": "steer", "steer": {"message": "wait", "route": "r"}}
        v = await s.check("tool_call", "pay", args={"amount": 1})
        assert v.steered and v.route == "r"
    assert s.ended and [c[2].get("step") for c in srv.calls if c[1].endswith("/events")] == [0, 1]


@pytest.mark.asyncio
async def test_async_sensors_may_be_coroutines_and_run_together() -> None:
    r = SensorRegistry()

    async def slow(event):
        return event.tool == "pay"

    r.add("slow", slow, on="tool_call")
    r.add("fast", lambda e: True, on="tool_call")
    assert await r.aread(pay()) == {"slow": True, "fast": True}
    assert r.read(pay())["slow"] == "failed"  # the sync reader cannot await


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "decision"), [("block", "deny"), ("allow", "allow")])
async def test_async_retries_and_fail_mode(mode: str, decision: str) -> None:
    srv = FakeServer()
    s = await aclient(srv, retries=1, fail_mode=mode).start_session("s1")
    srv.script = [httpx.ConnectError("down"), httpx.Response(503, json={})]
    v = await s.check(pay())
    assert v.decision == decision and v.degraded
    srv.script = [httpx.ConnectError("blip")]
    assert (await s.check(pay())).allowed and not (await s.check(pay())).degraded


@pytest.mark.asyncio
async def test_async_missing_sensors_and_resync() -> None:
    srv = FakeServer()
    srv.script = [httpx.Response(422, json={"error": {"code": "missing_aps", "message": "x", "missing": ["z"]}})]
    with pytest.raises(MissingSensors):
        await aclient(srv).start_session("s1")
    s = await aclient(srv, retries=0).start_session("s1")
    srv.next_step = 1
    assert (await s.check(pay())).allowed  # step 0 is stale: the SDK reads the server's step and resends
    assert srv.calls[-1][2]["step"] == 1


@pytest.mark.asyncio
async def test_async_guard_node_and_steer_cap() -> None:
    srv = FakeServer()
    guard = AsyncDomeGuard(aclient(srv))
    node = guard.node(lambda s: pay(), on_steer=steer_as_tool_message)
    router = guard.router(allow="tools", steer="agent", deny="refuse", max_steers=2)
    cfg = {"configurable": {"thread_id": "s1"}}
    from langchain_core.messages import AIMessage

    state: dict = {"messages": [AIMessage("", tool_calls=[{"name": "pay", "args": {}, "id": "c1"}])]}
    assert router(await node(state, cfg)) == "tools"
    srv.decision = {"decision": "steer", "steer": {"message": "wait"}}
    seen = []
    for _ in range(3):
        out = await node(state, cfg)
        state["dome"] = out["dome"]
        seen.append(router(state))
        assert out["messages"][0].tool_call_id == "c1" and out["messages"][0].content == "[Policy] wait"
    assert seen == ["agent", "agent", "refuse"]  # the third steer in a run is over the cap
    assert (await guard.end(cfg)) is not None


# -- placement: checkpoints, guard decorator, coverage, wrap --------------------------------------------

from vijil_dome.frv import NoActiveSession  # noqa: E402


def sent(srv: FakeServer) -> list[dict]:
    return [b for m, p, b in srv.calls if p.endswith("/events")]


def test_a_checkpoint_runs_only_its_sensors() -> None:
    srv = FakeServer()
    c = client(srv)
    only_pay = c.checkpoint("before_pay", "tool_call", ["is_pay"])
    with c.start_session("s1") as s:
        v = only_pay.check(pay(), session=s)
    assert v.checkpoint == "before_pay" and list(v.sensed) == ["is_pay"]
    assert sent(srv)[0]["aps"] == {"is_pay": True}


def test_a_checkpoint_rejects_unknown_sensors_and_kinds() -> None:
    c = client(FakeServer())
    with pytest.raises(ValueError):
        c.checkpoint("x", "tool_call", ["nope"])
    with pytest.raises(ValueError):
        c.checkpoint("x", "bogus", [])


def test_a_checkpoint_with_no_sensors_still_sends_its_event() -> None:
    srv = FakeServer()
    c = client(srv)
    with c.start_session("s1") as s:
        c.checkpoint("quiet", "tool_call", []).check(pay(), session=s)
    assert len(sent(srv)) == 1 and sent(srv)[0]["aps"] == {}


def test_a_checkpoint_uses_the_active_session_or_says_there_is_none() -> None:
    srv = FakeServer()
    c = client(srv)
    cp = c.checkpoint("cp", "tool_call", ["is_pay"])
    with pytest.raises(NoActiveSession):
        cp.check(pay())
    with c.start_session("s1"):
        assert cp.check(pay()).checkpoint == "cp"


def test_guard_decorator_checks_before_and_after_and_skips_a_blocked_call() -> None:
    srv = FakeServer()
    c = client(srv)
    ran: list[int] = []

    @c.guard(before=c.checkpoint("b", "tool_call", ["is_pay"]), name="pay", event=lambda amount: {"tool": "pay", "args": {"amount": amount}})
    def do_pay(amount: int) -> dict:
        ran.append(amount)
        return {"ok": True}

    with c.start_session("s1"):
        assert do_pay(5) == {"ok": True}
        srv.decision = {"decision": "deny"}
        with pytest.raises(DomeBlocked):
            do_pay(6)
    assert ran == [5]


def test_coverage_names_where_each_fact_is_sensed_and_what_is_missing(tmp_path: Path) -> None:
    pol = tmp_path / "policy.yaml"
    pol.write_text("aps:\n- {name: is_pay, role: acts, target: [tool_call]}\n- {name: big, role: acts, target: [tool_call]}\nnorms: []\n")
    c = client(FakeServer())
    c.checkpoint("only_pay", "tool_call", ["is_pay"])
    cov = c.coverage(pol)
    assert cov.placements == {"is_pay": ["only_pay"], "big": []} and cov.gaps == [("big", "tool_call")] and not cov.complete


def test_wrap_places_sensors_on_a_node_and_holds_back_a_blocked_call() -> None:
    from langchain_core.messages import AIMessage

    srv = FakeServer()
    c = client(srv)
    guard = DomeGuard(c)
    ran: list[int] = []

    def tool_node(state):
        ran.append(1)
        return {"messages": [("tool", "done")]}

    node = guard.wrap(
        tool_node, name="pay", before=c.checkpoint("before_pay", "tool_call", ["is_pay"]),
        before_event=lambda s: pay(),
    )
    assert guard.placements() == [{"node": "pay", "phase": "before", "checkpoint": "before_pay", "kind": "tool_call", "sensors": ["is_pay"]}]
    state = {"messages": [AIMessage("", tool_calls=[{"name": "pay", "args": {}, "id": "c1"}])]}
    cfg = {"configurable": {"thread_id": "s1"}}
    out = node(state, cfg)
    assert ran == [1] and out["dome"]["checkpoint"] == "before_pay"
    srv.decision = {"decision": "steer", "steer": {"message": "wait"}}
    out = node(state, cfg)
    assert ran == [1] and out["messages"][0].content == "[Policy] wait" and out["dome"]["blocks"] == 1


def test_router_gives_up_after_max_blocks_counting_denies_too() -> None:
    router = DomeGuard(client(FakeServer())).router(allow="t", steer="a", deny="a", max_blocks=2, give_up="stop")
    assert router({"dome": {"decision": "deny", "blocks": 2}}) == "a"
    assert router({"dome": {"decision": "deny", "blocks": 3}}) == "stop"


def test_wrap_refuses_a_checkpoint_it_could_never_run() -> None:
    c = client(FakeServer())
    guard = DomeGuard(c)
    with pytest.raises(ValueError, match="before_event"):
        guard.wrap(lambda s: {}, before=c.checkpoint("b", "tool_call", ["is_pay"]))
    with pytest.raises(ValueError, match="after_event"):
        guard.wrap(lambda s: {}, after=c.checkpoint("a", "tool_result", []))


def test_a_blocked_after_check_discards_everything_the_node_produced() -> None:
    srv = FakeServer()
    c = client(srv)
    guard = DomeGuard(c)
    node = guard.wrap(
        lambda s: {"result": "secret", "messages": [("tool", "secret")]}, name="lookup",
        after=c.checkpoint("after_lookup", "tool_result", []), after_event=lambda s, u: Event.build("tool_result", "lookup", result="x"),
        on_block=lambda v, s: {"messages": [("tool", "held back")]},
    )
    srv.decision = {"decision": "deny"}
    out = node({"messages": []}, {"configurable": {"thread_id": "s1"}})
    assert "result" not in out and out["messages"] == [("tool", "held back")]


def test_a_skipped_check_keeps_the_run_counts() -> None:
    c = client(FakeServer())
    node = DomeGuard(c).node(lambda s: None)
    prior = {"decision": "steer", "steers": 2, "blocks": 3}
    out = node({"dome": prior}, {"configurable": {"thread_id": "s1"}})
    assert out["dome"]["steers"] == 2 and out["dome"]["blocks"] == 3


def test_wrap_passes_the_run_config_to_a_node_that_asks_for_it() -> None:
    seen = []

    def remember(state, config):
        seen.append(config)
        return {}

    node = DomeGuard(client(FakeServer())).wrap(remember, name="n")
    node({"messages": []}, {"configurable": {"thread_id": "s1"}})
    assert seen == [{"configurable": {"thread_id": "s1"}}]


def test_a_result_event_cannot_name_the_tool_twice() -> None:
    c = client(FakeServer())

    @c.guard(after=c.checkpoint("after_pay", "tool_result", []), result_event=lambda result, amount: {"tool": "pay", "result": result})
    def pay_fn(amount: int) -> int:
        return amount

    with c.start_session("s1"):
        assert pay_fn(5) == 5


def test_resuming_a_session_continues_at_the_servers_step() -> None:
    srv = FakeServer()
    srv.script = [httpx.Response(200, json={"step": 4})]
    s = client(srv).start_session("s1")
    assert s.step == 4


def test_concurrent_checks_on_one_session_send_distinct_steps() -> None:
    from concurrent.futures import ThreadPoolExecutor

    srv = FakeServer()
    with client(srv).start_session("s1") as s, ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: s.check(pay()), range(16)))
    steps = [c[2]["step"] for c in srv.calls if c[1].endswith("/events")]
    assert sorted(steps) == list(range(16))


def test_a_graph_run_without_a_thread_id_is_refused() -> None:
    node = DomeGuard(client(FakeServer())).node(lambda s: pay())
    with pytest.raises(ValueError, match="thread_id"):
        node({"messages": []}, {})


def test_a_failed_end_can_be_retried() -> None:
    srv = FakeServer()
    guard = DomeGuard(client(srv))
    cfg = {"configurable": {"thread_id": "s1"}}
    guard.session(cfg)
    srv.script = [httpx.Response(503, json={"error": {"code": "unavailable", "message": "x"}})] * 3
    with pytest.raises(Exception):  # noqa: B017
        guard.end(cfg)
    assert guard.end(cfg) is not None


def test_wrap_passes_config_by_keyword() -> None:
    seen = []

    def keyword_only(state, *, config):
        seen.append(config)
        return {}

    node = DomeGuard(client(FakeServer())).wrap(keyword_only, name="n")
    node({"messages": []}, {"configurable": {"thread_id": "s1"}})
    assert seen == [{"configurable": {"thread_id": "s1"}}]


def test_a_lost_response_is_reconciled_before_the_next_check() -> None:
    srv = FakeServer()
    s = client(srv, fail_mode="allow").start_session("s1")
    srv.script = [httpx.ConnectError("lost")] * 3
    assert s.check(pay()).degraded
    srv.next_step = 1  # the server did apply the first event
    assert s.check(pay()).allowed
    assert [c[2]["step"] for c in srv.calls if c[1].endswith("/events")][-1] == 1


@pytest.mark.asyncio
async def test_a_cancelled_check_is_reconciled_before_the_next_one() -> None:
    import asyncio

    srv = FakeServer()
    s = await aclient(srv).start_session("s1")
    srv.script = [asyncio.CancelledError()]
    with pytest.raises(asyncio.CancelledError):
        await s.check(pay())
    srv.next_step = 1  # the server applied the event before the caller was cancelled
    assert (await s.check(pay())).allowed
    assert srv.calls[-1][2]["step"] == 1


def test_a_gateway_error_with_a_non_object_body_is_unavailable_not_a_crash() -> None:
    srv = FakeServer()
    s = client(srv, retries=0, fail_mode="allow").start_session("s1")
    srv.script = [httpx.Response(503, json={"error": "unavailable"})]
    assert s.check(pay()).degraded


def test_a_checkpoint_checks_in_its_own_clients_session_not_a_nested_one() -> None:
    outer_srv, inner_srv = FakeServer(), FakeServer()
    outer, inner = client(outer_srv), client(inner_srv, enabled=False)
    before_pay = outer.checkpoint("before_pay", "tool_call", ["is_pay"])
    with outer.start_session("s1"), inner.start_session("s1"):
        before_pay.check(tool="pay", args={"amount": 5})
    assert [c for c in outer_srv.calls if c[1].endswith("/events")] and not inner_srv.calls


def test_a_checkpoint_refuses_another_clients_session() -> None:
    other = client(FakeServer()).start_session("s1")
    with pytest.raises(ValueError, match="different client"):
        client(FakeServer()).checkpoint("c", "tool_call", ["is_pay"]).check(tool="pay", args={"amount": 5}, session=other)


def test_the_router_refuses_a_state_with_no_verdict() -> None:
    with pytest.raises(RuntimeError, match="no 'dome' verdict"):
        DomeGuard(client(FakeServer())).router(allow="tools", deny="refuse")({"messages": []})


def test_event_fields_cannot_change_the_events_kind() -> None:
    c = client(FakeServer())
    cp = c.checkpoint("before_pay", "tool_call", ["is_pay"])
    with pytest.raises(ValueError, match="cannot carry type"):
        cp.check(tool="pay", args={"amount": 5}, type="user_input", session=c.start_session("s1"))
    assert Event.build("tool_call", "pay", type="tool_call")["type"] == "tool_call"


def test_a_mismatch_on_a_resent_event_means_it_was_applied_and_is_not_sent_again() -> None:
    srv = FakeServer()
    s = client(srv, retries=1, fail_mode="allow").start_session("s1")
    srv.script = [httpx.ReadTimeout("reply lost"), httpx.Response(409, json={"error": {"code": "step_mismatch", "message": "x", "expected_step": 1}})]
    srv.next_step = 1
    assert s.check(pay()).degraded
    assert [c[2]["step"] for c in srv.calls if c[1].endswith("/events")] == [0, 0]


@pytest.mark.parametrize("reply", [httpx.Response(500, json={"error": {"code": "internal", "message": "x"}}), httpx.Response(200, text="<html>proxy</html>")])
def test_a_server_error_or_an_unreadable_reply_applies_fail_mode(reply: httpx.Response) -> None:
    srv = FakeServer()
    s = client(srv, retries=0, fail_mode="allow").start_session("s1")
    srv.script = [reply]
    assert s.check(pay()).degraded


def test_agent_and_session_ids_are_escaped_in_the_path() -> None:
    srv = FakeServer()
    srv.script = [httpx.Response(201, json={"step": 0})]
    client(srv).start_session("conv?1/x")
    assert srv.calls[0][1] == "/v1/agents/a1/sessions/conv%3F1%2Fx"


def test_a_thread_whose_session_ended_continues_in_a_new_one() -> None:
    srv = FakeServer()
    guard = DomeGuard(client(srv))
    node = guard.node(lambda s: pay())
    cfg = {"configurable": {"thread_id": "s1"}}
    node({"messages": []}, cfg)
    srv.script = [httpx.Response(410, json={"error": {"code": "session_ended", "message": "x"}}), httpx.Response(201, json={"step": 0})]
    with pytest.raises(SessionEnded):
        node({"messages": []}, cfg)
    assert node({"messages": []}, cfg)["dome"]["decision"] == "allow"
    assert guard.session(cfg).session_id.startswith("s-")


def test_the_steer_count_restarts_after_an_allowed_event() -> None:
    srv = FakeServer()
    node = DomeGuard(client(srv)).node(lambda s: pay())
    cfg = {"configurable": {"thread_id": "s1"}}
    state: dict = {}
    for decision in ("steer", "allow", "steer"):
        srv.decision = {"decision": decision, "steer": {"message": "wait"}} if decision == "steer" else {"decision": "allow"}
        state["dome"] = node(state, cfg)["dome"]
    assert state["dome"]["steers"] == 1


def test_one_threads_slow_start_does_not_hold_up_another() -> None:
    import threading

    srv = FakeServer()
    c = client(srv)
    guard = DomeGuard(c)
    release, started = threading.Event(), threading.Event()
    real = c.start_session

    def slow_for_a(session_id=None):
        if session_id == "a":
            started.set()
            release.wait(5)
        return real(session_id)

    c.start_session = slow_for_a  # type: ignore[method-assign]
    slow = threading.Thread(target=guard.session, args=({"configurable": {"thread_id": "a"}},))
    slow.start()
    assert started.wait(5)
    assert guard.session({"configurable": {"thread_id": "b"}}).session_id == "b"
    release.set()
    slow.join()


def test_a_reply_with_no_valid_decision_is_unavailable_not_a_silent_pass() -> None:
    srv = FakeServer()
    s = client(srv, retries=0).start_session("s1")
    srv.script = [httpx.Response(200, json={"step": 0, "decision": None})]
    v = s.check(pay())
    assert v.degraded and v.denied


def test_a_server_error_at_start_defers_the_start() -> None:
    srv = FakeServer()
    srv.script = [httpx.Response(500, json={"error": {"code": "internal", "message": "x"}})]
    s = client(srv, retries=0, fail_mode="allow").start_session("s1")
    assert s.check(pay()).allowed


def test_the_guard_keeps_no_gate_once_a_session_is_started() -> None:
    guard = DomeGuard(client(FakeServer()))
    guard.session({"configurable": {"thread_id": "a"}})
    assert guard._gates == {}


def test_two_expired_threads_never_share_a_session_id() -> None:
    srv = FakeServer()
    guard = DomeGuard(client(srv))
    ids = set()
    for thread in ("account.alpha", "account.beta"):
        cfg = {"configurable": {"thread_id": thread}}
        guard.session(cfg).expired = True
        ids.add(guard.session(cfg).session_id)
    assert len(ids) == 2 and not ids & {"account.alpha", "account.beta", "account.1"}


def test_a_failed_recovery_start_applies_fail_mode() -> None:
    srv = FakeServer()
    s = client(srv, retries=0, fail_mode="allow").start_session("s1")
    srv.script = [httpx.Response(404, json={"error": {"code": "session_not_started", "message": "x"}}), httpx.ConnectError("down")]
    assert s.check(pay()).degraded


def test_waiters_keep_one_gate_even_when_the_first_start_fails() -> None:
    import threading
    import time

    c = client(FakeServer())
    guard = DomeGuard(c)
    release = threading.Event()
    cfg = {"configurable": {"thread_id": "a"}}

    def failing_start(session_id=None):
        release.wait(5)
        raise MissingSensors(["x"])

    c.start_session = failing_start  # type: ignore[method-assign]
    threads = [threading.Thread(target=lambda: pytest.raises(MissingSensors, guard.session, cfg)) for _ in range(2)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not (guard._gates.get("a") and guard._gates["a"].users == 2):
        time.sleep(0.01)
    assert len(guard._gates) == 1 and guard._gates["a"].users == 2
    release.set()
    for t in threads:
        t.join()
    assert guard._gates == {}


def test_event_agent_is_empty_unless_given() -> None:
    assert Event.build("user_input", text="hi").agent == ""
    assert Event.build("tool_call", "pay", agent="payer").agent == "payer"


@pytest.mark.asyncio
async def test_langgraph_node_tags_events_with_its_agent() -> None:
    from langgraph.graph import END, START, StateGraph

    seen: list[str] = []
    ac = aclient(FakeServer())
    ac.observe(lambda event, verdict: seen.append(event.agent))
    guard = AsyncDomeGuard(ac)
    g = StateGraph(dict)  # type: ignore[type-var]
    g.add_node("check", guard.node(lambda s: {"text": "hi"}, checkpoint=ac.checkpoint("c", "user_input", []), agent="planner"))
    g.add_edge(START, "check")
    g.add_edge("check", END)
    await g.compile().ainvoke({}, {"configurable": {"thread_id": "t"}})
    assert seen == ["planner"]
