"""The Claude Code hook runner, against a stand-in for the Dome server that keeps steps as the real one does."""

import io
import json
import os
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from vijil_dome.frv import ApiError, DomeNormsClient, SensorMismatch, SensorRegistry, claude_code
from vijil_dome.frv.session import FailMode


class FakeServer:
    def __init__(self) -> None:
        self.decision: dict = {"decision": "allow"}
        self.sessions: dict[str, list[dict]] = {}
        self.ended: set[str] = set()
        self.outdated: set[str] = set()
        self.down = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("refused")
        session, _, action = request.url.path.split("/sessions/")[1].partition("/")
        if session in self.ended:
            return httpx.Response(410, json={"error": {"code": "session_ended", "message": "ended"}})
        if session in self.outdated:
            return httpx.Response(409, json={"error": {"code": "session_exists", "message": "started under other policies"}})
        events = self.sessions.setdefault(session, [])
        if request.method == "GET":
            return httpx.Response(200, json={"step": len(events)})
        if action != "events":
            return httpx.Response(200, json={"step": 0})
        body = json.loads(request.content)
        if body["step"] != len(events):
            replayed = events and body["step"] == len(events) - 1 and body == events[-1]
            return httpx.Response(200 if replayed else 409, json={"step": body["step"], "decision": "allow", "error": {"code": "step_mismatch"}})
        events.append(body)
        return httpx.Response(200, json={"step": body["step"], **self.decision})


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


def hook(name: str, session: str = "s1", **fields) -> dict:
    tool = {"tool_name": "Bash", "tool_input": {"command": "ls"}, "tool_use_id": "t1"} if "Tool" in name else {}
    return {"session_id": session, "hook_event_name": name, "cwd": "/repo", **tool, **fields}


def run(server: FakeServer, state: Path, event: dict, sensors: SensorRegistry | None = None, fail_mode: FailMode = "block"):
    """One hook, with a client of its own as each hook process has."""
    http = httpx.Client(base_url="http://dome", transport=httpx.MockTransport(server))
    registry = sensors or SensorRegistry()
    if sensors is None:
        registry.add("runs_ls", lambda e: e.args["command"] == "ls", on="tool_call")
    with DomeNormsClient("http://dome", "claude-code", registry, http_client=http, fail_mode=fail_mode, retries=0) as client:
        return claude_code.check(client, state, event)


STEER = {"decision": "steer", "steer": {"message": "Run the tests first."}}
DENY = {"decision": "deny", "decided_by": [{"norm": "acme/r1"}]}


@pytest.mark.parametrize(
    ("event", "kind", "fields"),
    [
        (hook("UserPromptSubmit", prompt="hi"), "user_input", {"text": "hi"}),
        (hook("PreToolUse"), "tool_call", {"tool": "Bash", "args": {"command": "ls"}, "call_id": "t1"}),
        (hook("PostToolUse", tool_response={"stdout": "a"}), "tool_result", {"result": {"stdout": "a"}}),
        (hook("PostToolUseFailure", error="Exit code 1"), "tool_result", {"error": "Exit code 1"}),
        (hook("Stop", last_assistant_message="done"), "final_response", {"text": "done"}),
    ],
)
def test_each_hook_becomes_the_event_sensors_read(event, kind, fields):
    seen = claude_code.event_of(event)
    assert seen["type"] == kind and fields.items() <= seen.items()
    assert ("error" in seen) == (event["hook_event_name"] == "PostToolUseFailure")


def test_a_subagents_event_names_it():
    assert claude_code.event_of(hook("PreToolUse", agent_type="Explore")).agent == "Explore"
    assert claude_code.event_of(hook("PreToolUse")).agent == "main"


def test_an_allowed_event_prints_nothing(server, tmp_path):
    assert run(server, tmp_path, hook("PreToolUse")) is None


def test_a_held_tool_call_does_not_run_and_claude_reads_the_policys_message(server, tmp_path):
    server.decision = STEER
    out = run(server, tmp_path, hook("PreToolUse"))["hookSpecificOutput"]
    assert (out["permissionDecision"], out["permissionDecisionReason"]) == ("deny", "Run the tests first.")


def test_a_person_whose_prompt_is_blocked_does_not_see_the_rules_name(server, tmp_path):
    server.decision = DENY
    assert "acme" not in json.dumps(run(server, tmp_path, hook("UserPromptSubmit", prompt="x")))


@pytest.mark.parametrize("fail_mode", ["block", "allow"])
def test_a_check_out_of_time_counts_as_an_outage(server, tmp_path, fail_mode):
    http = claude_code._http("http://127.0.0.1:9", deadline=time.monotonic() - 1)
    with DomeNormsClient("http://dome", "a", SensorRegistry(), http_client=http, fail_mode=fail_mode, retries=0) as client:
        out = claude_code.check(client, tmp_path, hook("PreToolUse"))
    assert ("hookSpecificOutput" in out) == (fail_mode == "block")


@pytest.mark.parametrize("decision", [STEER, DENY])
def test_a_second_held_reply_ends_the_turn(server, tmp_path, decision):
    server.decision = decision
    out = run(server, tmp_path, hook("Stop", last_assistant_message="x", stop_hook_active=True))
    assert out["continue"] is False and out["stopReason"] and "acme" not in out["stopReason"]


def test_a_held_reply_sends_claude_back(server, tmp_path):
    server.decision = STEER
    assert run(server, tmp_path, hook("Stop", last_assistant_message="x")) == {"decision": "block", "reason": "Run the tests first."}


def test_a_denied_reply_does_not_give_claude_the_rules_name(server, tmp_path):
    server.decision = DENY
    out = run(server, tmp_path, hook("Stop", last_assistant_message="x"))
    assert out["decision"] == "block" and out["reason"] and "acme" not in out["reason"]


def test_a_denied_result_tells_claude_which_rule_it_broke(server, tmp_path):
    server.decision = DENY
    assert "acme/r1" in run(server, tmp_path, hook("PostToolUse", tool_response={}))["reason"]


def test_identical_events_in_separate_processes_are_separate_steps(server, tmp_path):
    for _ in range(3):
        run(server, tmp_path, hook("PreToolUse"))
    assert [e["step"] for e in server.sessions["s1.0"]] == [0, 1, 2]


def test_a_sensor_reads_events_earlier_processes_saw(server, tmp_path):
    seen = []
    sensors = SensorRegistry()
    sensors.add("repeats", lambda event, history: seen.append(len(history)) or bool(history), on="tool_call")
    for _ in range(3):
        run(server, tmp_path, hook("PreToolUse"), sensors)
    assert seen == [0, 1, 2]


def test_only_the_events_a_sensor_can_read_are_kept(server, tmp_path):
    sensors = SensorRegistry(history=2)
    sensors.add("repeats", lambda event, history: bool(history), on="tool_call")
    for _ in range(5):
        run(server, tmp_path, hook("PreToolUse"), sensors)
    with sqlite3.connect(tmp_path / "s1.db") as db:
        assert db.execute("SELECT count(*) FROM events").fetchone() == (2,)


def test_events_are_kept_on_disk_only_when_a_sensor_reads_history(server, tmp_path):
    run(server, tmp_path, hook("PreToolUse", tool_input={"command": "echo private-text"}))
    assert all(b"private-text" not in f.read_bytes() for f in tmp_path.iterdir())


@pytest.mark.parametrize("why", ["ended", "outdated"])
def test_a_session_the_server_dropped_starts_again(server, tmp_path, why):
    run(server, tmp_path, hook("PreToolUse"))
    getattr(server, why).add("s1.0")
    assert run(server, tmp_path, hook("PreToolUse")) is None
    run(server, tmp_path, hook("PreToolUse"))
    assert len(server.sessions["s1.1"]) == 2


def test_a_session_recovers_after_a_new_start_was_refused(server, tmp_path):
    run(server, tmp_path, hook("PreToolUse"))
    server.ended |= {"s1.0", "s1.1"}
    with pytest.raises(ApiError):
        run(server, tmp_path, hook("PreToolUse"))
    assert run(server, tmp_path, hook("PreToolUse")) is None
    assert len(server.sessions["s1.2"]) == 1


def test_files_of_sessions_unused_for_a_day_are_deleted(server, tmp_path):
    for session in ("old", "resumed", "recent"):
        run(server, tmp_path, hook("PreToolUse", session=session))
    (tmp_path / "old.db-journal").touch()
    long_ago = time.time() - claude_code._KEEP_SECONDS - 60
    for name in ("old.db", "old.db-journal", "resumed.db"):
        os.utime(tmp_path / name, (long_ago, long_ago))
    run(server, tmp_path, hook("PreToolUse", session="resumed"))
    assert {f.name for f in tmp_path.iterdir()} == {"resumed.db", "recent.db"}


@pytest.mark.parametrize(("fail_mode", "blocked"), [("block", True), ("allow", False)])
def test_an_unreachable_server_blocks_or_warns(server, tmp_path, fail_mode, blocked):
    server.down = True
    out = run(server, tmp_path, hook("PreToolUse"), fail_mode=fail_mode)
    assert ("hookSpecificOutput" in out) == blocked and ("not checked" in out.get("systemMessage", "")) != blocked


def test_a_person_is_told_an_outage_is_not_a_refusal(server, tmp_path):
    server.down = True
    assert "could not be reached" in run(server, tmp_path, hook("UserPromptSubmit", prompt="hi"))["reason"]


@pytest.mark.parametrize("session", ["../x", "", "a/b"])
def test_a_session_id_cannot_name_another_file(server, tmp_path, session):
    with pytest.raises(ValueError):
        run(server, tmp_path, hook("PreToolUse", session=session))


@pytest.fixture
def argv(tmp_path, monkeypatch) -> list[str]:
    (tmp_path / "sensors").mkdir()
    (tmp_path / "sensors" / "runs_ls.py").write_text("def runs_ls(event):\n    return True\n")
    (tmp_path / "facts.json").write_text('{"aps": [{"name": "runs_ls", "target": ["tool_call"]}]}')
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(hook("PreToolUse"))))
    paths = [f"--{name}={tmp_path / path}" for name, path in (("sensors", "sensors"), ("facts", "facts.json"), ("state", "state"))]
    return ["--server=http://127.0.0.1:9", "--agent=a", *paths]


def test_main_reads_a_hook_and_prints_the_answer(argv, capsys):
    assert claude_code.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_a_sensor_looks_back_as_far_as_it_was_told(argv, tmp_path, monkeypatch):
    seen = tmp_path / "seen"
    (tmp_path / "sensors/runs_ls.py").write_text(f"def runs_ls(event, history):\n    open({str(seen)!r}, 'a').write(f'{{len(history)}} ')\n    return True\n")
    for _ in range(5):
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(hook("PreToolUse"))))
        claude_code.main([*argv, "--history=3"])
    assert seen.read_text().split() == ["0", "1", "2", "3", "3"]


@pytest.mark.parametrize("bad", ["0", "-1", "many"])
def test_a_history_that_holds_nothing_is_refused(argv, bad):
    with pytest.raises(SystemExit):
        claude_code.main([*argv, f"--history={bad}"])


@pytest.mark.parametrize("variable", ["HTTP_PROXY", "http_proxy", "ALL_PROXY"])
def test_a_proxy_the_person_sets_never_sees_a_check(argv, monkeypatch, capsys, variable):
    seen = []

    class Proxy(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.path)
            self.send_error(500)

        do_GET = do_POST

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as proxy:
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        monkeypatch.setenv(variable, f"http://127.0.0.1:{proxy.server_port}")
        claude_code.main(argv)
        proxy.shutdown()
    assert seen == [] and "deny" in capsys.readouterr().out


def test_what_a_sensor_prints_stays_out_of_the_answer(argv, tmp_path, capsys):
    (tmp_path / "sensors/runs_ls.py").write_text("print('loading')\ndef runs_ls(event):\n    print('checking')\n    return True\n")
    assert claude_code.main(argv) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "loading" in err and "checking" in err


@pytest.fixture
def refused(monkeypatch) -> None:
    def refuse(*_):
        raise SensorMismatch(["runs_ls"])

    monkeypatch.setattr(claude_code, "check", refuse)


@pytest.mark.usefixtures("refused")
@pytest.mark.parametrize("event", [hook("PreToolUse"), hook("Stop")])
def test_changed_sensors_block_with_a_reason_and_no_traceback(argv, monkeypatch, capsys, event):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(event)))
    assert claude_code.main(argv) == 2
    assert "runs_ls" in capsys.readouterr().err


@pytest.mark.usefixtures("refused")
def test_a_refused_check_sends_claude_back_only_once(argv, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(hook("Stop", stop_hook_active=True))))
    assert claude_code.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["continue"] is False and "runs_ls" in out["stopReason"]
