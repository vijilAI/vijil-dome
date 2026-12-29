"""Claude Code hooks: read one hook event on stdin, check it on the Dome server, print the answer Claude Code expects."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import ssl
import sys
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager, redirect_stdout, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from vijil_dome.frv.client import DomeNormsClient
from vijil_dome.frv.errors import ApiError, DomeNormsError
from vijil_dome.frv.models import Event, Verdict
from vijil_dome.frv.sensors import SensorRegistry, load_sensors

Hook = dict[str, Any]
_SESSION_ID = re.compile(r"[A-Za-z0-9._-]{1,100}")
CHECK_SECONDS = 7  # for everything one hook does, so Claude Code never has to stop it halfway
_REQUEST_SECONDS = 2.0
_LOCK_WAIT_SECONDS = 4.0
_KEEP_SECONDS = 24 * 3600  # by then the server has ended an idle session
_OUTAGE = "Your company's policy check could not be reached, so this was held back. Try again shortly; if it keeps happening, tell your IT team."
HISTORY = 200
BLOCK = 2  # the exit code on which a coding agent blocks and reads the reason from stderr


def event_of(hook: Hook) -> Event | None:
    """The Dome event a hook reports, or None for a hook no rule can read."""
    name = hook["hook_event_name"]
    if name == "UserPromptSubmit":
        return Event.build("user_input", text=hook["prompt"], **_origin(hook))
    if name == "Stop":
        return Event.build("final_response", text=hook.get("last_assistant_message") or "", **_origin(hook))
    if name not in ("PreToolUse", "PostToolUse", "PostToolUseFailure"):
        return None
    tool = {"tool": hook["tool_name"], "args": hook["tool_input"], "call_id": hook.get("tool_use_id"), **_origin(hook)}
    if name == "PreToolUse":
        return Event.build("tool_call", hook["tool_name"], **tool)
    outcome = {"error": hook["error"]} if name == "PostToolUseFailure" else {"result": hook["tool_response"]}
    return Event.build("tool_result", hook["tool_name"], **tool, **outcome)


def _origin(hook: Hook) -> dict[str, Any]:
    return {"cwd": hook.get("cwd"), "agent": hook.get("agent_type") or "main"}


def answer(hook: Hook, verdict: Verdict) -> Hook | None:
    """What to print for Claude Code; None lets the event through."""
    name = hook["hook_event_name"]
    if verdict.allowed:
        return {"systemMessage": f"Vijil Dome could not be reached: this {name} was not checked."} if verdict.degraded else None
    if name == "PreToolUse":
        return _output(name, permissionDecision="deny", permissionDecisionReason=verdict.message)
    if name == "PostToolUseFailure":
        return _output(name, additionalContext=verdict.message)
    if _already_sent_back(hook):
        return _end_turn(_for_the_user(verdict))
    return {"decision": "block", "reason": verdict.message if name == "PostToolUse" else _for_the_user(verdict)}


def _already_sent_back(hook: Hook) -> bool:
    return hook["hook_event_name"] == "Stop" and bool(hook.get("stop_hook_active"))


def _end_turn(reason: str) -> Hook:
    return {"continue": False, "stopReason": reason}


def _for_the_user(verdict: Verdict) -> str:
    return _OUTAGE if verdict.degraded else verdict.user_message()


def _output(name: str, **fields: str) -> Hook:
    return {"hookSpecificOutput": {"hookEventName": name, **fields}}


@dataclass
class SessionFile:
    """What one Claude session needs between hooks, each of which is a new process."""

    db: sqlite3.Connection

    @classmethod
    @contextmanager
    def locked(cls, state_dir: Path, session_id: str) -> Iterator[SessionFile]:
        """Hold the session's file until the block ends, so parallel tool calls reach the server one at a time."""
        if not _SESSION_ID.fullmatch(session_id):
            raise ValueError("the hook's session_id is not one Claude Code sends")
        state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        file = state_dir / f"{session_id}.db"
        file.touch()
        _delete_unused(state_dir)
        with closing(sqlite3.connect(file, timeout=_LOCK_WAIT_SECONDS, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS events (n INTEGER PRIMARY KEY, event TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS expired (n INTEGER PRIMARY KEY)")
            try:
                yield cls(db)
            finally:
                db.execute("COMMIT")

    @property
    def restarts(self) -> int:
        return int(self.db.execute("SELECT count(*) FROM expired").fetchone()[0])

    def restart(self) -> None:
        self.db.execute("INSERT INTO expired DEFAULT VALUES")

    def history(self, limit: int) -> list[Event]:
        rows = self.db.execute("SELECT event FROM events ORDER BY n DESC LIMIT ?", (limit,)).fetchall()
        return [Event(json.loads(row[0])) for row in reversed(rows)]

    def remember(self, event: Event, limit: int) -> None:
        self.db.execute("INSERT INTO events (event) VALUES (?)", (json.dumps(event),))
        self.db.execute("DELETE FROM events WHERE n <= (SELECT max(n) FROM events) - ?", (limit,))


def _delete_unused(state_dir: Path) -> None:
    oldest = time.time() - _KEEP_SECONDS
    for file in state_dir.glob("*.db*"):
        with suppress(OSError):  # another hook deleted it first, or Windows has it open
            if file.stat().st_mtime < oldest:
                file.unlink()


def check(client: DomeNormsClient, state_dir: Path, hook: Hook) -> Hook | None:
    event = event_of(hook)
    if event is None:
        return None
    with SessionFile.locked(state_dir, hook["session_id"]) as saved:
        verdict = _decide(client, saved, hook["session_id"], event)
        if client.sensors.reads_history:
            saved.remember(event, client.sensors.history)
    return answer(hook, verdict)


_START_AGAIN = ("session_ended", "session_exists")  # the server let it expire, or its policy or sensors changed


def _decide(client: DomeNormsClient, saved: SessionFile, session_id: str, event: Event) -> Verdict:
    history = saved.history(client.sensors.history) if client.sensors.reads_history else []
    try:
        return client.resume_session(f"{session_id}.{saved.restarts}", history).check(event)
    except ApiError as exc:
        if exc.code not in _START_AGAIN:
            raise
        saved.restart()
        return client.resume_session(f"{session_id}.{saved.restarts}", history).check(event)


def _http(server: str, deadline: float, ca_file: str | None = None) -> httpx.Client:
    """A client that ignores the person's proxy and certificate variables, which could send checks to another server."""

    def limit(request: httpx.Request) -> None:
        left = deadline - time.monotonic()
        if left <= 0:
            raise httpx.ConnectTimeout("no time left for this hook", request=request)
        request.extensions["timeout"] = httpx.Timeout(min(_REQUEST_SECONDS, left)).as_dict()

    verify = ssl.create_default_context(cafile=ca_file) if ca_file else True
    return httpx.Client(base_url=server.rstrip("/"), event_hooks={"request": [limit]}, trust_env=False, verify=verify)


def positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{text} is not 1 or more")
    return number


class Refused(Exception):
    """The server refused to check this event, so it must not go through."""


def answer_stdin(argv: list[str] | None = None) -> Hook | None:
    """Check the hook event on stdin and return what to answer. Raises ``Refused``."""
    deadline = time.monotonic() + CHECK_SECONDS
    ap = argparse.ArgumentParser(description="Check one hook event of a coding agent against a policy.")
    ap.add_argument("--server", required=True, help="the Dome server's URL")
    ap.add_argument("--agent", required=True, help="the agent ID the policy is assigned to")
    ap.add_argument("--sensors", required=True, type=Path, help="folder with one <fact>.py per fact")
    ap.add_argument("--facts", required=True, type=Path, help="JSON file naming each fact and the events it reads")
    ap.add_argument("--state", required=True, type=Path, help="folder for what is kept between hooks")
    ap.add_argument("--unreachable", choices=("block", "allow"), default="block", help="what to do when the server cannot be reached")
    ap.add_argument("--ca-file", help="certificate authorities to trust for the server, in place of the public ones")
    ap.add_argument("--history", type=positive, default=HISTORY, help="how many earlier events a sensor can read")
    args = ap.parse_args(argv)
    sensors = load_sensors(args.sensors, args.facts, registry=SensorRegistry(args.history))
    hook = json.load(sys.stdin)
    with DomeNormsClient(args.server, args.agent, sensors, fail_mode=args.unreachable, retries=0, http_client=_http(args.server, deadline, args.ca_file)) as client:
        try:
            return check(client, args.state.expanduser(), hook)
        except DomeNormsError as exc:
            refusal = f"Vijil Dome refused to check this: {exc}"
            if _already_sent_back(hook):
                return _end_turn(refusal)
            raise Refused(refusal) from exc


def main(argv: list[str] | None = None) -> int:
    with redirect_stdout(sys.stderr):  # Claude Code reads stdout as the answer, so a sensor must not print there
        try:
            reply = answer_stdin(argv)
        except Refused as exc:
            print(exc, file=sys.stderr)
            return BLOCK
    if reply is not None:
        print(json.dumps(reply))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
