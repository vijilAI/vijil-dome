"""Codex hooks: the checks of Claude Code's hooks, answered the way Codex obeys most reliably."""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout

from vijil_dome.frv.claude_code import BLOCK, Hook, Refused, answer_stdin


def _why_blocked(reply: Hook) -> str | None:
    output = reply.get("hookSpecificOutput", {})
    if reply.get("decision") != "block" and output.get("permissionDecision") != "deny":
        return None
    reason = reply.get("reason") or output.get("permissionDecisionReason") or ""
    return reason if reason.strip() else "Blocked by policy."  # Codex ignores exit code 2 without a reason


def main(argv: list[str] | None = None) -> int:
    """Block with exit code 2: Codex lets a call through if the person's shell prints anything before a JSON answer."""
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):  # the model reads what is printed
        try:
            reply = answer_stdin(argv)
        except Refused as exc:
            reply = {"decision": "block", "reason": str(exc)}
    reason = _why_blocked(reply or {})
    if reason:
        print(reason, file=sys.stderr)
        return BLOCK
    if reply:
        print(json.dumps(reply))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
