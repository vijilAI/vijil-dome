"""Build what makes a company's Codex follow a policy: a folder for each machine plus the requirements that run its checks."""

from __future__ import annotations

import argparse
import json
import re
import shlex
from pathlib import Path, PurePosixPath

from vijil_dome.frv.claude_code import HISTORY, positive
from vijil_dome.frv.hook_bundle import HOOK_SECONDS, BundleError, Target, hook_args, read_facts, write_bundle

HOOKS = ("UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop")
_ON_CRASH = {"block": "block", "allow": "continue"}
_SAFE_FOLDER = re.compile(r"/[\w./-]*\w")


def build(out: Path, policy: Path, sensors: Path, folder: str, target: Target) -> Path:
    """Write the folder and ``requirements.toml`` to ``out``, which must be new. ``folder`` is where machines will have it."""
    if not _SAFE_FOLDER.fullmatch(folder) or ".." in PurePosixPath(folder).parts:
        raise BundleError(f"{folder!r} is not an absolute macOS or Linux folder of letters, digits, dots, hyphens and underscores")
    if target.python != "python3" and not target.python.startswith("/"):
        raise BundleError(f"{target.python!r} is not a macOS or Linux path: Windows is not supported yet")
    if out.exists():
        raise BundleError(f"{out} already exists: give a new folder, so machines never get a mix of two builds")
    facts = read_facts(policy, sensors)
    files = out / PurePosixPath(folder).name
    write_bundle(files, facts, sensors, runner="codex")
    (out / "requirements.toml").write_text(requirements(folder, target))
    return files


def requirements(folder: str, target: Target) -> str:
    """The settings an admin deploys. Only managed hooks run, because a person's own hook could rewrite a command after it was checked."""
    state = f"~/.vijil-dome/{PurePosixPath(folder).name}"
    check = shlex.join([target.python, *hook_args(target, root=folder, state=state)])
    command = f"test -r {folder}/runtime/run.py || exit 1; {check}"  # Python exits with 2 for a missing file, which Codex takes for a refusal
    lines = ["allow_managed_hooks_only = true", "", "[features]", "hooks = true", "", "[hooks]", f"managed_dir = {_toml(folder)}"]
    for name in HOOKS:
        lines += ["", f"[[hooks.{name}]]", f"[[hooks.{name}.hooks]]", 'type = "command"', f"command = {_toml(command)}", f"timeout = {HOOK_SECONDS}", f"onFailure = {_toml(_on_crash(name, target))}"]
    return "\n".join(lines) + "\n"


def _on_crash(name: str, target: Target) -> str:
    return "continue" if name == "Stop" else _ON_CRASH[target.unreachable]  # Codex would send the model back forever


def _toml(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vijil_dome.frv.codex_policy", description="Build the managed hooks that enforce a published policy in Codex.")
    ap.add_argument("out", type=Path, help="a new folder for the result")
    ap.add_argument("--policy", required=True, type=Path, help="the published policy.yaml, with sensor digests")
    ap.add_argument("--sensors", required=True, type=Path, help="folder with one <fact>.py per fact; the files are run")
    ap.add_argument("--server", required=True, help="the Dome server's URL, as laptops reach it")
    ap.add_argument("--agent", required=True, help="the agent ID the policy is assigned to")
    ap.add_argument("--folder", required=True, help="where IT puts the files on each machine, such as /opt/acme-policy; only administrators may be able to change it")
    ap.add_argument("--python", required=True, help="Python 3.11 or later on laptops: an absolute path only administrators can change, or python3 to take the first one on each person's PATH, which they can replace")
    ap.add_argument("--ca-file", help="absolute path on laptops of the certificate authorities to trust for the server, if it does not use a public one")
    ap.add_argument("--unreachable", choices=("block", "allow"), required=True, help="what Codex does when the server cannot be reached")
    ap.add_argument("--history", type=positive, default=HISTORY, help="how many earlier events of a session a sensor can read; raise it if one must look back further")
    args = ap.parse_args(argv)
    try:
        files = build(args.out, args.policy, args.sensors, args.folder, Target(args.server, args.agent, args.unreachable, args.python, args.ca_file, args.history))
    except BundleError as exc:
        print(exc)
        return 2
    print(f"copy {files} to {args.folder} on each machine\nsettings for the admin: {args.out / 'requirements.toml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
