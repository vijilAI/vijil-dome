"""How the Codex hook runner answers, and what the generated managed hooks hold."""

import io
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from vijil_dome.frv import SensorMismatch, SensorRegistry, claude_code, codex, codex_policy, load_sensors
from vijil_dome.frv.claude_code import CHECK_SECONDS
from vijil_dome.frv.models import Steer, Verdict
from vijil_dome.frv.pin import pin_sensors

DENY = Verdict("deny", decided_by=({"norm": "acme/r1"},))
UNCHECKED = Verdict("allow", degraded=True)


@pytest.fixture
def inputs(tmp_path) -> tuple[Path, Path]:
    sensors = tmp_path / "sensors"
    sensors.mkdir()
    (sensors / "pushes.py").write_text("print('loading')\ndef pushes(event):\n    print('checking')\n    return 'push' in event.args['command']\n")
    policy = tmp_path / "policy.yaml"
    policy.write_text(json.dumps({"aps": [{"name": "pushes", "target": ["tool_call"], "kind": "python"}], "norms": [{"name": "acme/secret-rule"}]}))
    pin_sensors(policy, load_sensors(sensors, policy, registry=SensorRegistry()))
    return policy, sensors


def build(tmp_path: Path, inputs: tuple[Path, Path], **changes: str) -> tuple[int, Path]:
    options = {
        "policy": str(inputs[0]), "sensors": str(inputs[1]), "server": "http://127.0.0.1:9", "agent": "codex",
        "folder": "/opt/acme-policy", "python": "/usr/bin/python3", "unreachable": "block", **changes,
    }
    out = tmp_path / "out"
    return codex_policy.main([str(out), *(f"--{name}={value}" for name, value in options.items())]), out


def hook(name: str, **fields) -> dict:
    tool = {"tool_name": "Bash", "tool_input": {"command": "ls"}, "tool_use_id": "t1"} if "Tool" in name else {}
    return {"session_id": "s1", "turn_id": "u1", "hook_event_name": name, "cwd": "/repo", **tool, **fields}


def answer(monkeypatch, capsys, event: dict, outcome: Verdict | Exception) -> tuple[int, str, str]:
    def check(*_):
        print("printed by a sensor")
        print("logged by a sensor", file=sys.stderr)
        if isinstance(outcome, Exception):
            raise outcome
        return claude_code.answer(event, outcome)

    monkeypatch.setattr(claude_code, "check", check)
    monkeypatch.setattr(claude_code, "load_sensors", lambda *_, **__: SensorRegistry())
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(event)))
    code = codex.main(["--server=http://dome", "--agent=codex", "--sensors=x", "--facts=x", "--state=x"])
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize("event", [hook("PreToolUse"), hook("PostToolUse", tool_response="hi\n"), hook("UserPromptSubmit", prompt="x"), hook("Stop", stop_hook_active=False)])
@pytest.mark.parametrize("outcome", [DENY, SensorMismatch(["pushes"])])
def test_a_block_is_exit_code_2_with_only_the_reason(monkeypatch, capsys, event, outcome):
    code, out, err = answer(monkeypatch, capsys, event, outcome)
    assert (code, out) == (2, "") and err.strip() and "sensor\n" not in err


@pytest.mark.parametrize("event", [hook("PreToolUse"), hook("PostToolUse", tool_response="hi\n"), hook("UserPromptSubmit", prompt="x"), hook("Stop", stop_hook_active=False)])
@pytest.mark.parametrize("steer", [None, Steer(""), Steer(" \n")])
def test_a_steer_without_a_message_still_blocks(monkeypatch, capsys, event, steer):
    code, out, err = answer(monkeypatch, capsys, event, Verdict("steer", steer=steer))
    assert (code, out) == (2, "") and err.strip()


@pytest.mark.parametrize("outcome", [DENY, SensorMismatch(["pushes"])])
def test_a_second_held_reply_ends_the_turn(monkeypatch, capsys, outcome):
    code, out, _ = answer(monkeypatch, capsys, hook("Stop", stop_hook_active=True), outcome)
    assert code == 0 and json.loads(out)["continue"] is False


def test_an_allowed_event_prints_nothing(monkeypatch, capsys):
    assert answer(monkeypatch, capsys, hook("PreToolUse"), Verdict("allow")) == (0, "", "")


def test_an_unchecked_event_warns_the_person(monkeypatch, capsys):
    code, out, _ = answer(monkeypatch, capsys, hook("PreToolUse"), UNCHECKED)
    assert code == 0 and "not checked" in json.loads(out)["systemMessage"]


def test_only_the_managed_hooks_run_and_none_can_be_turned_off(tmp_path, inputs):
    code, out = build(tmp_path, inputs)
    settings = tomllib.loads((out / "requirements.toml").read_text())
    assert code == 0 and settings["allow_managed_hooks_only"] is True and settings["features"]["hooks"] is True
    assert set(settings["hooks"]) == {"managed_dir", *codex_policy.HOOKS}
    assert settings["hooks"]["PreToolUse"][0]["hooks"][0]["timeout"] > CHECK_SECONDS


@pytest.mark.parametrize(("unreachable", "on_crash"), [("block", "block"), ("allow", "continue")])
def test_a_crash_does_what_an_outage_does_but_never_traps_a_turn(tmp_path, inputs, unreachable, on_crash):
    _, out = build(tmp_path, inputs, unreachable=unreachable)
    hooks = tomllib.loads((out / "requirements.toml").read_text())["hooks"]
    assert {name: hooks[name][0]["hooks"][0]["onFailure"] for name in codex_policy.HOOKS} == {
        "UserPromptSubmit": on_crash, "PreToolUse": on_crash, "PostToolUse": on_crash, "Stop": "continue"}


def test_the_command_runs_from_a_shell_without_the_sdk_installed(tmp_path, inputs):
    _, out = build(tmp_path, inputs, python=sys.executable)
    command = tomllib.loads((out / "requirements.toml").read_text())["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    command = command.replace("/opt/acme-policy", str(out / "acme-policy")).replace(" -I ", " -S -I ")
    event = json.dumps(hook("PreToolUse", tool_input={"command": "git push"}))
    done = subprocess.run(["/bin/sh", "-c", f"echo welcome; {command}"], input=event, env={"HOME": str(tmp_path)}, capture_output=True, text=True, timeout=20, check=False)
    assert done.returncode == 2 and "could not be reached" in done.stderr and "checking" not in done.stderr
    assert [f.name for f in (tmp_path / ".vijil-dome/acme-policy").iterdir()] == ["s1.db"]


def test_a_library_that_cannot_be_copied_stops_the_build(tmp_path, inputs, monkeypatch, capsys):
    unlisted = tmp_path / "site-packages" / "idna-3.10.dist-info"
    unlisted.mkdir(parents=True)
    (unlisted / "METADATA").write_text("Metadata-Version: 2.1\nName: idna\nVersion: 3.10\n")
    monkeypatch.syspath_prepend(unlisted.parent)
    code, out = build(tmp_path, inputs)
    assert code == 2 and "idna was installed without a list of its files" in capsys.readouterr().out
    assert not out.exists()


def test_the_admin_chooses_how_far_sensors_look_back(tmp_path, inputs):
    _, out = build(tmp_path, inputs, history="1000")
    hooks = tomllib.loads((out / "requirements.toml").read_text())["hooks"]
    assert all("--history 1000" in hooks[name][0]["hooks"][0]["command"] for name in codex_policy.HOOKS)


def test_a_missing_folder_counts_as_a_crash_not_a_refusal(tmp_path, inputs):
    _, out = build(tmp_path, inputs, folder="/nowhere/acme-policy")
    command = tomllib.loads((out / "requirements.toml").read_text())["hooks"]["Stop"][0]["hooks"][0]["command"]
    assert subprocess.run(["/bin/sh", "-c", command], check=False).returncode == 1


def test_nothing_of_the_policy_but_fact_names_and_their_events_ships(tmp_path, inputs):
    _, out = build(tmp_path, inputs)
    shipped = b"".join(f.read_bytes() for f in out.rglob("*") if f.is_file())
    assert b"secret-rule" not in shipped and b"domenorms" not in shipped
    assert json.loads((out / "acme-policy/policy/facts.json").read_text()) == {"aps": [{"name": "pushes", "target": ["tool_call"]}]}


@pytest.mark.parametrize("bad", [{"folder": "acme"}, {"folder": "/opt/a b"}, {"folder": "/opt/$(id)"}, {"folder": "/opt/../etc"}, {"python": "bin/python3"}, {"python": r"C:\Python\python.exe"}])
def test_paths_a_machine_could_misread_are_refused(tmp_path, inputs, bad):
    code, out = build(tmp_path, inputs, **bad)
    assert code == 2 and not out.exists()


def test_a_build_never_mixes_with_an_earlier_one(tmp_path, inputs):
    build(tmp_path, inputs)
    assert build(tmp_path, inputs)[0] == 2
