"""The generated Claude Code plugin: what it holds, what it must never hold, and that it runs without the SDK installed."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from vijil_dome.frv import SensorRegistry, claude_plugin, hook_bundle, load_sensors
from vijil_dome.frv.claude_code import CHECK_SECONDS
from vijil_dome.frv.models import EVENT_KINDS
from vijil_dome.frv.pin import pin_sensors

SECRET_RULE = "G (pushes -> X tested)"


@pytest.fixture
def inputs(tmp_path) -> tuple[Path, Path]:
    sensors = tmp_path / "sensors"
    sensors.mkdir()
    (sensors / "pushes.py").write_text("def pushes(event):\n    return 'push' in event.args['command']\n")
    (sensors / "unused.py").write_text("def unused(event):\n    return True\n")
    policy = tmp_path / "policy.yaml"
    fact = {"name": "pushes", "target": ["tool_call"], "kind": "python", "on_error": "true", "description": "internal-note"}
    policy.write_text(json.dumps({"aps": [fact], "norms": [{"name": "acme/secret-rule", "formula": SECRET_RULE}]}))
    pin_sensors(policy, load_sensors(sensors, policy, registry=SensorRegistry()))
    return policy, sensors


def run(tmp_path: Path, inputs: tuple[Path, Path], **changes: str) -> tuple[int, Path]:
    options = {
        "policy": str(inputs[0]), "sensors": str(inputs[1]), "server": "http://127.0.0.1:9", "agent": "claude-code", "source": "acme/tools",
        "company": "Acme", "name": "acme-policy", "marketplace": "acme-tools", "version": "1.0.0", "display-name": "Acme policy",
        "description": "Checks pushes.", "unreachable": "block", "python": "/usr/bin/python3", **changes,
    }
    out = tmp_path / "out"
    return claude_plugin.main([str(out), *(f"--{name}={value}" for name, value in options.items())]), out


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def test_the_settings_require_the_plugin_the_marketplace_lists(tmp_path, inputs):
    code, out = run(tmp_path, inputs)
    settings, market = read(out / "rollout/managed-settings.json"), read(out / ".claude-plugin/marketplace.json")
    entry = market["plugins"][0]
    assert code == 0
    assert settings["enabledPlugins"] == {f"{entry['name']}@{market['name']}": True}
    assert settings["extraKnownMarketplaces"]["acme-tools"] == {"source": {"source": "github", "repo": "acme/tools"}, "autoUpdate": True}
    assert read(out / entry["source"] / ".claude-plugin/plugin.json")["displayName"] == "Acme policy"


def test_nothing_of_the_policy_but_fact_names_and_their_events_ships(tmp_path, inputs):
    _, out = run(tmp_path, inputs)
    plugin = out / "plugins/acme-policy"
    assert read(plugin / "policy/facts.json") == {"aps": [{"name": "pushes", "target": ["tool_call"]}]}
    assert [f.name for f in (plugin / "policy/sensors").iterdir()] == ["pushes.py"]
    shipped = b"".join(f.read_bytes() for f in out.rglob("*") if f.is_file())
    assert not any(secret in shipped for secret in (SECRET_RULE.encode(), b"secret-rule", b"internal-note", b"domenorms"))


def test_the_plugin_ships_only_the_runners_part_of_the_sdk(tmp_path, inputs):
    _, out = run(tmp_path, inputs)
    package = out / "plugins/acme-policy/runtime/lib/vijil_dome"
    assert {f.stem for f in package.rglob("*.py")} == set(hook_bundle._RUNNER_MODULES)


def test_the_plugin_runs_without_the_sdk_installed(tmp_path, inputs):
    _, out = run(tmp_path, inputs)
    plugin = out / "plugins/acme-policy"
    hook = read(plugin / "hooks/hooks.json")["hooks"]["PreToolUse"][0]["hooks"][0]
    args = [a.replace("${CLAUDE_PLUGIN_ROOT}", str(plugin)).replace("${CLAUDE_PLUGIN_DATA}", str(tmp_path / "data")) for a in hook["args"]]
    event = {"session_id": "s", "hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "git push"}}
    done = subprocess.run([sys.executable, "-S", *args], input=json.dumps(event), capture_output=True, text=True, timeout=20, check=False)
    assert json.loads(done.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny", done.stderr


def test_every_hook_starts_the_admins_python_and_has_time_to_finish(tmp_path, inputs):
    _, out = run(tmp_path, inputs)
    hooks = [entry["hooks"][0] for entries in read(out / "plugins/acme-policy/hooks/hooks.json")["hooks"].values() for entry in entries]
    assert {hook["command"] for hook in hooks} == {"/usr/bin/python3"}
    assert min(hook["timeout"] for hook in hooks) > CHECK_SECONDS


def test_a_claude_code_that_ignores_crashed_checks_is_refused(tmp_path, inputs):
    _, out = run(tmp_path, inputs)
    assert read(out / "rollout/managed-settings.json")["requiredMinimumVersion"] == "2.1.295"


def test_a_persons_own_hook_cannot_rewrite_an_approved_command(tmp_path, inputs):
    _, out = run(tmp_path, inputs)
    assert read(out / "rollout/managed-settings.json")["allowManagedHooksOnly"] is True


def test_the_admin_chooses_how_far_sensors_look_back(tmp_path, inputs):
    _, out = run(tmp_path, inputs, history="1000")
    args = read(out / "plugins/acme-policy/hooks/hooks.json")["hooks"]["Stop"][0]["hooks"][0]["args"]
    assert args[args.index("--history") + 1] == "1000"


def test_a_python_that_depends_on_the_folder_is_refused(tmp_path, inputs):
    assert run(tmp_path, inputs, python="bin/python3")[0] == 2


def test_a_private_certificate_authority_reaches_the_runner(tmp_path, inputs):
    _, out = run(tmp_path, inputs, **{"ca-file": "/etc/acme/ca.pem"})
    args = read(out / "plugins/acme-policy/hooks/hooks.json")["hooks"]["Stop"][0]["hooks"][0]["args"]
    assert args[args.index("--ca-file") + 1] == "/etc/acme/ca.pem"


@pytest.mark.parametrize(
    ("source", "problem"),
    [
        ("async def pushes(event):\n    return True\n", "async"),
        ("import yaml\ndef pushes(event):\n    return True\n", "yaml"),
        ("def pushes(event):\n    from httpx import get\n    return True\n", "httpx"),
    ],
)
def test_a_sensor_that_laptops_cannot_run_is_refused(tmp_path, inputs, capsys, source, problem):
    policy, sensors = inputs
    (sensors / "pushes.py").write_text(source)
    pin_sensors(policy, load_sensors(sensors, policy, registry=SensorRegistry()))
    code, out = run(tmp_path, inputs)
    assert code == 2 and problem in capsys.readouterr().out and not out.exists()


def test_an_old_python_is_named_as_the_problem(tmp_path, inputs):
    _, out = run(tmp_path, inputs)
    script = f"import runpy, sys; sys.version_info = (3, 10); runpy.run_path({str(out / 'plugins/acme-policy/runtime/run.py')!r})"
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20, check=False)
    assert done.returncode == 1 and "3.11 or later" in done.stderr


@pytest.mark.parametrize(("unreachable", "on_failure"), [("block", "block"), ("allow", "continue")])
def test_a_crashed_hook_does_what_an_unreachable_server_does(tmp_path, inputs, unreachable, on_failure):
    _, out = run(tmp_path, inputs, unreachable=unreachable)
    hooks = read(out / "plugins/acme-policy/hooks/hooks.json")["hooks"]
    assert {group["hooks"][0]["onFailure"] for groups in hooks.values() for group in groups} == {on_failure}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("https://git.acme.test/tools.git", {"source": "git", "url": "https://git.acme.test/tools.git"}),
        ("git@git.acme.test:tools.git", {"source": "git", "url": "git@git.acme.test:tools.git"}),
        ("/opt/acme", {"source": "directory", "path": "/opt/acme"}),
    ],
)
def test_the_marketplace_can_come_from_a_git_host_or_a_folder(tmp_path, inputs, source, expected):
    _, out = run(tmp_path, inputs, source=source)
    assert read(out / "rollout/managed-settings.json")["extraKnownMarketplaces"]["acme-tools"]["source"] == expected


def test_a_released_version_is_not_rebuilt_but_a_new_one_replaces_it(tmp_path, inputs):
    run(tmp_path, inputs)
    assert run(tmp_path, inputs, description="Changed.")[0] == 2
    code, out = run(tmp_path, inputs, version="1.1.0")
    assert (code, read(out / "plugins/acme-policy/.claude-plugin/plugin.json")["version"]) == (0, "1.1.0")


def test_a_second_plugin_joins_the_first(tmp_path, inputs):
    run(tmp_path, inputs)
    _, out = run(tmp_path, inputs, name="acme-data")
    run(tmp_path, inputs, name="acme-data", version="1.1.0")
    market, settings = read(out / ".claude-plugin/marketplace.json"), read(out / "rollout/managed-settings.json")
    assert [plugin["name"] for plugin in market["plugins"]] == ["acme-policy", "acme-data"]
    assert settings["enabledPlugins"] == {"acme-policy@acme-tools": True, "acme-data@acme-tools": True}


def test_another_marketplaces_folder_is_left_alone(tmp_path, inputs, capsys):
    _, out = run(tmp_path, inputs)
    before = {f: f.read_bytes() for f in out.rglob("*") if f.is_file()}
    assert run(tmp_path, inputs, marketplace="acme-other", version="1.1.0")[0] == 2
    assert "acme-tools" in capsys.readouterr().out
    assert before == {f: f.read_bytes() for f in out.rglob("*") if f.is_file()}


def test_a_build_that_failed_can_be_repeated(tmp_path, inputs, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(hook_bundle, "_copy_library", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            run(tmp_path, inputs)
    assert run(tmp_path, inputs)[0] == 0


def test_a_policy_published_without_digests_is_named_as_the_problem(tmp_path, inputs, capsys):
    policy = read(inputs[0])
    del policy["aps"][0]["sensor_digest"]
    inputs[0].write_text(json.dumps(policy))
    code, out = run(tmp_path, inputs)
    assert code != 0 and not out.exists()
    assert "no sensor digest for pushes" in capsys.readouterr().out


def test_a_fact_without_a_python_sensor_is_named_as_the_problem(tmp_path, inputs, capsys):
    policy = read(inputs[0])
    policy["aps"].append({"name": "needle", "kind": "match", "target": ["user_input"], "evaluator": "regex"})
    inputs[0].write_text(json.dumps(policy))
    code, out = run(tmp_path, inputs)
    said = capsys.readouterr().out
    assert code == 2 and "needle cannot be checked on laptops" in said and "pushes" not in said and not out.exists()


def test_a_fact_without_a_target_reads_every_event(tmp_path, inputs):
    policy = read(inputs[0])
    del policy["aps"][0]["target"]
    inputs[0].write_text(json.dumps(policy))
    pin_sensors(inputs[0], load_sensors(inputs[1], inputs[0], registry=SensorRegistry()))
    code, out = run(tmp_path, inputs)
    assert code == 0
    assert read(out / "plugins/acme-policy/policy/facts.json")["aps"][0]["target"] == list(EVENT_KINDS)


def test_a_fact_no_hook_can_read_is_named_as_the_problem(tmp_path, inputs, capsys):
    policy = read(inputs[0])
    policy["aps"][0]["target"] = ["llm_output"]
    inputs[0].write_text(json.dumps(policy))
    code, out = run(tmp_path, inputs)
    assert code == 2 and "pushes would never be checked" in capsys.readouterr().out and not out.exists()


def test_sensors_the_server_would_refuse_are_not_shipped(tmp_path, inputs, capsys):
    (inputs[1] / "pushes.py").write_text("def pushes(event):\n    return False\n")
    code, out = run(tmp_path, inputs)
    assert code == 2 and "pushes" in capsys.readouterr().out and not out.exists()


@pytest.mark.parametrize("bad", [{"name": "Acme Policy"}, {"name": "claude-policy"}, {"marketplace": "anthropic-acme"}, {"version": "1"}])
def test_labels_claude_code_would_refuse_are_reported(tmp_path, inputs, bad):
    assert run(tmp_path, inputs, **bad)[0] == 2
