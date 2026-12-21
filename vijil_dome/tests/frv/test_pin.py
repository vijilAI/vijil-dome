from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from vijil_dome.frv import SensorRegistry
from vijil_dome.frv.pin import PinError, main, pin_sensors

SENSOR = "def pay(event):\n    return event.tool == 'pay'\n"
POLICY = {"aps": [{"name": "pay", "kind": "python", "target": ["tool_call"], "role": "action"},
                  {"name": "needle", "kind": "match", "target": ["user_input"], "role": "context", "select": "payload", "evaluator": "regex"}]}


def project(tmp_path: Path, policy_name: str = "policy.yaml", sensor: str = SENSOR) -> tuple[Path, Path]:
    sensors = tmp_path / "sensors"
    sensors.mkdir(exist_ok=True)
    (sensors / "pay.py").write_text(sensor)
    policy = tmp_path / policy_name
    policy.write_text(json.dumps(POLICY, indent=2) if policy_name.endswith(".json") else yaml.safe_dump(POLICY, sort_keys=False))
    return policy, sensors


def digests(policy: Path) -> dict[str, str | None]:
    return {ap["name"]: ap.get("sensor_digest") for ap in yaml.safe_load(policy.read_text())["aps"]}


@pytest.mark.parametrize("name", ["policy.yaml", "policy.json"])
def test_pinning_writes_the_digest_of_each_python_ap_only(tmp_path: Path, name: str) -> None:
    policy, sensors = project(tmp_path, name)
    assert main([str(policy), str(sensors)]) == 0
    written = digests(policy)
    assert written["pay"].startswith("sha256:") and written["needle"] is None


def test_check_fails_until_the_policy_is_pinned_and_after_a_sensor_changes(tmp_path: Path) -> None:
    policy, sensors = project(tmp_path)
    assert main([str(policy), str(sensors), "--check"]) == 1 and digests(policy)["pay"] is None
    main([str(policy), str(sensors)])
    assert main([str(policy), str(sensors), "--check"]) == 0
    (sensors / "pay.py").write_text(SENSOR.replace("'pay'", "'refund'"))
    assert main([str(policy), str(sensors), "--check"]) == 1


def test_pinning_again_changes_nothing(tmp_path: Path) -> None:
    policy, sensors = project(tmp_path)
    main([str(policy), str(sensors)])
    before = policy.read_text()
    assert main([str(policy), str(sensors)]) == 0 and policy.read_text() == before


def test_a_python_ap_with_no_sensor_is_refused(tmp_path: Path) -> None:
    policy, _ = project(tmp_path)
    with pytest.raises(PinError, match="pay"):
        pin_sensors(policy, SensorRegistry())


def test_a_sensor_with_no_fingerprint_is_refused_unless_declared(tmp_path: Path) -> None:
    policy, _ = project(tmp_path)
    sensors = SensorRegistry()
    sensors.add("pay", eval("lambda e: True"))
    with pytest.raises(PinError):
        pin_sensors(policy, sensors)
    declared = SensorRegistry()
    declared.add("pay", eval("lambda e: True"), fingerprint="sha256:" + "ab" * 32)
    assert pin_sensors(policy, declared).digests == {"pay": "sha256:" + "ab" * 32}


def test_classes_in_sensor_files_are_fingerprinted_by_the_cli(tmp_path: Path) -> None:
    sensor = "class Rule:\n    def holds(self, event):\n        return event.tool == 'pay'\n\ndef pay(event):\n    return Rule().holds(event)\n"
    policy, sensors = project(tmp_path, sensor=sensor)
    main([str(policy), str(sensors)])
    (sensors / "pay.py").write_text(sensor.replace("'pay'", "'refund'"))
    assert main([str(policy), str(sensors), "--check"]) == 1
