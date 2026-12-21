from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from vijil_dome.frv import DomeNormsClient, Handshake, SensorMismatch, SensorRegistry, fingerprint
from vijil_dome.frv.fingerprint import fingerprint_or_none
from vijil_dome.tests.frv.test_sdk_unit import BASE, FakeServer, client

DIGEST = "sha256:" + "ab" * 32


def is_pay(event):  # noqa: ANN001, ANN201
    return event.tool == "pay"


SENSOR = """
import re
LIMIT = 100

def helper(x):
    \"\"\"doc\"\"\"
    return x > LIMIT  # a comment

def deco(f):
    return f

@deco
def is_big(event):
    return helper(event.amount) and re.match("a", "a") is not None
"""

GOLDEN = "sha256:d65eea50aa7237543883ca6405466febe7578ea09c46cc806a10aecef7643cf1"


def fingerprint_of(tmp_path: Path, source: str, name: str = "is_big") -> str:
    path = tmp_path / f"sensor_{abs(hash(source))}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return fingerprint(getattr(module, name))


def test_the_fingerprint_is_the_same_on_every_python_version(tmp_path: Path) -> None:
    assert fingerprint_of(tmp_path, SENSOR) == GOLDEN


@pytest.mark.parametrize("edit", [
    lambda s: s.replace("  # a comment", "  # another"),
    lambda s: s.replace('"doc"', '"other doc"'),
    lambda s: s.replace("def is_big(event):", "def is_big( event ):"),
    lambda s: s.replace("@deco\n", ""),
    lambda s: s.replace("event.amount", "(event.amount)"),
    lambda s: s.replace('"a", "a"', "'a', 'a'"),
])
def test_formatting_comments_docstrings_and_decorators_do_not_change_it(tmp_path: Path, edit: Callable[[str], str]) -> None:
    assert fingerprint_of(tmp_path, edit(SENSOR)) == GOLDEN


@pytest.mark.parametrize("edit", [
    lambda s: s.replace("LIMIT = 100", "LIMIT = 101"),
    lambda s: s.replace("x > LIMIT", "x >= LIMIT"),
    lambda s: s.replace("is not None", "is None"),
    lambda s: s.replace("import re", "import re as other"),
])
def test_a_change_to_the_body_a_helper_or_a_constant_changes_it(tmp_path: Path, edit: Callable[[str], str]) -> None:
    assert fingerprint_of(tmp_path, edit(SENSOR)) != GOLDEN


def test_the_function_a_wrapper_closes_over_is_part_of_the_fingerprint(tmp_path: Path) -> None:
    wrapped = """
import functools

def adapt(fact):
    @functools.wraps(fact)
    def sense(event):
        return fact({"kind": event})
    return sense

def fact(envelope):
    return envelope["kind"] == "pay"

is_big = adapt(fact)
"""
    assert fingerprint_of(tmp_path, wrapped) != fingerprint_of(tmp_path, wrapped.replace('== "pay"', '== "refund"'))
    assert fingerprint_of(tmp_path, wrapped) != fingerprint_of(tmp_path, wrapped.replace('{"kind": event}', '{"kind": event.kind}'))


CLASSY = """
LIMIT = 100

class Base:
    def over(self, x):
        return x > LIMIT

class Rule(Base):
    def holds(self, x):
        return self.over(x)

def is_big(event):
    return Rule().holds(event.amount)
"""


@pytest.mark.parametrize("edit", [
    lambda s: s.replace("LIMIT = 100", "LIMIT = 101"),
    lambda s: s.replace("x > LIMIT", "x >= LIMIT"),
])
def test_what_a_class_and_its_base_use_is_part_of_the_fingerprint(tmp_path: Path, edit: Callable[[str], str]) -> None:
    assert fingerprint_of(tmp_path, CLASSY) != fingerprint_of(tmp_path, edit(CLASSY))


def test_a_default_bound_from_a_constant_is_part_of_the_fingerprint(tmp_path: Path) -> None:
    defaulted = "LIMIT = 100\n\ndef is_big(event, limit=LIMIT):\n    return event.amount > limit\n"
    assert fingerprint_of(tmp_path, defaulted) != fingerprint_of(tmp_path, defaulted.replace("= 100", "= 101"))


def test_a_helper_defined_below_a_registered_sensor_is_part_of_the_fingerprint(tmp_path: Path) -> None:
    def registered(helper_body: str) -> str:
        module = tmp_path / "late.py"
        module.write_text(
            "from vijil_dome.frv import SensorRegistry\nsensors = SensorRegistry()\n\n"
            "@sensors.sensor('big', on='tool_call')\ndef big(event):\n    return helper(event)\n\n"
            f"def helper(event):\n    return {helper_body}\n"
        )
        spec = importlib.util.spec_from_file_location("late", module)
        assert spec and spec.loader
        loaded = importlib.util.module_from_spec(spec)
        sys.modules["late"] = loaded
        spec.loader.exec_module(loaded)
        return loaded.sensors.fingerprints["big"]  # type: ignore[no-any-return]

    assert registered("event.amount > 1") != registered("event.amount > 2")


def test_the_order_of_a_dict_a_sensor_iterates_is_part_of_the_fingerprint(tmp_path: Path) -> None:
    source = "CHOICES = {'a': 1, 'b': 2}\n\ndef is_big(event):\n    return next(iter(CHOICES))\n"
    assert fingerprint_of(tmp_path, source) != fingerprint_of(tmp_path, source.replace("{'a': 1, 'b': 2}", "{'b': 2, 'a': 1}"))


def test_a_project_module_a_sensor_calls_into_is_part_of_the_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def digest(helper: str, name: str) -> str:
        (tmp_path / f"{name}.py").write_text(f"LIMIT = 1\n\ndef is_pay(event):\n    return {helper}\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        return fingerprint_of(tmp_path, f"import {name}\n\ndef is_big(event):\n    return {name}.is_pay(event)\n")

    assert digest("event.tool == 'pay'", "rules_one") != digest("event.tool == 'refund'", "rules_two")
    assert digest("event.tool == 'pay'", "rules_three") == digest("event.tool == 'pay'", "rules_three")


def test_a_closure_variable_named_like_a_builtin_is_part_of_the_fingerprint(tmp_path: Path) -> None:
    source = "def make(filter):\n    def is_big(event):\n        return filter(event)\n    return is_big\n\ndef filter(event):\n    return event.x > 1\n\nis_big = make(filter)\n"
    assert fingerprint_of(tmp_path, source) != fingerprint_of(tmp_path, source.replace("> 1", "> 2"))


def test_a_different_library_callable_under_the_same_name_changes_the_fingerprint(tmp_path: Path) -> None:
    source = "from math import floor as convert\n\ndef is_big(event):\n    return convert(event.x) > 1\n"
    assert fingerprint_of(tmp_path, source) != fingerprint_of(tmp_path, source.replace("floor", "ceil"))


def test_a_dataclass_a_sensor_uses_is_fingerprinted(tmp_path: Path) -> None:
    source = ("from dataclasses import dataclass\n\n@dataclass\nclass Limit:\n    amount: int = 100\n\n"
              "def is_big(event):\n    return event.amount > Limit().amount\n")
    assert fingerprint_of(tmp_path, source) != fingerprint_of(tmp_path, source.replace("= 100", "= 101"))


def test_sensor_files_with_the_same_ap_name_in_two_folders_keep_their_own_fingerprints(tmp_path: Path) -> None:
    from vijil_dome.frv import load_sensors

    folders = {}
    for name, amount in (("one", 1), ("two", 2)):
        folders[name] = tmp_path / name
        folders[name].mkdir()
        (folders[name] / "big.py").write_text(f"class Rule:\n    def holds(self, event):\n        return event.amount > {amount}\n\ndef big(event):\n    return Rule().holds(event)\n")
    one, two = (load_sensors(folders[n]).fingerprints for n in ("one", "two"))
    again = load_sensors(folders["one"]).fingerprints
    assert one["big"] != two["big"] and again == one


def test_a_module_reached_through_another_module_is_part_of_the_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def digest(body: str, name: str) -> str:
        (tmp_path / f"{name}_helpers.py").write_text(f"def is_pay(event):\n    return {body}\n")
        (tmp_path / f"{name}.py").write_text(f"import {name}_helpers as helpers\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        return fingerprint_of(tmp_path, f"import {name}\n\ndef is_big(event):\n    return {name}.helpers.is_pay(event)\n")

    assert digest("event.tool == 'pay'", "outer_a") != digest("event.tool == 'refund'", "outer_b")


@pytest.mark.parametrize(("source", "old", "new"), [
    ("class Rule:\n    def holds(self, e):\n        return e.n > 1\n\nRULE = Rule()\n\ndef is_big(event):\n    return RULE.holds(event)\n", "> 1", "> 2"),
    ("class Rule:\n    def __init__(self):\n        self.limit = 1\n\nRULE = Rule()\n\ndef is_big(event):\n    return event.n > RULE.limit\n", "= 1", "= 2"),
    ("import re\nPATTERN = re.compile('a+')\n\ndef is_big(event):\n    return PATTERN.search(event.text)\n", "a+", "b+"),
    ("import re\nPATTERN = re.compile(b'a+')\n\ndef is_big(event):\n    return PATTERN.search(event.data)\n", "a+", "b+"),
    ("def one(e):\n    return e.n > 1\n\nTABLE = {'big': one}\n\ndef is_big(event):\n    return TABLE['big'](event)\n", "> 1", "> 2"),
])
def test_values_a_sensor_uses_are_part_of_the_fingerprint(tmp_path: Path, source: str, old: str, new: str) -> None:
    assert fingerprint_of(tmp_path, source) != fingerprint_of(tmp_path, source.replace(old, new))


def test_identical_sensor_files_loaded_twice_have_the_same_fingerprint(tmp_path: Path) -> None:
    from vijil_dome.frv import load_sensors

    source = "class Rule:\n    limit = 1\n\nRULE = Rule()\n\ndef big(event):\n    return event.n > RULE.limit\n"
    digests = []
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "big.py").write_text(source)
        digests.append(load_sensors(tmp_path / name).fingerprints["big"])
    assert digests[0] == digests[1]


def test_a_recursive_helper_does_not_loop(tmp_path: Path) -> None:
    recursive = "def helper(n):\n    return n if n < 1 else helper(n - 1)\n\ndef is_big(event):\n    return helper(event.n)\n"
    assert fingerprint_of(tmp_path, recursive).startswith("sha256:")


def test_lambdas_are_fingerprinted_by_their_own_code(tmp_path: Path) -> None:
    two_on_a_line = "pair = (lambda e: e.tool == 'pay', lambda e: e.tool == 'refund')\nis_big = pair[%d]\n"
    first, second = (fingerprint_of(tmp_path, two_on_a_line % i) for i in (0, 1))
    assert first != second and first == fingerprint_of(tmp_path, "pair = (lambda e: e.tool=='pay', lambda e: e.tool == 'x')\nis_big = pair[0]\n")


def test_code_with_no_source_has_no_fingerprint_unless_declared() -> None:
    sensors = SensorRegistry()
    sensors.add("a", eval("lambda e: True"))
    sensors.add("b", eval("lambda e: True"), fingerprint=DIGEST)
    assert fingerprint_or_none(len) is None and sensors.fingerprints == {"b": DIGEST}


def test_the_start_sends_each_sensors_fingerprint() -> None:
    sensors = SensorRegistry()
    sensors.sensor("is_pay", on="tool_call")(is_pay)
    srv = FakeServer()
    http = httpx.Client(base_url=BASE, transport=httpx.MockTransport(srv))
    DomeNormsClient(BASE, "a1", sensors, http_client=http, backoff=0).start_session("s1")
    assert srv.calls[0][2] == {"aps": ["is_pay"], "fingerprints": {"is_pay": fingerprint(is_pay)}}


def test_the_session_keeps_what_the_server_checked() -> None:
    srv = FakeServer()
    srv.script = [httpx.Response(201, json={"step": 0, "aps_required": ["big", "is_pay"], "verified_aps": ["is_pay"], "unused_aps": ["typo"]})]
    session = client(srv).start_session("s1")
    assert session.handshake == Handshake(("big", "is_pay"), ("is_pay",), ("typo",))
    assert session.handshake.unchecked == ("big",)


def test_a_sensor_the_policy_does_not_know_stops_the_start() -> None:
    srv = FakeServer()
    srv.script = [httpx.Response(422, json={"error": {"code": "sensor_mismatch", "message": "x", "mismatched": ["pay"]}})]
    with pytest.raises(SensorMismatch) as exc:
        client(srv).start_session("s1")
    assert exc.value.aps == ["pay"]


def test_a_rejected_handshake_is_not_softened_by_fail_mode_allow() -> None:
    srv = FakeServer()
    srv.script = [httpx.Response(422, json={"error": {"code": "sensor_mismatch", "message": "x", "mismatched": ["pay"]}})]
    with pytest.raises(SensorMismatch):
        client(srv, fail_mode="allow").start_session("s1")
