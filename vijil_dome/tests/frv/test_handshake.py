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

GOLDEN = "sha256:db88e5259ff6c545db50280b2e651538235934ec4a7e527182b688a84fdb69f0"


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
