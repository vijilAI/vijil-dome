"""An evaluator that cannot judge a value must go through the control's on_error."""

from __future__ import annotations

import asyncio
import inspect

import pytest

from vijil_dome.controls.engine import ControlEngine
from vijil_dome.controls.evaluators.base import EvaluatorResult
from vijil_dome.controls.models import Control, Step


class _Stub:
    """Returns the outcome named in its config."""

    async def evaluate(self, value, config):
        outcome = config["outcome"]
        if outcome == "raises":
            raise RuntimeError("boom")
        if outcome in ("error", "schema_error"):
            return EvaluatorResult(matched=False, message="bad", metadata={outcome: "bad"})
        return EvaluatorResult(matched=outcome == "true")


def _leaf(outcome: str) -> dict:
    return {"selector": "input", "evaluator": {"name": "stub", "config": {"outcome": outcome}}}


async def _run(condition: dict, on_error: str = "fail_closed", decision: str = "deny"):
    control = Control.model_validate({
        "name": "c",
        "condition": condition,
        "action": {"decision": decision, "on_error": on_error},
    })
    engine = ControlEngine([control])
    engine._evaluator_cache["stub"] = _Stub()
    return await engine.evaluate(Step(type="tool", name="t", input="x"))


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["error", "schema_error", "raises"])
@pytest.mark.parametrize("decision", ["deny", "steer"])
async def test_fail_closed_applies_to_errored_leaf(outcome, decision):
    result = await _run(_leaf(outcome), decision=decision)
    assert result.matches[0].triggered
    assert result.matches[0].error
    if decision == "deny":
        assert result.action == "deny"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["error", "schema_error", "raises"])
async def test_fail_open_passes_errored_leaf(outcome):
    result = await _run(_leaf(outcome), on_error="fail_open")
    assert result.action == "allow"
    assert result.matches[0].error


@pytest.mark.asyncio
@pytest.mark.parametrize("early_exit", [False, True])
@pytest.mark.parametrize("failure", ["error", "raises"])
@pytest.mark.parametrize(
    "operator,sibling,on_error,expected",
    [
        # The sibling settles the result, so the error cannot change it.
        ("or", "true", "fail_open", "deny"),
        ("and", "false", "fail_closed", "allow"),
        # The errored leaf would decide, so on_error applies.
        ("or", "false", "fail_closed", "deny"),
        ("or", "false", "fail_open", "allow"),
        ("and", "true", "fail_closed", "deny"),
        ("and", "true", "fail_open", "allow"),
    ],
)
async def test_composite(operator, sibling, on_error, expected, failure, early_exit):
    for children in ([_leaf(failure), _leaf(sibling)], [_leaf(sibling), _leaf(failure)]):
        result = await _run({operator: children, "early_exit": early_exit}, on_error=on_error)
        assert result.action == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("on_error,expected", [("fail_closed", "deny"), ("fail_open", "allow")])
async def test_not_does_not_invert_an_error(on_error, expected):
    result = await _run({"not": _leaf("error")}, on_error=on_error)
    assert result.action == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    [{"amount": "99999"}, {"amount": None}, {"recipient": "x"}],
    ids=["wrong-type", "null", "missing-key"],
)
async def test_cel_runtime_error_fails_closed(value):
    pytest.importorskip("celpy")
    control = Control.model_validate({
        "name": "limit",
        "condition": {
            "selector": "input",
            "evaluator": {"name": "cel", "config": {"expression": "amount > 1000"}},
        },
        "action": {"decision": "deny"},
    })
    result = await ControlEngine([control]).evaluate(Step(type="tool", name="t", input=value))
    assert result.action == "deny"
    assert result.matches[0].error


def _amount_control(on_error: str = "fail_closed", **extra) -> Control:
    amount = {"selector": "input.amount", "evaluator": {"name": "regex", "config": {"pattern": "^9"}}}
    return Control.model_validate({
        "name": "limit",
        "condition": amount,
        "action": {"decision": "deny", "on_error": on_error},
        **extra,
    })


@pytest.mark.asyncio
@pytest.mark.parametrize("on_error,expected", [("fail_closed", "deny"), ("fail_open", "allow")])
@pytest.mark.parametrize("value", [{}, {"Amount": 9}, "amount=9"], ids=["empty", "renamed", "string"])
async def test_missing_selector_path_applies_on_error(value, on_error, expected):
    engine = ControlEngine([_amount_control(on_error)])
    result = await engine.evaluate(Step(type="tool", name="t", input=value))
    assert result.action == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("selector,stage,step", [
    ("input", "post", Step(type="llm", name="m", output="hi")),
    ("input.amount", "post", Step(type="llm", name="m", output="hi")),
    ("output", "pre", Step(type="llm", name="m", input="hi")),
    ("output.amount", "pre", Step(type="llm", name="m", input="hi")),
])
async def test_side_the_stage_does_not_carry_is_not_judged(selector, stage, step):
    control = _amount_control()
    control.condition.selector = selector
    # The evaluator would match None, so only skipping it can allow.
    control.condition.evaluator.config["pattern"] = "^$"
    result = await ControlEngine([control]).evaluate(step, stage=stage)
    assert result.action == "allow"
    assert result.matches[0].error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("selector,stage,step", [
    ("input.amount", "pre", Step(type="tool", name="t", input=None)),
    ("output.amount", "post", Step(type="tool", name="t", input={}, output=None)),
])
async def test_null_on_the_stage_being_checked_applies_on_error(selector, stage, step):
    control = _amount_control()
    control.condition.selector = selector
    result = await ControlEngine([control]).evaluate(step, stage=stage)
    assert result.action == "deny"
    assert "did not resolve" in result.matches[0].error


@pytest.mark.asyncio
async def test_input_is_still_judged_after_the_call_when_the_step_has_it():
    step = Step(type="tool", name="t", input={"amount": 9}, output="done")
    result = await ControlEngine([_amount_control()]).evaluate(step, stage="post")
    assert result.action == "deny"


@pytest.mark.asyncio
async def test_cancel_on_deny_leaves_no_unawaited_coroutine():
    started = asyncio.Event()

    class _HangOrDeny:
        async def evaluate(self, value, config):
            if config["outcome"] == "hang":
                started.set()
                await asyncio.sleep(60)
            await started.wait()
            return EvaluatorResult(matched=True)

    def control(name, condition):
        return Control.model_validate(
            {"name": name, "condition": condition, "action": {"decision": "deny"}}
        )

    engine = ControlEngine([
        control("slow", {"and": [_leaf("hang"), _leaf("hang")], "early_exit": True}),
        control("fast", _leaf("deny")),
    ])
    engine._evaluator_cache["stub"] = _HangOrDeny()

    created = []
    evaluate_condition = engine._evaluate_condition

    def record(*args, **kwargs):
        created.append(evaluate_condition(*args, **kwargs))
        return created[-1]

    engine._evaluate_condition = record
    result = await engine.evaluate(Step(type="tool", name="t", input="x"))

    assert result.action == "deny"
    assert created
    assert [inspect.getcoroutinestate(c) for c in created] == [inspect.CORO_CLOSED] * len(created)


@pytest.mark.asyncio
@pytest.mark.parametrize("value,expected", [({}, "allow"), ({"amount": 9}, "deny"), ({"amount": 1}, "allow")])
async def test_precondition_applies_control_only_when_field_present(value, expected):
    present = {
        "selector": "input.amount",
        "evaluator": {"name": "regex", "config": {"pattern": ".*"}},
        "precondition": True,
    }
    judge = _amount_control().condition.model_dump(by_alias=True, exclude_none=True)
    control = _amount_control(
        condition={"and": [present, judge], "early_exit": True}, skip_on_missing_condition=True,
    )
    result = await ControlEngine([control]).evaluate(Step(type="tool", name="t", input=value))
    assert result.action == expected


_OUTPUT = {"selector": "output", "evaluator": {"name": "stub", "config": {"outcome": "false"}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("early_exit", [False, True])
@pytest.mark.parametrize(
    "condition,expected",
    [
        ({"not": _OUTPUT}, "allow"),
        ({"not": {"not": _OUTPUT}}, "allow"),
        # A branch that can be judged still decides when it settles the result.
        ({"or": [_OUTPUT, _leaf("true")]}, "deny"),
        ({"not": {"and": [_OUTPUT, _leaf("false")]}}, "deny"),
        # Otherwise the group is not applicable either, under negation too.
        ({"and": [_OUTPUT, _leaf("true")]}, "allow"),
        ({"not": {"and": [_OUTPUT, _leaf("true")]}}, "allow"),
        ({"not": {"or": [_OUTPUT, _leaf("false")]}}, "allow"),
        # An error matters only if the group could still match at this stage.
        ({"and": [_OUTPUT, _leaf("error")]}, "allow"),
        ({"or": [_OUTPUT, _leaf("error")]}, "deny"),
    ],
)
async def test_unavailable_side_is_not_inverted(condition, expected, early_exit):
    if "not" not in condition:
        condition = {**condition, "early_exit": early_exit}
    result = await _run(condition)
    assert result.action == expected


@pytest.mark.asyncio
async def test_negated_input_leaf_is_not_judged_on_an_output_only_check():
    control = _amount_control(condition={"not": {
        "selector": "input.amount",
        "evaluator": {"name": "regex", "config": {"pattern": "^9"}},
    }})
    step = Step(type="llm", name="m", output="hi")
    result = await ControlEngine([control]).evaluate(step, stage="post")
    assert result.action == "allow"
