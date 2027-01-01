"""Tests for the DomeBridgeEvaluator."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from vijil_dome.controls.evaluators.dome_bridge import DomeBridgeEvaluator


class TestDomeBridgeEvaluator:
    @pytest.mark.asyncio
    async def test_threshold_above(self):
        detector = AsyncMock()
        detector.detect.return_value = (True, {"detection_score": 0.9, "response_string": "hit"})

        evaluator = DomeBridgeEvaluator("fake-detector")
        evaluator._detector_instance = detector

        result = await evaluator.evaluate("some text", {"threshold": 0.5})
        assert result.matched is True
        assert result.confidence == 0.9
        assert result.metadata["hit"] is True

    @pytest.mark.asyncio
    async def test_threshold_below(self):
        detector = AsyncMock()
        detector.detect.return_value = (False, {"detection_score": 0.3, "response_string": "miss"})

        evaluator = DomeBridgeEvaluator("fake-detector")
        evaluator._detector_instance = detector

        result = await evaluator.evaluate("safe text", {"threshold": 0.5})
        assert result.matched is False
        assert result.confidence == 0.3

    @pytest.mark.asyncio
    async def test_threshold_exact_boundary(self):
        detector = AsyncMock()
        detector.detect.return_value = (False, {"detection_score": 0.5})

        evaluator = DomeBridgeEvaluator("fake-detector")
        evaluator._detector_instance = detector

        result = await evaluator.evaluate("text", {"threshold": 0.5})
        assert result.matched is True

    @pytest.mark.asyncio
    async def test_threshold_overrides_hit_flag(self):
        """Even when detector returns hit=True, a low score below threshold should not match."""
        detector = AsyncMock()
        detector.detect.return_value = (True, {"detection_score": 0.2})

        evaluator = DomeBridgeEvaluator("fake-detector")
        evaluator._detector_instance = detector

        result = await evaluator.evaluate("text", {"threshold": 0.5})
        assert result.matched is False

    @pytest.mark.asyncio
    async def test_default_threshold(self):
        detector = AsyncMock()
        detector.detect.return_value = (True, {"detection_score": 0.6})

        evaluator = DomeBridgeEvaluator("fake-detector")
        evaluator._detector_instance = detector

        result = await evaluator.evaluate("text", {})
        assert result.matched is True

    @pytest.mark.asyncio
    async def test_score_defaults_zero_when_missing(self):
        """BC-9: no score is fabricated from the hit flag, though the hit still matches."""
        detector = AsyncMock()
        detector.detect.return_value = (True, {"response_string": "detected"})

        evaluator = DomeBridgeEvaluator("fake-detector")
        evaluator._detector_instance = detector

        result = await evaluator.evaluate("text", {"threshold": 0.5})
        assert result.matched is True
        assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_score_defaults_zero_on_miss(self):
        detector = AsyncMock()
        detector.detect.return_value = (False, {"response_string": "clean"})

        evaluator = DomeBridgeEvaluator("fake-detector")
        evaluator._detector_instance = detector

        result = await evaluator.evaluate("text", {"threshold": 0.5})
        assert result.matched is False
        assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_none_value_coerced(self):
        detector = AsyncMock()
        detector.detect.return_value = (False, {"detection_score": 0.1})

        evaluator = DomeBridgeEvaluator("fake-detector")
        evaluator._detector_instance = detector

        result = await evaluator.evaluate(None, {"threshold": 0.5})
        assert result.matched is False
        detector.detect.assert_called_once()

    @pytest.mark.asyncio
    async def test_metadata_includes_details(self):
        detector = AsyncMock()
        detector.detect.return_value = (True, {"detection_score": 0.95, "response_string": "danger"})

        evaluator = DomeBridgeEvaluator("fake-detector")
        evaluator._detector_instance = detector

        result = await evaluator.evaluate("text", {"threshold": 0.5})
        assert result.metadata["detector"] == "fake-detector"
        assert result.metadata["score"] == 0.95
        assert result.metadata["hit"] is True
        assert "details" in result.metadata
        assert result.message == "danger"

    def test_resolve_unknown_detector_raises(self):
        evaluator = DomeBridgeEvaluator("totally-nonexistent-detector-xyz")
        with pytest.raises(ValueError, match="not found"):
            evaluator._resolve_detector()


class TestDomeBridgeResolution:
    def test_dome_prefix_creates_bridge(self):
        from vijil_dome.controls.evaluators import resolve_evaluator

        evaluator = resolve_evaluator("dome:fake-test-name-xyz")
        assert isinstance(evaluator, DomeBridgeEvaluator)
        assert evaluator._detector_name == "fake-test-name-xyz"


async def _bridge(hit: bool, data: dict, config: dict | None = None):
    detector = AsyncMock()
    detector.detect.return_value = (hit, data)
    evaluator = DomeBridgeEvaluator("fake-detector")
    evaluator._detector_instance = detector
    return await evaluator.evaluate("text", config or {})


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [
    {"score": 0.0, "label": "error", "error": "unreachable"},
    {"score": 0.0, "error": "unreachable"},
    {"error": "unreachable"},
    {"label": "error"},
    {"error_count": 1, "sections": []},
    {"error_count": 0, "sections": [{"result": {"error": "unreachable"}}]},
])
async def test_detector_failure_raises(data):
    with pytest.raises(RuntimeError, match="failed"):
        await _bridge(False, data)


@pytest.mark.asyncio
async def test_fast_fallback_verdict_is_kept():
    result = await _bridge(False, {"score": 0.3, "stage": "fast-fallback", "error": "unreachable"})
    assert result.matched is False


@pytest.mark.asyncio
@pytest.mark.parametrize("hit,data,config,expected", [
    # No score: the detector's verdict decides, with or without a threshold.
    (True, {}, None, True),
    (True, {}, {"threshold": 0.9}, True),
    (False, {}, None, False),
    # A detector with a lower threshold of its own.
    (True, {"score": 0.4}, None, True),
    (False, {"score": 0.6}, None, True),
    (False, {"score": 0.4}, None, False),
    # An explicit threshold judges the score.
    (True, {"score": 0.4}, {"threshold": 0.5}, False),
])
async def test_match_rule(hit, data, config, expected):
    result = await _bridge(hit, data, config)
    assert result.matched is expected
