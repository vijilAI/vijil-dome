"""Bridge evaluator that wraps Dome detectors as control evaluators."""

from __future__ import annotations

import logging
from typing import Any

from vijil_dome.controls.evaluators.base import Evaluator, EvaluatorResult

logger = logging.getLogger(__name__)

_DEFAULT_THRESHOLD = 0.5


def _detector_failure(data: dict[str, Any]) -> str | None:
    """Why a detector that reported no hit could not judge the text, else None."""
    # A hybrid detector whose escalation failed still has its fast verdict.
    if data.get("stage") == "fast-fallback":
        return None
    if data.get("error") is not None:
        return str(data["error"])
    if data.get("label") == "error":
        return "detector reported an error"
    # policy-sections reports failures per section.
    if data.get("error_count"):
        return f"{data['error_count']} section(s) raised"
    for section in data.get("sections") or []:
        error = section.get("result", {}).get("error")
        if error is not None:
            return str(error)
    return None


class DomeBridgeEvaluator(Evaluator):
    """Wraps any Dome detector as a control evaluator.

    Created dynamically by :func:`resolve_evaluator` for names starting
    with ``dome:``.  The detector name after the prefix is looked up in
    Dome's ``method_registry`` across all categories.

    The control matches when the detector reports a hit, or scores at
    least ``0.5``.  A detector that reports a failure raises, so the
    control's ``on_error`` applies.

    Config keys:
        threshold (float): If set, match on the detection score alone,
            at or above this value. Detectors that report no score still
            match on their hit.
        detector_kwargs (dict): Extra keyword arguments forwarded to the
            detector constructor.
    """

    def __init__(self, detector_name: str) -> None:
        self._detector_name = detector_name
        self._detector_instance: Any | None = None

    def _resolve_detector(self, detector_kwargs: dict[str, Any] | None = None):
        if self._detector_instance is not None:
            return self._detector_instance

        from vijil_dome.detectors import method_registry, DetectionCategory

        for category in DetectionCategory:
            methods = method_registry.get(category, {})
            if self._detector_name in methods:
                cls = methods[self._detector_name]
                self._detector_instance = cls(**(detector_kwargs or {}))
                return self._detector_instance

        available: list[str] = []
        for cat_methods in method_registry.values():
            available.extend(cat_methods.keys())
        raise ValueError(
            f"Dome detector {self._detector_name!r} not found. "
            f"Available: {sorted(set(available))}"
        )

    async def evaluate(
        self, value: Any, config: dict[str, Any]
    ) -> EvaluatorResult:
        threshold = config.get("threshold")
        detector_kwargs = config.get("detector_kwargs", {})

        detector = self._resolve_detector(detector_kwargs)

        from vijil_dome.types import DomePayload

        text = str(value) if value is not None else ""
        payload = DomePayload.coerce(text)

        result = await detector.detect(payload)
        hit: bool = result[0]
        data: dict[str, Any] = dict(result[1])
        failure = None if hit else _detector_failure(data)
        if failure is not None:
            raise RuntimeError(f"Detector {self._detector_name!r} failed: {failure}")

        score = data.get("score", data.get("detection_score"))
        if score is None:
            # Match on the verdict, but don't invent a score from it.
            matched = bool(hit)
            score = 0.0
        elif threshold is None:
            matched = bool(hit) or score >= _DEFAULT_THRESHOLD
        else:
            matched = score >= threshold

        return EvaluatorResult(
            matched=matched,
            confidence=float(score),
            message=data.get("response_string", ""),
            metadata={
                "detector": self._detector_name,
                "score": score,
                "hit": hit,
                "details": data,
            },
        )
