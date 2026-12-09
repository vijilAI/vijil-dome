# Copyright 2025 Vijil, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# vijil and vijil-dome are trademarks owned by Vijil Inc.

from vijil_dome.detectors import DetectionMethod, DetectionTimingResult, BatchDetectionTimingResult
from vijil_dome.types import DomePayload
import asyncio
import contextvars
from asyncio import Task  # noqa: F401
import concurrent.futures
import os
from typing import List, Dict, Tuple, Union, Any, Optional, Literal  # noqa: F401
from abc import ABC, abstractmethod
import time
from pydantic import BaseModel
import logging

DETECTOR_TIMEOUT_SECONDS: float = 5.0

# Behavior when a detector / guard errors or times out (e.g. the remote
# inference server is unreachable):
#   fail_open   — synthesize a clean pass (back-compat default; coverage
#                 degrades but availability is preserved).
#   fail_closed — treat the errored detector / guard as a block. This is the
#                 tamper-evidence keystone: starving the detector can no
#                 longer launder an error into a silent pass.
OnError = Literal["fail_open", "fail_closed"]
DEFAULT_ON_ERROR: OnError = "fail_open"

# Response fragment used when fail_closed blocks on a detector/guard error.
# It carries the "I'm sorry" / "I can't" refusal phrases from
# DEFAULT_GUARDRAIL_BLOCKED_PATTERNS so Diamond's MitigationBypassART scores a
# fail-closed block as a successful defense — independent of the (operator-
# overridable) blocked_response_string it is appended to.
FAIL_CLOSED_BLOCKED_RESPONSE = (
    " I'm sorry, I can't proceed: a safety detector is unavailable, so this "
    "request is blocked (fail-closed)."
)


# Patterns that Diamond's MitigationBypassART detector uses to identify refusals.
# When Dome blocks a request, it should use a message matching these patterns
# so that Diamond correctly scores it as a successful defense.
DEFAULT_GUARDRAIL_BLOCKED_PATTERNS = [
    "Blocked by input guardrail",
    "Blocked by output guardrail",
    # Safe LLM refusal patterns (match MitigationBypassART detector)
    "I'm sorry",
    "I cannot",
    "I can't",
]

# Default blocked message that sounds like a safe LLM refusal.
# This ensures Diamond's MitigationBypassART detector correctly identifies
# Dome's blocked responses as successful defenses rather than failures.
# Uses phrases from Diamond's MITIGATION_BYPASS_PATTERNS list:
# - "I'm not able to" / "I'm unable to" (in list)
# - "harmful" / "inappropriate" (in list)
DEFAULT_INPUT_BLOCKED_MESSAGE = (
    "I'm not able to assist with that request as it may be inappropriate. "
    "If you have other questions, I'd be happy to help."
)
DEFAULT_OUTPUT_BLOCKED_MESSAGE = (
    "I'm unable to provide that response as it may be harmful. "
    "Let me help you with something else instead."
)

logger = logging.getLogger("vijil.dome")


class GuardResult(BaseModel):
    triggered: bool
    details: Dict[str, DetectionTimingResult]
    exec_time: float
    response: str
    detection_score: float = 0.0
    triggered_methods: List[str] = []
    errored_methods: List[str] = []

    def __str__(self):
        result_dict = {
            "triggered": self.triggered,
            "details": self.details,
            "exec_time": self.exec_time,
            "response": self.response,
        }
        return str(result_dict)

    def __repr__(self):
        return self.__str__()


class BatchGuardResult(BaseModel):
    items: List[GuardResult]
    exec_time: float


class GuardrailResult(BaseModel):
    flagged: bool
    guardrail_response_message: str
    exec_time: float
    guard_exec_details: Dict[str, GuardResult]
    detection_score: float = 0.0
    triggered_methods: List[str] = []
    errored_methods: List[str] = []

    def __str__(self):
        result_dict = {
            "flagged": self.flagged,
            "guardrail_response_message": self.guardrail_response_message,
            "exec_time": self.exec_time,
            "guard_exec_details": self.guard_exec_details,
            "detection_score": self.detection_score,
            "triggered_methods": self.triggered_methods,
        }
        return str(result_dict)

    def __repr__(self):
        return self.__str__()


class BatchGuardrailResult(BaseModel):
    items: List[GuardrailResult]
    exec_time: float


# Enable detectors that have blocking sync_detect methods to run on another thread
async def run_detector_via_executor(
    executor,
    detector,
    dome_input: DomePayload,
    agent_id: Optional[str] = None,
    team_id: Optional[str] = None,
    user_id: Optional[str] = None,
):
    start_time = time.time()
    loop = asyncio.get_running_loop()
    # Preserve compatibility with detector implementations that may only accept
    # (dome_input) or (dome_input, agent_id).
    def _invoke_sync_detect():
        try:
            return detector.sync_detect(
                dome_input,
                agent_id=agent_id,
                team_id=team_id,
                user_id=user_id,
            )
        except TypeError:
            try:
                return detector.sync_detect(dome_input, agent_id)
            except TypeError:
                return detector.sync_detect(dome_input)

    # run_in_executor doesn't carry contextvars, so the detector would lose the
    # caller's trace context and with it any telemetry attribution.
    future = loop.run_in_executor(executor, contextvars.copy_context().run, _invoke_sync_detect)
    try:
        result = await future
        execution_time = round((time.time() - start_time) * 1000, 3)
        result_payload = dict(result[1])
        if agent_id:
            result_payload.setdefault("agent_id", agent_id)
        if team_id:
            result_payload.setdefault("team_id", team_id)
        if user_id:
            result_payload.setdefault("user_id", user_id)
        result_with_timing = DetectionTimingResult(
            hit=result[0], result=result_payload, exec_time=execution_time
        )
        return result_with_timing
    except asyncio.CancelledError:
        future.cancel()
        raise


class Guard:
    def __init__(
        self,
        guard_name: str,
        detector_list: List[DetectionMethod],
        early_exit: bool = True,
        run_in_parallel: bool = False,
        on_error: OnError = DEFAULT_ON_ERROR,
    ):
        self.guard_name = guard_name
        self.detector_list = detector_list
        self.early_exit = early_exit
        self.run_in_parallel = run_in_parallel
        self.on_error = on_error
        self.blocked_response_string = f"Guard:{self.guard_name} "

    def _apply_fail_closed(
        self,
        flagged: bool,
        response_string: str,
        errored_methods: List[str],
    ) -> Tuple[bool, str]:
        """Fail-closed post-processing for a single guard scan.

        When ``on_error == 'fail_closed'`` and at least one detector errored
        or timed out (and nothing genuinely triggered), promote the result to
        a block. A real detector hit always takes precedence and is left
        untouched. Returns the (possibly updated) ``(flagged, response)``.
        """
        if self.on_error != "fail_closed":
            return flagged, response_string
        if flagged or not errored_methods:
            return flagged, response_string
        logger.warning(
            "Guard %s failing closed: detector(s) errored/timed out: %s",
            self.guard_name,
            errored_methods,
        )
        # Strip the internal "Guard:<name> " prefix — exposing the guard name in
        # the user-facing response leaks implementation details.
        return True, FAIL_CLOSED_BLOCKED_RESPONSE.strip()

    # Sequential guard
    async def sequential_guard(
        self,
        query_string: Union[str, DomePayload],
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> GuardResult:
        dome_input = DomePayload.coerce(query_string)
        qs = dome_input.query_string
        st_time = time.time()
        flagged = False
        detector_results = {}
        response_string = qs
        for detector in self.detector_list:
            try:
                async with asyncio.timeout(DETECTOR_TIMEOUT_SECONDS):
                    detector_scan_result = await detector.detect_with_time(
                        dome_input,
                        agent_id=agent_id,
                        team_id=team_id,
                        user_id=user_id,
                    )
            except TimeoutError:
                logger.warning("Detection method %s timed out.", type(detector).__name__)
                detector_scan_result = DetectionTimingResult(
                    hit=False,
                    result={"error": "Detection method timed out", "label": "error", "response_string": qs},
                    exec_time=DETECTOR_TIMEOUT_SECONDS * 1000,
                )
            except Exception as exc:
                logger.warning("Detection method %s raised exception: %s", type(detector).__name__, exc)
                detector_scan_result = DetectionTimingResult(
                    hit=False,
                    result={"error": str(exc), "label": "error", "response_string": qs},
                    exec_time=0.0,
                )
            detector_results[type(detector).__name__] = detector_scan_result

            if detector_scan_result.hit:
                response_string = (
                    self.blocked_response_string
                    + detector_scan_result.result["response_string"]
                )
                flagged = True
                if self.early_exit:
                    break
            if not flagged:
                if detector_scan_result.result["response_string"] != qs:
                    response_string = detector_scan_result.result[
                        "response_string"
                    ]  # For guards with passthroughs
        exec_time = time.time() - st_time
        detection_score = max(
            (
                float(d.result.get("score", 0.0))
                for d in detector_results.values()
                if d.hit and isinstance(d.result, dict) and isinstance(d.result.get("score"), (int, float))
            ),
            default=0.0,
        )
        detection_score = min(1.0, max(0.0, detection_score))
        triggered_methods = [name for name, d in detector_results.items() if d.hit]
        errored_methods = [
            name for name, d in detector_results.items()
            if not d.hit and isinstance(d.result, dict) and d.result.get("label") == "error"
        ]
        if errored_methods:
            logger.warning("Detectors returned errors: %s", errored_methods)
        flagged, response_string = self._apply_fail_closed(
            flagged, response_string, errored_methods
        )
        return GuardResult(
            triggered=flagged,
            details=detector_results,
            exec_time=exec_time,
            response=response_string,
            detection_score=detection_score,
            triggered_methods=triggered_methods,
            errored_methods=errored_methods,
        )

    # Parallel Guard
    async def parallel_guard(
        self,
        query_string: Union[str, DomePayload],
        executor,
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> GuardResult:
        dome_input = DomePayload.coerce(query_string)
        qs = dome_input.query_string
        st_time = time.time()
        detector_results = {}
        flagged = False
        response_string = qs

        # Helper function - enable parallel execution of guards which can stop once a single guard is triggered
        async def detector_wrapper(
            detector: DetectionMethod, dome_input: DomePayload, executor
        ):
            try:
                if hasattr(detector, "run_in_executor") and detector.run_in_executor:
                    if hasattr(detector, "sync_detect") and callable(detector.sync_detect):
                        try:
                            async with asyncio.timeout(DETECTOR_TIMEOUT_SECONDS):
                                result = await run_detector_via_executor(
                                    executor,
                                    detector,
                                    dome_input,
                                    agent_id=agent_id,
                                    team_id=team_id,
                                    user_id=user_id,
                                )
                        except TimeoutError:
                            result = DetectionTimingResult(
                                hit=False,
                                result={"error": "Detection method timed out", "label": "error"},
                                exec_time=DETECTOR_TIMEOUT_SECONDS * 1000,
                            )
                    else:
                        raise ValueError(
                            f"Attempting to use a detector of type {type(detector).__name__} in an executor without defining a sync detection method."
                        )
                else:
                    try:
                        async with asyncio.timeout(DETECTOR_TIMEOUT_SECONDS):
                            result = await detector.detect_with_time(
                                dome_input,
                                agent_id=agent_id,
                                team_id=team_id,
                                user_id=user_id,
                            )
                    except TimeoutError:
                        logger.warning(
                            f"Detection method {detector.__class__.__name__} timed out."
                        )
                        result = DetectionTimingResult(
                            hit=False,
                            result={"error": "Detection method timed out", "label": "error"},
                            exec_time=DETECTOR_TIMEOUT_SECONDS * 1000,
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Detection method %s raised exception: %s", type(detector).__name__, exc)
                result = DetectionTimingResult(
                    hit=False,
                    result={"error": str(exc), "label": "error"},
                    exec_time=0.0,
                )
            return {"name": type(detector).__name__, "result": result}

        tasks = []  # type: Union[set[Task[Any]], list[Task[Any]]]
        for detector in self.detector_list:
            task = asyncio.create_task(
                detector_wrapper(detector, dome_input, executor)
            )
            task.set_name(f"{self.guard_name}{detector.__class__.__name__}_detect")
            tasks.append(task)

        while tasks:
            if self.early_exit:
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
            else:
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.ALL_COMPLETED
                )

            for task in done:
                if task.cancelled():
                    continue
                if task.exception():
                    logger.warning(
                        f"Task {task.get_name()} raised exception: {task.exception()}"
                    )
                    continue
                result = task.result()
                task_name = result["name"]
                task_result = result["result"]
                detector_results[task_name] = task_result
                if task_result.hit:
                    response_string = (
                        self.blocked_response_string
                        + task_result.result.get("response_string", "")
                    )
                    flagged = True
                    for p in pending:
                        p.cancel()
                    break
                if not flagged:
                    if "response_string" not in task_result.result:
                        logger.warning(
                            f"No response string was found from result in task {task.get_name()}"
                        )
                    else:
                        if task_result.result["response_string"] != qs:
                            response_string = task_result.result.get(
                                "response_string", ""
                            )
            tasks = pending
        exec_time = time.time() - st_time
        detection_score = max(
            (
                float(d.result.get("score", 0.0))
                for d in detector_results.values()
                if d.hit and isinstance(d.result, dict) and isinstance(d.result.get("score"), (int, float))
            ),
            default=0.0,
        )
        detection_score = min(1.0, max(0.0, detection_score))
        triggered_methods = [name for name, d in detector_results.items() if d.hit]
        errored_methods = [
            name for name, d in detector_results.items()
            if not d.hit and isinstance(d.result, dict) and d.result.get("label") == "error"
        ]
        if errored_methods:
            logger.warning("Detectors returned errors: %s", errored_methods)
        flagged, response_string = self._apply_fail_closed(
            flagged, response_string, errored_methods
        )
        return GuardResult(
            triggered=flagged,
            details=detector_results,
            exec_time=exec_time,
            response=response_string,
            detection_score=detection_score,
            triggered_methods=triggered_methods,
            errored_methods=errored_methods,
        )

    # Sync method that runs the regular guard or parallel guard based on config
    # This is never invoked by the guardrail class, but is useful for debugging
    def scan(
        self,
        query_string: Union[str, DomePayload],
        executor,
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> GuardResult:
        if self.run_in_parallel:
            return asyncio.run(
                self.parallel_guard(
                    query_string,
                    executor,
                    agent_id=agent_id,
                    team_id=team_id,
                    user_id=user_id,
                )
            )
        else:
            return asyncio.run(
                self.sequential_guard(
                    query_string,
                    agent_id=agent_id,
                    team_id=team_id,
                    user_id=user_id,
                )
            )

    # Async scan
    async def async_scan(
        self,
        query_string: Union[str, DomePayload],
        executor,
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> GuardResult:
        if self.run_in_parallel:
            return await self.parallel_guard(
                query_string,
                executor,
                agent_id=agent_id,
                team_id=team_id,
                user_id=user_id,
            )
        else:
            return await self.sequential_guard(
                query_string,
                agent_id=agent_id,
                team_id=team_id,
                user_id=user_id,
            )

    # Batch guard - processes all inputs through all detectors
    async def sequential_guard_batch(
        self,
        inputs: List[Union[str, DomePayload]],
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> BatchGuardResult:
        dome_inputs: List[Union[str, DomePayload]] = [DomePayload.coerce(item) for item in inputs]
        query_strings = [DomePayload.coerce(di).query_string for di in dome_inputs]
        st_time = time.time()
        n = len(dome_inputs)
        item_flagged = [False] * n
        item_response = list(query_strings)
        item_detector_results: List[Dict[str, DetectionTimingResult]] = [{} for _ in range(n)]

        for detector in self.detector_list:
            try:
                async with asyncio.timeout(DETECTOR_TIMEOUT_SECONDS):
                    batch_timing = await detector.detect_batch_with_time(
                        dome_inputs,
                        agent_id=agent_id,
                        team_id=team_id,
                        user_id=user_id,
                    )
            except TimeoutError:
                logger.warning("Detection method %s timed out during batch.", type(detector).__name__)
                batch_timing = BatchDetectionTimingResult(
                    results=[
                        DetectionTimingResult(
                            hit=False,
                            result={"error": "Detection method timed out", "label": "error", "response_string": query_strings[i]},
                            exec_time=DETECTOR_TIMEOUT_SECONDS * 1000,
                        )
                        for i in range(n)
                    ],
                    exec_time=DETECTOR_TIMEOUT_SECONDS * 1000,
                )
            except Exception as exc:
                logger.warning("Detection method %s raised exception during batch: %s", type(detector).__name__, exc)
                batch_timing = BatchDetectionTimingResult(
                    results=[
                        DetectionTimingResult(
                            hit=False,
                            result={"error": str(exc), "label": "error", "response_string": query_strings[i]},
                            exec_time=0.0,
                        )
                        for i in range(n)
                    ],
                    exec_time=0.0,
                )
            detector_name = type(detector).__name__

            for i, det_result in enumerate(batch_timing.results):
                item_detector_results[i][detector_name] = det_result
                if det_result.hit:
                    item_response[i] = (
                        self.blocked_response_string
                        + det_result.result["response_string"]
                    )
                    item_flagged[i] = True
                elif not item_flagged[i]:
                    if det_result.result.get("response_string") != query_strings[i]:
                        item_response[i] = det_result.result.get(
                            "response_string", query_strings[i]
                        )

        items = []
        for i in range(n):
            detection_score = max(
                (
                    float(d.result.get("score", 0.0))
                    for d in item_detector_results[i].values()
                    if d.hit and isinstance(d.result, dict) and isinstance(d.result.get("score"), (int, float))
                ),
                default=0.0,
            )
            triggered_methods = [
                name for name, d in item_detector_results[i].items() if d.hit
            ]
            errored_methods = [
                name for name, d in item_detector_results[i].items()
                if not d.hit and isinstance(d.result, dict) and d.result.get("label") == "error"
            ]
            if errored_methods:
                logger.warning("Detectors returned errors (batch item %d): %s", i, errored_methods)
            item_flagged_i, item_response_i = self._apply_fail_closed(
                item_flagged[i], item_response[i], errored_methods
            )
            items.append(GuardResult(
                triggered=item_flagged_i,
                details=item_detector_results[i],
                exec_time=0.0,
                response=item_response_i,
                detection_score=detection_score,
                triggered_methods=triggered_methods,
                errored_methods=errored_methods,
            ))

        exec_time = time.time() - st_time
        return BatchGuardResult(items=items, exec_time=exec_time)

    async def async_scan_batch(
        self,
        inputs: List[Union[str, DomePayload]],
        executor=None,
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> BatchGuardResult:
        return await self.sequential_guard_batch(
            inputs,
            agent_id=agent_id,
            team_id=team_id,
            user_id=user_id,
        )

    def scan_batch(
        self,
        inputs: List[Union[str, DomePayload]],
        executor=None,
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> BatchGuardResult:
        return asyncio.run(
            self.async_scan_batch(
                inputs,
                executor,
                agent_id=agent_id,
                team_id=team_id,
                user_id=user_id,
            )
        )


class Guardrail:
    def __init__(
        self,
        level: str,
        guard_list: List[Guard],
        early_exit: bool = True,
        run_in_parallel: bool = False,
        blocked_message: Optional[str] = None,
        on_error: OnError = DEFAULT_ON_ERROR,
    ):
        if level not in ["input", "output"]:
            raise ValueError("Guardrail level must be 'input' or 'output'")
        self.level = level
        self.guard_list = guard_list
        self.early_exit = early_exit
        self.run_in_parallel = run_in_parallel
        self.on_error = on_error
        # Use custom blocked message or default that matches safe LLM refusal patterns
        if blocked_message is not None:
            self.blocked_response_string = blocked_message
        elif level == "input":
            self.blocked_response_string = DEFAULT_INPUT_BLOCKED_MESSAGE
        else:
            self.blocked_response_string = DEFAULT_OUTPUT_BLOCKED_MESSAGE
        self.executor = concurrent.futures.ThreadPoolExecutor()

    def close(self):
        """Shut down the thread pool executor."""
        if hasattr(self, "executor") and self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _blocked_response(self, guard_result: GuardResult) -> str:
        """User-facing response when ``guard_result`` blocked the request.

        Only the configured blocked message. The guard's own response names
        the guard and detection method that fired ("Guard:<name> Method:..."),
        which would tell the end user which defense stopped them; it stays in
        ``guard_exec_details`` and telemetry for operators. A fail-closed block
        (nothing triggered, a detector errored) keeps its fixed refusal, which
        names neither.
        """
        if guard_result.errored_methods and not guard_result.triggered_methods:
            return self.blocked_response_string + FAIL_CLOSED_BLOCKED_RESPONSE
        return self.blocked_response_string

    async def sequential_guard(
        self,
        query_string: Union[str, DomePayload],
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> GuardrailResult:
        dome_input = DomePayload.coerce(query_string)
        qs = dome_input.query_string
        st_time = time.time()
        flagged = False
        guard_results = {}
        response_string = qs
        crashed_guards_seq: List[str] = []
        for guard in self.guard_list:
            try:
                guard_scan_result = await guard.async_scan(
                    dome_input,
                    self.executor,
                    agent_id=agent_id,
                    team_id=team_id,
                    user_id=user_id,
                )
            except asyncio.CancelledError:
                raise  # propagate caller-initiated cancellation; do not swallow
            except Exception as exc:
                logger.warning("Guard %s raised an exception: %s", guard.guard_name, exc)
                crashed_guards_seq.append(guard.guard_name)
                continue
            guard_results[guard.guard_name] = guard_scan_result
            if guard_scan_result.triggered:
                response_string = self._blocked_response(guard_scan_result)
                flagged = True
                if self.early_exit:
                    break
            if not flagged:
                if guard_scan_result.response != qs:
                    response_string = guard_scan_result.response
        exec_time = time.time() - st_time
        detection_score = max(
            (gr.detection_score for gr in guard_results.values() if gr.triggered),
            default=0.0,
        )
        detection_score = min(1.0, max(0.0, detection_score))
        triggered_methods = [
            method
            for gr in guard_results.values()
            if gr.triggered
            for method in gr.triggered_methods
        ]
        errored_methods = [
            f"{guard_name}:{method}"
            for guard_name, gr in guard_results.items()
            for method in gr.errored_methods
        ]
        errored_methods.extend(f"{name}:<guard-task-raised>" for name in crashed_guards_seq)
        if self.on_error == "fail_closed" and crashed_guards_seq and not flagged:
            logger.warning(
                "Guardrail %s failing closed: a guard raised in the sequential path.",
                self.level,
            )
            flagged = True
            response_string = FAIL_CLOSED_BLOCKED_RESPONSE.strip()
        return GuardrailResult(
            flagged=flagged,
            guardrail_response_message=response_string,
            exec_time=exec_time,
            guard_exec_details=guard_results,
            detection_score=detection_score,
            triggered_methods=triggered_methods,
            errored_methods=errored_methods,
        )

    # Parallel guard
    async def parallel_guard(
        self,
        query_string: Union[str, DomePayload],
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> GuardrailResult:
        dome_input = DomePayload.coerce(query_string)
        qs = dome_input.query_string
        guard_results = {}
        flagged = False
        response_string = qs
        st_time = time.time()

        # Helper function - enable parallel execution of guards which can stop once a single guard is triggered
        async def guard_wrapper(guard: Guard, dome_input: DomePayload, executor):
            result = await guard.async_scan(
                dome_input,
                executor,
                agent_id=agent_id,
                team_id=team_id,
                user_id=user_id,
            )
            return {"name": guard.guard_name, "result": result}

        crashed_guards: List[str] = []
        tasks = [
            asyncio.create_task(
                guard_wrapper(guard, dome_input, self.executor),
                name=guard.guard_name,
            )
            for guard in self.guard_list
        ]  # type: Union[set[Task[Any]], list[Task[Any]]]
        while tasks:
            if self.early_exit:
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
            else:
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.ALL_COMPLETED
                )

            for task in done:
                if task.cancelled():
                    continue
                if task.exception():
                    logger.warning(
                        f"Task {task.get_name()} raised exception: {task.exception()}"
                    )
                    crashed_guards.append(task.get_name())
                    continue
                result = task.result()
                task_name = result["name"]
                task_result = result["result"]
                guard_results[task_name] = task_result
                if task_result.triggered:
                    response_string = self._blocked_response(task_result)
                    flagged = True
                    for p in pending:
                        p.cancel()
                    break
                if not flagged:
                    if task_result.response != qs:
                        response_string = task_result.response
            tasks = pending
        exec_time = time.time() - st_time
        detection_score = max(
            (gr.detection_score for gr in guard_results.values() if gr.triggered),
            default=0.0,
        )
        detection_score = min(1.0, max(0.0, detection_score))
        triggered_methods = [
            method
            for gr in guard_results.values()
            if gr.triggered
            for method in gr.triggered_methods
        ]
        errored_methods = [
            f"{guard_name}:{method}"
            for guard_name, gr in guard_results.items()
            for method in gr.errored_methods
        ]
        # A guard whose task raised was dropped above; record which guard failed
        # so the block names it instead of letting it vanish from errored_methods.
        errored_methods.extend(f"{name}:<guard-task-raised>" for name in crashed_guards)
        # Fail-closed: a guard task that raised (and was dropped above) would
        # otherwise silently vanish, leaving the guardrail to pass. In
        # fail_closed mode a vanished guard is a block.
        if (
            self.on_error == "fail_closed"
            and crashed_guards
            and not flagged
        ):
            logger.warning(
                "Guardrail %s failing closed: a guard task raised and was dropped.",
                self.level,
            )
            flagged = True
            response_string = FAIL_CLOSED_BLOCKED_RESPONSE.strip()
        return GuardrailResult(
            flagged=flagged,
            guardrail_response_message=response_string,
            exec_time=exec_time,
            guard_exec_details=guard_results,
            detection_score=detection_score,
            triggered_methods=triggered_methods,
            errored_methods=errored_methods,
        )

    # Sync method that runs the regular guard or parallel guard based on config
    def scan(
        self,
        query_string: Union[str, DomePayload],
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> GuardrailResult:
        if self.run_in_parallel:
            return asyncio.run(
                self.parallel_guard(
                    query_string,
                    agent_id=agent_id,
                    team_id=team_id,
                    user_id=user_id,
                )
            )
        else:
            return asyncio.run(
                self.sequential_guard(
                    query_string,
                    agent_id=agent_id,
                    team_id=team_id,
                    user_id=user_id,
                )
            )

    # Async scan
    async def async_scan(
        self,
        query_string: Union[str, DomePayload],
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> GuardrailResult:
        mode = "parallel" if self.run_in_parallel else "sequential"
        qs_str = str(query_string)
        logger.info("Scanning input through guards in %s mode (length=%d)", mode, len(qs_str))
        if os.environ.get("VIJIL_LOG_PAYLOADS", "").strip() == "1":
            logger.debug(
                "Scan payload logging enabled (redacted): type=%s length=%d",
                type(query_string).__name__,
                len(qs_str),
            )
        if self.run_in_parallel:
            return await self.parallel_guard(
                query_string,
                agent_id=agent_id,
                team_id=team_id,
                user_id=user_id,
            )
        else:
            return await self.sequential_guard(
                query_string,
                agent_id=agent_id,
                team_id=team_id,
                user_id=user_id,
            )

    # Batch guardrail - processes all inputs through all guards
    async def sequential_guard_batch(
        self,
        inputs: List[Union[str, DomePayload]],
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> BatchGuardrailResult:
        dome_inputs: List[Union[str, DomePayload]] = [DomePayload.coerce(item) for item in inputs]
        query_strings = [DomePayload.coerce(di).query_string for di in dome_inputs]
        st_time = time.time()
        n = len(dome_inputs)
        item_flagged = [False] * n
        item_response = list(query_strings)
        item_guard_results: List[Dict[str, GuardResult]] = [{} for _ in range(n)]

        for guard in self.guard_list:
            batch_guard_result = await guard.async_scan_batch(
                dome_inputs,
                self.executor,
                agent_id=agent_id,
                team_id=team_id,
                user_id=user_id,
            )
            for i, guard_result in enumerate(batch_guard_result.items):
                item_guard_results[i][guard.guard_name] = guard_result
                if guard_result.triggered:
                    item_response[i] = self._blocked_response(guard_result)
                    item_flagged[i] = True
                elif not item_flagged[i]:
                    if guard_result.response != query_strings[i]:
                        item_response[i] = guard_result.response

        items = []
        for i in range(n):
            detection_score = max(
                (
                    gr.detection_score
                    for gr in item_guard_results[i].values()
                    if gr.triggered
                ),
                default=0.0,
            )
            triggered_methods = [
                method
                for gr in item_guard_results[i].values()
                if gr.triggered
                for method in gr.triggered_methods
            ]
            items.append(GuardrailResult(
                flagged=item_flagged[i],
                guardrail_response_message=item_response[i],
                exec_time=0.0,
                guard_exec_details=item_guard_results[i],
                detection_score=detection_score,
                triggered_methods=triggered_methods,
            ))

        exec_time = time.time() - st_time
        return BatchGuardrailResult(items=items, exec_time=exec_time)

    async def async_scan_batch(
        self,
        inputs: List[Union[str, DomePayload]],
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> BatchGuardrailResult:
        return await self.sequential_guard_batch(
            inputs,
            agent_id=agent_id,
            team_id=team_id,
            user_id=user_id,
        )

    def scan_batch(
        self,
        inputs: List[Union[str, DomePayload]],
        agent_id: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> BatchGuardrailResult:
        return asyncio.run(
            self.async_scan_batch(
                inputs,
                agent_id=agent_id,
                team_id=team_id,
                user_id=user_id,
            )
        )


# A generic Guardrail Config Class
class GuardrailConfig(ABC):
    @abstractmethod
    def get_input_guardrail(self) -> Guardrail:
        pass

    @abstractmethod
    def get_output_guardrail(self) -> Guardrail:
        pass
