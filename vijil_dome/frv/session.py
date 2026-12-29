"""A session: one conversation's events, checked against the policy as it goes."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import urllib.parse
import uuid
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any, Literal

from vijil_dome.frv.errors import ApiError, MissingSensors, SensorMismatch, ServerUnavailable, SessionEnded
from vijil_dome.frv.models import Ended, Event, Handshake, Verdict
from vijil_dome.frv.sensors import SensorRegistry
from vijil_dome.frv.transport import AsyncTransport, Transport

logger = logging.getLogger(__name__)
FailMode = Literal["block", "allow"]
Observer = Callable[[Event, Verdict], None]


_current: contextvars.ContextVar[dict[int, Any] | None] = contextvars.ContextVar("dome_session", default=None)


def current_session(transport: object) -> Any:
    """The session entered with ``with``/``async with`` in this context for that client's transport, or None."""
    return (_current.get() or {}).get(id(transport))


def new_session_id() -> str:
    return "s-" + uuid.uuid4().hex[:16]


class _Base:
    def __init__(self, agent_id: str, session_id: str, sensors: SensorRegistry, *, fail_mode: FailMode, enabled: bool,
                 observers: list[Observer]) -> None:
        self.agent_id, self.session_id = agent_id, session_id
        self._sensors, self._fail_mode, self._enabled, self._observers = sensors, fail_mode, enabled, observers
        self._step = 0
        self._delivery_unknown = False
        self._started = False
        self.expired = False
        self._history: list[Event] = []
        self.ended: Ended | None = None
        self.handshake: Handshake | None = None
        self._tokens: list[contextvars.Token] = []

    @property
    def _path(self) -> str:
        agent, session = (urllib.parse.quote(part, safe="") for part in (self.agent_id, self.session_id))
        return f"/v1/agents/{agent}/sessions/{session}"

    @property
    def step(self) -> int:
        """The step the next event will carry."""
        return self._step

    @staticmethod
    def _event(event: Event | dict[str, Any] | str, name: str, fields: dict[str, Any]) -> Event:
        if isinstance(event, str):
            return Event.build(event, name, **fields)
        ev = Event(event)
        if "type" not in ev:
            raise ValueError("an event dict needs a 'type' key")
        return ev

    def _recent(self) -> list[Event]:
        return self._history[-self._sensors.history:] if self._sensors.history else []

    def _remember(self, ev: Event) -> None:
        if self._sensors.history:
            self._history.append(ev)
            del self._history[: -self._sensors.history]

    @staticmethod
    def _body(ev: Event, values: dict[str, Any]) -> dict[str, Any]:
        return {"kind": ev["type"], "name": ev.name, "aps": values}

    @staticmethod
    def _step_of(body: dict[str, Any]) -> int:
        step = body.get("step")
        if not isinstance(step, int):
            raise ServerUnavailable("the server's response has no step")
        return step

    def _decided_step(self, raw: dict[str, Any]) -> int:
        if raw.get("decision") not in ("allow", "observe", "steer", "deny"):
            raise ServerUnavailable("the server's response has no valid decision")
        return self._step_of(raw)

    def _refuse_if_applied(self, exc: ApiError) -> None:
        """A mismatch on a request we had to resend means the first send was applied and only its reply was lost."""
        if exc.after_retry and exc.body.get("expected_step") == self._step + 1:
            raise ServerUnavailable("the server applied this event but its reply was lost") from exc

    @staticmethod
    def _start_error(exc: ApiError) -> Exception:
        if exc.code == "missing_aps":
            return MissingSensors(exc.body.get("missing", []))
        if exc.code == "sensor_mismatch":
            return SensorMismatch(exc.body.get("mismatched", []))
        return exc

    def _start_body(self) -> dict[str, Any]:
        fingerprints = self._sensors.fingerprints
        return {"aps": self._sensors.names, "fingerprints": fingerprints} if fingerprints else {"aps": self._sensors.names}

    def _started_with(self, body: dict[str, Any]) -> int:
        self.handshake = Handshake.from_wire(body)
        if self.handshake.unused:
            logger.warning("dome session %s: no policy reads AP(s) %s; check their names", self.session_id, ", ".join(self.handshake.unused))
        return self._step_of(body)

    def _unavailable(self, exc: Exception, values: dict[str, Any]) -> Verdict:
        reason = f"Dome could not be reached ({exc})"
        if self._fail_mode == "allow":
            logger.warning("%s; fail_mode=allow, letting the event through", reason)
            return Verdict("allow", sensed=values, degraded=True, reason=reason)
        logger.error("%s; fail_mode=block, denying the event", reason)
        return Verdict("deny", sensed=values, degraded=True, reason=reason)

    def _notify(self, ev: Event, verdict: Verdict) -> None:
        for fn in self._observers:
            try:
                fn(ev, verdict)
            except Exception:  # noqa: BLE001 -- an observer must never change a decision
                logger.warning("a dome observer raised", exc_info=True)


class Session(_Base):
    """A conversation on the sync client; use as a context manager to end it."""

    def __init__(self, transport: Transport, *args: Any, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self._t = transport
        self._turn = threading.Lock()

    def start(self) -> Session:
        """Start the session on the server. Starting a live session again with the same sensors resumes it."""
        if not self._enabled:
            return self
        try:
            self._step = self._started_with(self._t.request("POST", self._path, self._start_body()))
        except (ServerUnavailable, ApiError) as exc:
            if isinstance(exc, ApiError) and exc.status < 500 and exc.status != 429:
                raise self._start_error(exc) from exc
            logger.warning("dome session %s not started (%s); each check applies fail_mode", self.session_id, exc)
            return self
        self._started = True
        return self

    def resume(self, history: Iterable[Event] = ()) -> Session:
        """Start the session, or join it at its current step, which the server does not say when a live one is started again."""
        for event in history:
            self._remember(event)
        self.start()
        self._delivery_unknown = True
        return self

    def end(self) -> Ended:
        """End the session and return every norm's final verdict. Ending twice returns the same verdicts."""
        if self.ended is None:
            self.ended = Ended.from_wire(self._t.request("POST", self._path + "/end")) if self._enabled else Ended(())
        return self.ended

    def __enter__(self) -> Session:
        self._tokens.append(_current.set({**(_current.get() or {}), id(self._t): self}))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        _current.reset(self._tokens.pop())
        try:
            self.end()
        except Exception:  # noqa: BLE001 -- do not hide the body's own exception behind a failed end
            logger.warning("could not end dome session %s", self.session_id, exc_info=True)

    def check(self, event: Event | dict[str, Any] | str, name: str = "", *, sensors: Iterable[str] | None = None,
              checkpoint: str = "", **fields: Any) -> Verdict:
        """Sense the event, send it, and return the decision; act only if ``verdict.allowed``."""
        ev = self._event(event, name, fields)
        if not self._enabled:
            verdict = Verdict("allow", bypassed=True, checkpoint=checkpoint)
        else:
            with self._turn:
                values = self._sensors.read(ev, self._recent(), sensors)
                verdict = replace(self._send(ev, values), checkpoint=checkpoint)
                self._remember(ev)
        self._notify(ev, verdict)
        return verdict

    def _send(self, ev: Event, values: dict[str, Any]) -> Verdict:
        try:
            raw = self._post_event(self._body(ev, values))
            step = self._decided_step(raw)
        except SessionEnded:
            self.expired = True
            raise
        except (ServerUnavailable, ApiError) as exc:
            if isinstance(exc, ApiError) and exc.status < 500 and exc.status != 429:
                raise
            self._delivery_unknown = True
            return self._unavailable(exc, values)
        self._step = step + 1
        return Verdict.from_wire(raw, values)

    def _post_event(self, body: dict[str, Any]) -> dict[str, Any]:
        if not self._started:
            self.start()
            if not self._started:
                raise ServerUnavailable(f"session {self.session_id} is not started")
        if self._delivery_unknown:
            self._step = self._step_of(self._t.request("GET", self._path))
            self._delivery_unknown = False
        for attempt in range(2):
            try:
                return self._t.request("POST", self._path + "/events", {"step": self._step, **body})
            except ApiError as exc:
                if attempt:
                    raise
                if exc.code in ("step_mismatch", "step_conflict"):
                    self._refuse_if_applied(exc)
                    self._step = self._step_of(self._t.request("GET", self._path))
                elif exc.code == "session_not_started":
                    self._started = False
                    self.start()
                    if not self._started:
                        raise ServerUnavailable(f"session {self.session_id} could not be restarted") from exc
                else:
                    raise
        raise AssertionError("unreachable")


class AsyncSession(_Base):
    """:class:`Session` for the async client."""

    def __init__(self, transport: AsyncTransport, *args: Any, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self._t = transport
        self._turn = asyncio.Lock()

    async def start(self) -> AsyncSession:
        if not self._enabled:
            return self
        try:
            self._step = self._started_with(await self._t.request("POST", self._path, self._start_body()))
        except (ServerUnavailable, ApiError) as exc:
            if isinstance(exc, ApiError) and exc.status < 500 and exc.status != 429:
                raise self._start_error(exc) from exc
            logger.warning("dome session %s not started (%s); each check applies fail_mode", self.session_id, exc)
            return self
        self._started = True
        return self

    async def end(self) -> Ended:
        if self.ended is None:
            self.ended = Ended.from_wire(await self._t.request("POST", self._path + "/end")) if self._enabled else Ended(())
        return self.ended

    async def __aenter__(self) -> AsyncSession:
        self._tokens.append(_current.set({**(_current.get() or {}), id(self._t): self}))
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        _current.reset(self._tokens.pop())
        try:
            await self.end()
        except Exception:  # noqa: BLE001
            logger.warning("could not end dome session %s", self.session_id, exc_info=True)

    async def check(self, event: Event | dict[str, Any] | str, name: str = "", *, sensors: Iterable[str] | None = None,
                    checkpoint: str = "", **fields: Any) -> Verdict:
        """Like :meth:`Session.check`. Sensors may be ``async``; they run together."""
        ev = self._event(event, name, fields)
        if not self._enabled:
            verdict = Verdict("allow", bypassed=True, checkpoint=checkpoint)
        else:
            async with self._turn:
                values = await self._sensors.aread(ev, self._recent(), sensors)
                verdict = replace(await self._send(ev, values), checkpoint=checkpoint)
                self._remember(ev)
        self._notify(ev, verdict)
        return verdict

    async def _send(self, ev: Event, values: dict[str, Any]) -> Verdict:
        try:
            raw = await self._post_event(self._body(ev, values))
            step = self._decided_step(raw)
        except asyncio.CancelledError:
            self._delivery_unknown = True
            raise
        except SessionEnded:
            self.expired = True
            raise
        except (ServerUnavailable, ApiError) as exc:
            if isinstance(exc, ApiError) and exc.status < 500 and exc.status != 429:
                raise
            self._delivery_unknown = True
            return self._unavailable(exc, values)
        self._step = step + 1
        return Verdict.from_wire(raw, values)

    async def _post_event(self, body: dict[str, Any]) -> dict[str, Any]:
        if not self._started:
            await self.start()
            if not self._started:
                raise ServerUnavailable(f"session {self.session_id} is not started")
        if self._delivery_unknown:
            self._step = self._step_of(await self._t.request("GET", self._path))
            self._delivery_unknown = False
        for attempt in range(2):
            try:
                return await self._t.request("POST", self._path + "/events", {"step": self._step, **body})
            except ApiError as exc:
                if attempt:
                    raise
                if exc.code in ("step_mismatch", "step_conflict"):
                    self._refuse_if_applied(exc)
                    self._step = self._step_of(await self._t.request("GET", self._path))
                elif exc.code == "session_not_started":
                    self._started = False
                    await self.start()
                    if not self._started:
                        raise ServerUnavailable(f"session {self.session_id} could not be restarted") from exc
                else:
                    raise
        raise AssertionError("unreachable")
