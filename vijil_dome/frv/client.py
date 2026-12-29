"""The entry point: a client for one agent on a Dome norm server."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import httpx

from vijil_dome.frv import checkpoints as cp
from vijil_dome.frv.models import Event, Verdict
from vijil_dome.frv.sensors import SensorRegistry
from vijil_dome.frv.session import AsyncSession, FailMode, Observer, Session, new_session_id
from vijil_dome.frv.transport import AsyncTransport, Transport


class DomeNormsClient:
    """Client for one agent\'s policies; ``fail_mode`` is "block" or "allow" when the server is unreachable."""

    def __init__(
        self,
        base_url: str,
        agent_id: str,
        sensors: SensorRegistry,
        *,
        api_key: str | None = None,
        fail_mode: FailMode = "block",
        enabled: bool = True,
        timeout: float = 5.0,
        retries: int = 2,
        backoff: float = 0.1,
        http_client: httpx.Client | None = None,
    ) -> None:
        if fail_mode not in ("block", "allow"):
            raise ValueError("fail_mode is 'block' or 'allow'")
        self._t = Transport(base_url, api_key, timeout=timeout, retries=retries, backoff=backoff, client=http_client)
        self.agent_id, self.sensors, self.fail_mode, self.enabled = agent_id, sensors, fail_mode, enabled
        self._observers: list[Observer] = []
        self.checkpoints: list[cp._Checkpoint] = []


    # -- placement: where sensors run ---------------------------------------------------------------

    def checkpoint(self, name: str, kind: str, sensors: Iterable[str]) -> cp.Checkpoint:
        """A named place that checks ``kind`` events with exactly these sensors (see ``frv.checkpoints``)."""
        c = cp.Checkpoint(name, kind, sensors, self.sensors, self._t)
        self.checkpoints.append(c)
        return c

    def guard(self, **kw: Any):  # noqa: ANN201
        """Decorator that checks a function's call and/or result at checkpoints; see ``checkpoints.guard``."""
        return cp.guard(self, **kw)

    def coverage(self, policy: Any) -> cp.Coverage:
        """Which APs the checkpoints sense where, and which policy APs are sensed nowhere they are read."""
        return cp.coverage(self.checkpoints, policy)

    def observe(self, fn: Observer) -> None:
        self._observers.append(fn)

    def close(self) -> None:
        self._t.close()

    def __enter__(self) -> DomeNormsClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def start_session(self, session_id: str | None = None) -> Session:
        """Start a session (a fresh ID if none is given). Raises ``MissingSensors`` if the policy reads APs
        no registered sensor covers."""
        return self._session(session_id or new_session_id()).start()

    def resume_session(self, session_id: str, history: Iterable[Event] = ()) -> Session:
        """Continue a session another process started, with the earlier events its sensors read; starts it if it is new."""
        return self._session(session_id).resume(history)

    def _session(self, session_id: str) -> Session:
        return Session(self._t, self.agent_id, session_id, self.sensors,
                       fail_mode=self.fail_mode, enabled=self.enabled, observers=self._observers)

    def check_once(self, event: Event | dict[str, Any]) -> Verdict:
        """Check one event in a throwaway session. Only useful for stateless norms; use a session."""
        with self.start_session() as s:
            return s.check(event)


class AsyncDomeNormsClient:
    """:class:`DomeNormsClient` for async code."""

    def __init__(
        self,
        base_url: str,
        agent_id: str,
        sensors: SensorRegistry,
        *,
        api_key: str | None = None,
        fail_mode: FailMode = "block",
        enabled: bool = True,
        timeout: float = 5.0,
        retries: int = 2,
        backoff: float = 0.1,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if fail_mode not in ("block", "allow"):
            raise ValueError("fail_mode is 'block' or 'allow'")
        self._t = AsyncTransport(base_url, api_key, timeout=timeout, retries=retries, backoff=backoff, client=http_client)
        self.agent_id, self.sensors, self.fail_mode, self.enabled = agent_id, sensors, fail_mode, enabled
        self._observers: list[Observer] = []
        self.checkpoints: list[cp._Checkpoint] = []


    # -- placement: where sensors run ---------------------------------------------------------------

    def checkpoint(self, name: str, kind: str, sensors: Iterable[str]) -> cp.AsyncCheckpoint:
        """A named place that checks ``kind`` events with exactly these sensors (see ``frv.checkpoints``)."""
        c = cp.AsyncCheckpoint(name, kind, sensors, self.sensors, self._t)
        self.checkpoints.append(c)
        return c

    def guard(self, **kw: Any):  # noqa: ANN201
        """Decorator that checks a function's call and/or result at checkpoints; see ``checkpoints.guard``."""
        return cp.guard(self, **kw)

    def coverage(self, policy: Any) -> cp.Coverage:
        """Which APs the checkpoints sense where, and which policy APs are sensed nowhere they are read."""
        return cp.coverage(self.checkpoints, policy)

    def observe(self, fn: Observer) -> None:
        self._observers.append(fn)

    async def aclose(self) -> None:
        await self._t.aclose()

    async def __aenter__(self) -> AsyncDomeNormsClient:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def start_session(self, session_id: str | None = None) -> AsyncSession:
        """Start a session (a fresh ID if none is given). Raises ``MissingSensors`` like the sync client."""
        s = AsyncSession(self._t, self.agent_id, session_id or new_session_id(), self.sensors,
                         fail_mode=self.fail_mode, enabled=self.enabled, observers=self._observers)
        return await s.start()
