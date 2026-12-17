"""Checkpoints: name a place in the agent, its event kind and the sensors that run there."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from vijil_dome.frv.errors import DomeBlocked, DomeNormsError, DomeSteered
from vijil_dome.frv.models import EVENT_KINDS, Event, Verdict
from vijil_dome.frv.sensors import SensorRegistry, policy_targets
from vijil_dome.frv.session import AsyncSession, Session, current_session


class NoActiveSession(DomeNormsError):
    """A checkpoint ran with no session passed and none entered with ``with``/``async with``."""


class _Checkpoint:
    def __init__(self, name: str, kind: str, sensors: Iterable[str], registry: SensorRegistry, transport: object) -> None:
        self._transport = transport
        if kind not in EVENT_KINDS:
            raise ValueError(f"kind must be one of {EVENT_KINDS}, got {kind!r}")
        self.name, self.kind, self.sensors = name, kind, tuple(dict.fromkeys(sensors))
        missing = [a for a in self.sensors if a not in registry]
        if missing:
            raise ValueError(f"checkpoint {name!r}: no sensor registered for AP(s) {', '.join(missing)}")

    def _session(self, explicit: Any, scope: str) -> Any:
        s = explicit or current_session(self._transport)
        if s is None:
            raise NoActiveSession(f"checkpoint {self.name!r}: pass session= or enter a session with `{scope}`")
        if s._t is not self._transport:
            raise ValueError(f"checkpoint {self.name!r} belongs to a different client than the session")
        return s

    def _event(self, event: dict[str, Any] | None, name: str, fields: dict[str, Any]) -> Event:
        if event is not None:
            if event.get("type", self.kind) != self.kind:
                raise ValueError(f"checkpoint {self.name!r} checks {self.kind} events, got {event['type']}")
            return Event({**event, "type": self.kind})
        return Event.build(self.kind, name, **fields)

    def __repr__(self) -> str:
        return f"<checkpoint {self.name}: {self.kind} senses {', '.join(self.sensors)}>"


class Checkpoint(_Checkpoint):
    """A checkpoint for the sync client."""

    def check(self, event: dict[str, Any] | None = None, name: str = "", *, session: Session | None = None, **fields: Any) -> Verdict:
        """Check an event here: ``cp.check(tool="pay", args={...})`` (``tool`` or ``name`` is the event's name)."""
        s = self._session(session, "with")
        name = name or fields.pop("tool", "") or ""
        return s.check(self._event(event, name, fields), sensors=self.sensors, checkpoint=self.name)


class AsyncCheckpoint(_Checkpoint):
    """A checkpoint for the async client."""

    async def check(self, event: dict[str, Any] | None = None, name: str = "", *, session: AsyncSession | None = None, **fields: Any) -> Verdict:
        s = self._session(session, "async with")
        name = name or fields.pop("tool", "") or ""
        return await s.check(self._event(event, name, fields), sensors=self.sensors, checkpoint=self.name)


def raise_blocked(verdict: Verdict) -> Any:
    """The default ``on_block``: raise ``DomeSteered`` or ``DomeBlocked``."""
    raise (DomeSteered if verdict.steered else DomeBlocked)(verdict)


def guard(client: Any, *, before: Checkpoint | AsyncCheckpoint | None = None, after: Checkpoint | AsyncCheckpoint | None = None, name: str | None = None,
          event: Callable[..., dict[str, Any]] | None = None, result_event: Callable[..., dict[str, Any]] | None = None,
          on_block: Callable[[Verdict], Any] = raise_blocked) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator: check a call before it runs and its result after; a blocked ``before`` skips the call."""

    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        tool = name or fn.__name__
        sig = inspect.signature(fn)

        def named(args: tuple, kwargs: dict) -> dict[str, Any]:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            return dict(bound.arguments)

        def call_fields(args: tuple, kwargs: dict) -> dict[str, Any]:
            return {k: v for k, v in event(*args, **kwargs).items() if k != "tool"} if event else {"args": named(args, kwargs)}

        def result_fields(result: Any, args: tuple, kwargs: dict) -> dict[str, Any]:
            fields = result_event(result, *args, **kwargs) if result_event else {"args": named(args, kwargs), "result": result}
            return {k: v for k, v in fields.items() if k != "tool"}

        async def maybe(x: Any) -> Any:
            return await x if inspect.isawaitable(x) else x

        @functools.wraps(fn)
        async def awrapper(*args: Any, **kwargs: Any) -> Any:
            if before is not None:
                v = await maybe(before.check(tool=tool, **call_fields(args, kwargs)))
                if v.blocked:
                    return on_block(v)
            result = await maybe(fn(*args, **kwargs))
            if after is not None:
                v = await maybe(after.check(tool=tool, **result_fields(result, args, kwargs)))
                if v.blocked:
                    return on_block(v)
            return result

        @functools.wraps(fn)
        def swrapper(*args: Any, **kwargs: Any) -> Any:
            if before is not None:
                v = cast(Verdict, before.check(tool=tool, **call_fields(args, kwargs)))
                if v.blocked:
                    return on_block(v)
            result = fn(*args, **kwargs)
            if after is not None:
                v = cast(Verdict, after.check(tool=tool, **result_fields(result, args, kwargs)))
                if v.blocked:
                    return on_block(v)
            return result

        is_async = inspect.iscoroutinefunction(fn) or isinstance(before or after, AsyncCheckpoint)
        return awrapper if is_async else swrapper

    return wrap


@dataclass
class Coverage:
    """Where each AP is sensed; ``gaps`` are (AP, kind) pairs the policy reads that no checkpoint senses."""

    placements: dict[str, list[str]] = field(default_factory=dict)  # AP -> checkpoint names
    gaps: list[tuple[str, str]] = field(default_factory=list)  # (AP, event kind)

    @property
    def complete(self) -> bool:
        return not self.gaps

    def __str__(self) -> str:
        lines = [f"{ap}: {', '.join(cps) or 'NOT SENSED ANYWHERE'}" for ap, cps in sorted(self.placements.items())]
        lines += [f"gap: {ap} is read on {kind} events but no checkpoint senses it there" for ap, kind in self.gaps]
        return "\n".join(lines)


def coverage(checkpoints: Iterable[_Checkpoint], policy: str | Path | dict[str, list[str]]) -> Coverage:
    """Compare checkpoints with the APs a policy reads (a policy path, or ``{ap: [kinds]}``)."""
    targets = policy if isinstance(policy, dict) else policy_targets(policy)
    cps = list(checkpoints)
    out = Coverage({ap: [c.name for c in cps if ap in c.sensors] for ap in targets})
    for ap, kinds in targets.items():
        for kind in kinds:
            if not any(ap in c.sensors and c.kind == kind for c in cps):
                out.gaps.append((ap, kind))
    return out
