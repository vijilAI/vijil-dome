"""Sensors: functions that say whether an AP holds on an event; None or an exception means could not tell."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import itertools
import json
import logging
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vijil_dome.frv.fingerprint import fingerprint_or_none
from vijil_dome.frv.models import EVENT_KINDS, Event

logger = logging.getLogger(__name__)

FAILED = "failed"
_LOADED = itertools.count()
_AP_NAME = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


@dataclass(frozen=True)
class Sensor:
    ap: str
    on: frozenset[str]
    fn: Callable[..., Any]
    takes_history: bool
    declared_fingerprint: str | None = None


def _takes_history(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    required = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]
    return len(required) >= 2


class SensorRegistry:
    """The sensors of one agent, by AP name. ``history`` is how many earlier events a sensor may read."""

    def __init__(self, history: int = 200, *, packages: Iterable[str] = ()) -> None:
        self._sensors: dict[str, Sensor] = {}
        self._fingerprints: dict[str, str | None] = {}
        self.history = history
        self.packages = tuple(packages)

    def sensor(
        self, ap: str, *, on: str | Iterable[str] = EVENT_KINDS, fingerprint: str | None = None
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator: register ``fn`` as the sensor for ``ap``, run on events of kind(s) ``on``.
        ``fingerprint`` declares the sensor's identity when its source cannot or should not be hashed."""

        def register(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.add(ap, fn, on=on, fingerprint=fingerprint)
            return fn

        return register

    def add(self, ap: str, fn: Callable[..., Any], *, on: str | Iterable[str] = EVENT_KINDS, fingerprint: str | None = None) -> None:
        kinds = frozenset([on] if isinstance(on, str) else on)
        if not kinds or not kinds <= set(EVENT_KINDS):
            raise ValueError(f"on must be some of {EVENT_KINDS}, got {sorted(kinds)}")
        if not _AP_NAME.match(ap):
            raise ValueError(f"{ap!r} is not a valid AP name")
        if ap in self._sensors:
            raise ValueError(f"a sensor for AP {ap!r} is already registered")
        self._sensors[ap] = Sensor(ap, kinds, fn, _takes_history(fn), fingerprint)

    def __contains__(self, ap: str) -> bool:
        return ap in self._sensors

    def __getitem__(self, ap: str) -> Sensor:
        return self._sensors[ap]

    @property
    def names(self) -> list[str]:
        return sorted(self._sensors)

    @property
    def reads_history(self) -> bool:
        return any(s.takes_history for s in self._sensors.values())

    @property
    def fingerprints(self) -> dict[str, str]:
        """The fingerprint of each sensor that has one, by AP name. Computed the first time they are asked for, after the
        sensors' modules have finished loading, so helpers defined below a sensor are included."""
        for ap, s in self._sensors.items():
            if ap not in self._fingerprints:
                self._fingerprints[ap] = s.declared_fingerprint or fingerprint_or_none(s.fn, packages=self.packages)
        return {ap: fp for ap, fp in sorted(self._fingerprints.items()) if fp}

    def _select(self, event: Event, only: Iterable[str] | None) -> list[Sensor]:
        if only is None:
            return [s for s in self._sensors.values() if event["type"] in s.on]
        names = list(only)
        unknown = [n for n in names if n not in self._sensors]
        if unknown:
            raise ValueError(f"no sensor registered for AP(s): {', '.join(unknown)}")
        return [self._sensors[n] for n in dict.fromkeys(names)]

    def read(self, event: Event, history: Sequence[Event] = (), only: Iterable[str] | None = None) -> dict[str, Any]:
        """Read ``{ap: True | False | "failed"}``: the kind's sensors, or exactly ``only``; async sensors need :meth:`aread`."""
        out: dict[str, Any] = {}
        for s in self._select(event, only):
            ap = s.ap
            try:
                held = s.fn(event, list(history)) if s.takes_history else s.fn(event)
            except Exception:  # noqa: BLE001 -- any failure is "could not tell", never false
                logger.warning("sensor for AP %r raised; reporting it as failed", ap, exc_info=True)
                out[ap] = FAILED
                continue
            if inspect.iscoroutine(held):
                held.close()
                logger.warning("sensor for AP %r is async; use aread() (or the async client). Reporting it as failed", ap)
                out[ap] = FAILED
                continue
            out[ap] = _reading(ap, held)
        return out

    async def aread(self, event: Event, history: Sequence[Event] = (), only: Iterable[str] | None = None) -> dict[str, Any]:
        """Like :meth:`read`, but a sensor may be ``async`` (to call a database or a model). All sensors run
        at once."""
        mine = self._select(event, only)

        async def one(s: Sensor) -> Any:
            try:
                held = s.fn(event, list(history)) if s.takes_history else s.fn(event)
                if inspect.isawaitable(held):
                    held = await held
            except Exception:  # noqa: BLE001
                logger.warning("sensor for AP %r raised; reporting it as failed", s.ap, exc_info=True)
                return FAILED
            return _reading(s.ap, held)

        results = await asyncio.gather(*(one(s) for s in mine))
        return {s.ap: r for s, r in zip(mine, results, strict=True)}


def _reading(ap: str, held: Any) -> Any:
    if isinstance(held, bool):
        return held
    if held is not None:
        logger.warning("sensor for AP %r returned %r, not a bool or None; reporting it as failed", ap, held)
    return FAILED


def load_sensors(sensors_dir: str | Path, policy: str | Path | None = None, *, registry: SensorRegistry | None = None) -> SensorRegistry:
    """Load a folder of ``<ap>.py`` sensors, running each file; with ``policy``, each sensor runs on the kinds its AP targets."""
    reg = registry if registry is not None else SensorRegistry()
    targets = policy_targets(policy) if policy else {}
    for path in sorted(Path(sensors_dir).glob("*.py")):
        ap = path.stem
        if targets and ap not in targets:
            logger.info("skipping %s: the policy has no AP of that name", path.name)
            continue
        spec = importlib.util.spec_from_file_location(f"_dome_sensor_{ap}_{next(_LOADED)}", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load sensor file {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        fn = getattr(module, ap, None)
        if not callable(fn):
            raise ImportError(f"{path.name} must define a function named {ap!r}")
        reg.add(ap, fn, on=targets.get(ap, EVENT_KINDS))
    return reg


def policy_targets(policy: str | Path) -> dict[str, list[str]]:
    """AP name -> event kinds it targets, from a policy document (JSON or YAML)."""
    text = Path(policy).read_text()
    try:
        doc = json.loads(text)
    except ValueError:
        import yaml

        doc = yaml.safe_load(text)
    return {a["name"]: list(a.get("target") or EVENT_KINDS) for a in doc.get("aps", [])}
