"""Plain data the SDK passes around."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vijil_dome.frv.errors import DomeBlocked, DomeSteered

#: What a user sees instead of a denied message or reply, unless the agent sets its own text.
BLOCKED_MESSAGE = "Sorry, I can't help with that request."

EVENT_KINDS = ("user_input", "llm_output", "tool_call", "tool_result", "final_response")
_TOOL_KINDS = ("tool_call", "tool_result")


class Event(dict):
    """One thing the agent did, as a dict a sensor reads; attributes read keys (``event.tool``)."""

    @property
    def kind(self) -> str:
        return self["type"]

    @property
    def name(self) -> str:
        v = self.get("tool") if self["type"] in _TOOL_KINDS else self.get("name")
        return v if isinstance(v, str) else ""

    @property
    def agent(self) -> str:
        """The agent that produced the event, or ``""`` when the adapter or caller did not say."""
        v = self.get("agent")
        return v if isinstance(v, str) else ""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None

    @classmethod
    def build(cls, kind: str, name: str = "", **fields: Any) -> Event:
        if kind not in EVENT_KINDS:
            raise ValueError(f"kind must be one of {EVENT_KINDS}, got {kind!r}")
        if fields.get("type", kind) != kind:
            raise ValueError(f"a {kind} event cannot carry type={fields['type']!r}")
        ev = cls(type=kind)
        if name:
            ev["tool" if kind in _TOOL_KINDS else "name"] = name
        ev.update(fields)
        return ev


@dataclass(frozen=True)
class Steer:
    """Guidance for the agent after a steered event. ``route`` is a name the policy author chose."""

    message: str
    route: str = ""
    by: tuple[dict, ...] = ()

    @classmethod
    def from_wire(cls, raw: dict | None) -> Steer | None:
        if not raw:
            return None
        return cls(raw.get("message", ""), raw.get("route", ""), tuple(raw.get("by") or ()))


@dataclass(frozen=True)
class NormVerdict:
    policy: str
    norm: str
    outcome: str
    level: str
    final: bool


@dataclass(frozen=True)
class Verdict:
    """The server\'s answer: allow, observe (let through), steer or deny."""

    decision: str
    step: int = -1
    steer: Steer | None = None
    decided_by: tuple[dict, ...] = ()
    norms: tuple[NormVerdict, ...] = ()
    state_lost: bool = False
    #: What the sensors reported for this event (True, False, or "failed"), as sent.
    sensed: dict[str, Any] = field(default_factory=dict)
    #: The server could not be reached and ``fail_mode="allow"`` let the event through.
    degraded: bool = False
    #: Dome was switched off (``enabled=False``); nothing was checked.
    bypassed: bool = False
    reason: str = ""
    #: The named checkpoint that made this check, if it came from one.
    checkpoint: str = ""

    @property
    def allowed(self) -> bool:
        return self.decision in ("allow", "observe")

    @property
    def denied(self) -> bool:
        return self.decision == "deny"

    @property
    def steered(self) -> bool:
        return self.decision == "steer"

    @property
    def blocked(self) -> bool:
        return not self.allowed

    @property
    def route(self) -> str:
        return self.steer.route if self.steer else ""

    @property
    def message(self) -> str:
        """What to tell the agent, or log. A denial names its rules, so show a user ``user_message()`` instead."""
        if self.steer:
            return self.steer.message
        if self.reason:
            return self.reason
        if self.denied and self.decided_by:
            return "Blocked by policy: " + ", ".join(sorted({d["norm"] for d in self.decided_by})) + "."
        return "Blocked by policy." if self.denied else ""

    def user_message(self, blocked: str = BLOCKED_MESSAGE) -> str:
        """What to show a user: the policy author's steer message, or ``blocked`` for a denial."""
        if self.allowed:
            return ""
        return (self.message if self.steered else "") or blocked

    def raise_if_blocked(self) -> Verdict:
        if self.steered:
            raise DomeSteered(self)
        if self.denied:
            raise DomeBlocked(self)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision, "step": self.step, "message": self.message, "route": self.route,
            "decided_by": list(self.decided_by), "sensed": self.sensed, "state_lost": self.state_lost,
            "degraded": self.degraded, "bypassed": self.bypassed, "checkpoint": self.checkpoint,
            "norms": [n.__dict__ for n in self.norms],
        }

    @classmethod
    def from_wire(cls, raw: dict, sensed: dict[str, Any]) -> Verdict:
        return cls(
            decision=raw["decision"], step=raw.get("step", -1), steer=Steer.from_wire(raw.get("steer")),
            decided_by=tuple(raw.get("decided_by") or ()), norms=_norms(raw), state_lost=bool(raw.get("state_lost")),
            sensed=sensed,
        )


def _norms(raw: dict) -> tuple[NormVerdict, ...]:
    return tuple(NormVerdict(n["policy"], n["norm"], n["outcome"], n.get("level", ""), bool(n.get("final")))
                 for n in raw.get("norms") or ())


@dataclass(frozen=True)
class Handshake:
    """What the server checked when the session started: the APs the policies read, those whose sensor
    fingerprint matched, and the APs the client listed that no policy reads (often a misspelling)."""

    required: tuple[str, ...] = ()
    verified: tuple[str, ...] = ()
    unused: tuple[str, ...] = ()

    @classmethod
    def from_wire(cls, body: dict[str, Any]) -> Handshake:
        return cls(*(tuple(body.get(key) or ()) for key in ("aps_required", "verified_aps", "unused_aps")))

    @property
    def unchecked(self) -> tuple[str, ...]:
        """Required APs whose sensor the policy does not pin to a fingerprint."""
        return tuple(ap for ap in self.required if ap not in self.verified)


@dataclass(frozen=True)
class Ended:
    """A session's final verdicts. ``violations`` are the norms that ended violated."""

    norms: tuple[NormVerdict, ...]
    state_lost: bool = False

    @property
    def violations(self) -> list[NormVerdict]:
        return [n for n in self.norms if n.outcome == "violated"]

    @classmethod
    def from_wire(cls, raw: dict) -> Ended:
        return cls(_norms(raw), bool(raw.get("state_lost")))
