"""LangGraph glue: place checkpoints on nodes and route on the verdict. Imports no LangGraph."""

from __future__ import annotations

import asyncio
import inspect
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from vijil_dome.frv.errors import SessionEnded
from vijil_dome.frv.client import AsyncDomeNormsClient, DomeNormsClient
from vijil_dome.frv.models import Ended, Verdict
from vijil_dome.frv.session import AsyncSession, Session

State = Mapping[str, Any]
ToEvent = Callable[[State], Any]  # Event | dict | None (or an awaitable of one, for the async guard)


def thread_id(config: Mapping[str, Any] | None) -> str:
    """The LangGraph thread (``config["configurable"]["thread_id"]``): one Dome session per thread."""
    tid = ((config or {}).get("configurable") or {}).get("thread_id")
    if not tid:
        raise ValueError("invoke the graph with config={'configurable': {'thread_id': ...}}, or pass session_id= to the guard")
    return str(tid)


def steer_as_user_message(verdict: Verdict, state: State) -> dict[str, Any]:
    """Add the steer message to ``state["messages"]`` as a user turn, so the LLM reads it next."""
    return {"messages": [("user", f"[Policy] {verdict.message}")]}


def steer_as_tool_message(verdict: Verdict, state: State) -> dict[str, Any]:
    """Answer each pending tool call with the steer message, as the tool's error result."""
    from langchain_core.messages import ToolMessage

    calls = getattr(state["messages"][-1], "tool_calls", None) or []
    return {"messages": [ToolMessage(f"[Policy] {verdict.message}", tool_call_id=c["id"], status="error") for c in calls]}


def tagged(event: Any, agent: str | None) -> Any:
    """``event`` with the agent that produced it, unless it already names one."""
    return {**event, "agent": agent} if agent and event is not None and "agent" not in event else event


def _config_caller(fn: Callable[..., Any]) -> Callable[[State, Any], Any]:
    param = inspect.signature(fn).parameters.get("config")
    if param is None:
        return lambda state, config: fn(state)
    if param.kind is inspect.Parameter.POSITIONAL_ONLY:
        return lambda state, config: fn(state, config)
    return lambda state, config: fn(state, config=config)


def _require_events(before: Any, before_event: Any, after: Any, after_event: Any) -> None:
    if before is not None and before_event is None:
        raise ValueError("a before checkpoint needs before_event")
    if after is not None and after_event is None:
        raise ValueError("an after checkpoint needs after_event")


@dataclass
class _Gate:
    """Serializes starting one thread's session; dropped when its last holder or waiter is done."""

    lock: Any
    users: int = 0


class _Guard:
    """What the sync and async guards share: the state each verdict leaves, and the router."""

    def __init__(self, session_id: Callable[[Mapping[str, Any] | None], str]) -> None:
        self._session_id = session_id
        self._placements: list[dict[str, Any]] = []
        self._gates: dict[str, _Gate] = {}

    @staticmethod
    def _update(verdict: Verdict, state: State, key: str, hook: Callable[[Verdict, State], dict[str, Any]] | None = None,
                *, on_any_block: bool = False, checked: bool = True) -> dict[str, Any]:
        prev = state.get(key) or {}
        out = verdict.to_dict()
        carried = checked is False or not verdict.allowed
        out["steers"] = (int(prev.get("steers", 0)) if carried else 0) + int(verdict.steered)
        out["blocks"] = (int(prev.get("blocks", 0)) if carried else 0) + int(verdict.blocked)
        update: dict[str, Any] = {key: out}
        if hook and (verdict.blocked if on_any_block else verdict.steered):
            update.update(hook(verdict, state))
        return update

    def _release(self, thread: str, gate: _Gate) -> None:
        gate.users -= 1
        if gate.users == 0 and self._gates.get(thread) is gate:
            del self._gates[thread]

    def _record(self, node: str, phase: str, cp: Any) -> None:
        self._placements.append({"node": node, "phase": phase, "checkpoint": cp.name, "kind": cp.kind, "sensors": list(cp.sensors)})

    def placements(self) -> list[dict[str, Any]]:
        """What is installed where: ``{node, phase (before/after/guard), checkpoint, kind, sensors}`` each."""
        return list(self._placements)

    def router(self, *, allow: str, steer: str | None = None, deny: str | None = None,
               routes: Mapping[str, str] | None = None, max_steers: int = 3, max_blocks: int | None = None,
               give_up: str | None = None, key: str = "dome") -> Callable[[State], str]:
        """Conditional edge after the guard; ``routes`` maps a policy's route to a node, and a run past
        ``max_steers`` or ``max_blocks`` goes to ``give_up`` (default ``deny``)."""
        routes = dict(routes or {})
        stop = give_up or deny

        def route(state: State) -> str:
            v = state.get(key)
            if v is None:
                raise RuntimeError(f"state has no {key!r} verdict; add it to the graph's state schema")
            decision = v.get("decision", "allow")
            if decision in ("allow", "observe"):
                return allow
            if max_blocks is not None and v.get("blocks", 1) > max_blocks:
                target = stop
            elif decision == "steer" and v.get("steers", 1) <= max_steers:
                target = routes.get(v.get("route", "")) or steer
            elif decision == "steer":
                target = stop
            else:
                target = deny
            if target is None:
                raise RuntimeError(f"event was {decision} but the router has nowhere to send it")
            return target

        return route


class DomeGuard(_Guard):
    """Holds one Dome session per graph thread and builds the guard node and router (sync graphs)."""

    def __init__(self, client: DomeNormsClient, *, session_id: Callable[[Mapping[str, Any] | None], str] = thread_id) -> None:
        super().__init__(session_id)
        self.client = client
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def session(self, config: Mapping[str, Any] | None = None) -> Session:
        thread = self._session_id(config)
        with self._lock:
            current = self._sessions.get(thread)
            if current is not None and not current.expired:
                return current
            gate = self._gates.setdefault(thread, _Gate(threading.Lock()))
            gate.users += 1
        try:
            with gate.lock:
                with self._lock:
                    current = self._sessions.get(thread)
                if current is None or current.expired:
                    current = self.client.start_session(None if current else thread)
                    with self._lock:
                        self._sessions[thread] = current
                return current
        finally:
            with self._lock:
                self._release(thread, gate)

    def end(self, config: Mapping[str, Any] | None = None) -> Ended | None:
        """End this thread's session (call when the conversation is over) and return the final verdicts."""
        thread = self._session_id(config)
        with self._lock:
            s = self._sessions.get(thread)
        if s is None:
            return None
        try:
            ended: Ended | None = s.end()
        except SessionEnded:
            ended = None
        with self._lock:
            self._sessions.pop(thread, None)
        return ended

    def node(self, to_event: ToEvent, *, checkpoint: Any = None, name: str = "dome", key: str = "dome", agent: str | None = None,
             on_steer: Callable[[Verdict, State], dict[str, Any]] | None = None) -> Callable[..., dict[str, Any]]:
        """A node that checks ``to_event(state)`` (None skips) and writes the verdict to ``state[key]``."""
        if checkpoint is not None:
            self._record(name, "guard", checkpoint)

        # LangGraph passes the run config only to a parameter named `config`.
        def dome_node(state, config=None):  # noqa: ANN001, ANN202
            event = tagged(to_event(state), agent)
            if event is None:
                return self._update(Verdict("allow"), state, key, checked=False)
            session = self.session(config)
            verdict = checkpoint.check(event, session=session) if checkpoint is not None else session.check(event)
            return self._update(verdict, state, key, on_steer)

        return dome_node

    def wrap(self, fn: Callable[..., Any], *, before: Any = None, after: Any = None, before_event: ToEvent | None = None,
             after_event: Callable[[State, Any], Any] | None = None, name: str | None = None, key: str = "dome", agent: str | None = None,
             on_block: Callable[[Verdict, State], dict[str, Any]] | None = None) -> Callable[..., dict[str, Any]]:
        """Check the pending call before ``fn`` and its update after; a held-back check drops ``fn``'s result."""
        node_name = name or str(getattr(fn, "__name__", "node"))
        hook = on_block or steer_as_tool_message
        _require_events(before, before_event, after, after_event)
        call_node = _config_caller(fn)
        if before is not None:
            self._record(node_name, "before", before)
        if after is not None:
            self._record(node_name, "after", after)

        def wrapped(state, config=None):  # noqa: ANN001, ANN202
            session = self.session(config)
            verdict: Verdict | None = None
            if before is not None and (ev := tagged(before_event(state), agent) if before_event else None) is not None:
                verdict = before.check(ev, session=session)
                if verdict.blocked:
                    return self._update(verdict, state, key, hook, on_any_block=True)
            update = dict(call_node(state, config) or {})
            if after is not None and (ev := tagged(after_event(state, update), agent) if after_event else None) is not None:
                after_verdict = after.check(ev, session=session)
                if after_verdict.blocked:
                    return self._update(after_verdict, state, key, hook, on_any_block=True)
                verdict = after_verdict
            return {**update, **self._update(verdict or Verdict("allow"), state, key, checked=verdict is not None)}

        return wrapped


class AsyncDomeGuard(_Guard):
    """:class:`DomeGuard` for ``async`` graphs (``ainvoke``/``astream``) and an :class:`AsyncDomeNormsClient`."""

    def __init__(self, client: AsyncDomeNormsClient, *, session_id: Callable[[Mapping[str, Any] | None], str] = thread_id) -> None:
        super().__init__(session_id)
        self.client = client
        self._sessions: dict[str, AsyncSession] = {}

    async def session(self, config: Mapping[str, Any] | None = None) -> AsyncSession:
        thread = self._session_id(config)
        current = self._sessions.get(thread)
        if current is not None and not current.expired:
            return current
        gate = self._gates.setdefault(thread, _Gate(asyncio.Lock()))
        gate.users += 1
        try:
            async with gate.lock:
                current = self._sessions.get(thread)
                if current is None or current.expired:
                    current = await self.client.start_session(None if current else thread)
                    self._sessions[thread] = current
                return current
        finally:
            self._release(thread, gate)

    async def end(self, config: Mapping[str, Any] | None = None) -> Ended | None:
        thread = self._session_id(config)
        s = self._sessions.get(thread)
        if s is None:
            return None
        try:
            ended: Ended | None = await s.end()
        except SessionEnded:
            ended = None
        self._sessions.pop(thread, None)
        return ended

    def node(self, to_event: ToEvent, *, checkpoint: Any = None, name: str = "dome", key: str = "dome", agent: str | None = None,
             on_steer: Callable[[Verdict, State], dict[str, Any]] | None = None) -> Callable[..., Any]:
        """Like :meth:`DomeGuard.node`; the node is a coroutine. ``to_event`` may be ``async`` too."""
        if checkpoint is not None:
            self._record(name, "guard", checkpoint)

        async def dome_node(state, config=None):  # noqa: ANN001, ANN202
            event = to_event(state)
            if inspect.isawaitable(event):
                event = await event
            event = tagged(event, agent)
            if event is None:
                return self._update(Verdict("allow"), state, key, checked=False)
            session = await self.session(config)
            verdict = await checkpoint.check(event, session=session) if checkpoint is not None else await session.check(event)
            return self._update(verdict, state, key, on_steer)

        return dome_node

    def wrap(self, fn: Callable[..., Any], *, before: Any = None, after: Any = None, before_event: ToEvent | None = None,
             after_event: Callable[[State, Any], Any] | None = None, name: str | None = None, key: str = "dome", agent: str | None = None,
             on_block: Callable[[Verdict, State], dict[str, Any]] | None = None) -> Callable[..., Any]:
        """Like :meth:`DomeGuard.wrap`; the node is a coroutine, and ``fn`` and the event builders may be ``async``."""
        node_name = name or str(getattr(fn, "__name__", "node"))
        hook = on_block or steer_as_tool_message
        _require_events(before, before_event, after, after_event)
        call_node = _config_caller(fn)
        if before is not None:
            self._record(node_name, "before", before)
        if after is not None:
            self._record(node_name, "after", after)

        async def maybe(x: Any) -> Any:
            return await x if inspect.isawaitable(x) else x

        async def wrapped(state, config=None):  # noqa: ANN001, ANN202
            session = await self.session(config)
            verdict: Verdict | None = None
            if before is not None and (ev := tagged(await maybe(before_event(state)), agent) if before_event else None) is not None:
                verdict = await before.check(ev, session=session)
                if verdict.blocked:
                    return self._update(verdict, state, key, hook, on_any_block=True)
            update = dict(await maybe(call_node(state, config)) or {})
            if after is not None and (ev := tagged(await maybe(after_event(state, update)), agent) if after_event else None) is not None:
                after_verdict = await after.check(ev, session=session)
                if after_verdict.blocked:
                    return self._update(after_verdict, state, key, hook, on_any_block=True)
                verdict = after_verdict
            return {**update, **self._update(verdict or Verdict("allow"), state, key, checked=verdict is not None)}

        return wrapped
