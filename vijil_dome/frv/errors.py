"""Errors the SDK raises. Every one is a :class:`DomeNormsError`."""

from __future__ import annotations


class DomeNormsError(Exception):
    """Base class."""


class ServerUnavailable(DomeNormsError):
    """The norm server could not be reached, or kept failing after retries."""


class ApiError(DomeNormsError):
    """The server refused a request. ``code`` is the server's error code, ``status`` the HTTP status."""

    def __init__(self, status: int, code: str, message: str, body: dict | None = None) -> None:
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message, self.body = status, code, message, body or {}
        self.after_retry = False


class MissingSensors(DomeNormsError):
    """The policy reads APs this agent has no sensor for. ``aps`` lists them."""

    def __init__(self, aps: list[str]) -> None:
        super().__init__(f"no sensor for AP(s) the policy needs: {', '.join(aps)}")
        self.aps = aps


class SensorMismatch(DomeNormsError):
    """These sensors are not the ones the policy was written against. ``aps`` lists them."""

    def __init__(self, aps: list[str]) -> None:
        super().__init__(
            f"sensor(s) differ from the ones the policy was written against: {', '.join(aps)} "
            "(if the code is unchanged, check that SensorRegistry(packages=...) matches the --package used to pin)"
        )
        self.aps = aps


class SessionEnded(ApiError):
    """The session has ended (or expired). Start a new one."""


class DomeBlocked(DomeNormsError):
    """An event was denied. ``verdict`` has the details."""

    def __init__(self, verdict) -> None:  # noqa: ANN001
        super().__init__(verdict.message or "blocked by policy")
        self.verdict = verdict


class DomeSteered(DomeBlocked):
    """An event was steered: held back, with guidance for the agent in ``verdict.steer``."""
