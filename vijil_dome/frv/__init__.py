"""Formal runtime verification: sensors label facts on events, the norm server checks them against a policy."""

from vijil_dome.frv.client import AsyncDomeNormsClient, DomeNormsClient
from vijil_dome.frv.errors import (
    ApiError,
    DomeBlocked,
    DomeNormsError,
    DomeSteered,
    MissingSensors,
    SensorMismatch,
    ServerUnavailable,
    SessionEnded,
)
from vijil_dome.frv.checkpoints import AsyncCheckpoint, Checkpoint, Coverage, NoActiveSession, coverage
from vijil_dome.frv.fingerprint import fingerprint
from vijil_dome.frv.models import Ended, Event, Handshake, NormVerdict, Steer, Verdict
from vijil_dome.frv.sensors import Sensor, SensorRegistry, load_sensors, policy_targets
from vijil_dome.frv.session import AsyncSession, Session, new_session_id

__all__ = [
    "ApiError", "AsyncCheckpoint", "AsyncDomeNormsClient", "AsyncSession", "Checkpoint", "Coverage", "NoActiveSession", "DomeBlocked", "DomeNormsClient", "DomeNormsError", "DomeSteered", "Ended", "Event",
    "Handshake", "MissingSensors", "NormVerdict", "Sensor", "SensorMismatch", "SensorRegistry", "ServerUnavailable", "Session",
    "SessionEnded", "Steer", "Verdict", "coverage", "fingerprint", "load_sensors", "new_session_id", "policy_targets",
]
