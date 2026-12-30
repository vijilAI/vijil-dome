"""What a coding agent's policy checks need on each machine: the hook runner, its libraries, the sensors and the names of their facts."""

from __future__ import annotations

import ast
import inspect
import json
import re
import shutil
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path, PureWindowsPath
from typing import Any

import yaml

from vijil_dome.frv.claude_code import CHECK_SECONDS, HISTORY
from vijil_dome.frv.pin import PinError, pin_sensors
from vijil_dome.frv.sensors import Sensor, SensorRegistry, load_sensors, policy_targets

HOOK_SECONDS = CHECK_SECONDS + 3
_CHECKED_EVENTS = {"user_input", "tool_call", "tool_result", "final_response"}
_RUNNER_MODULES = ("__init__", "checkpoints", "claude_code", "client", "errors", "fingerprint", "models", "sensors", "session", "transport")
_RUNNER_LIBRARIES = ("httpx", "typing_extensions")
_RUN = '''import sys
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("Your company's policy check needs python3 to be version 3.11 or later. Please ask your IT team to update it.")

sys.path.insert(0, str(Path(__file__).parent / "lib"))
from vijil_dome.frv.{runner} import main  # noqa: E402

raise SystemExit(main())
'''


class BundleError(ValueError):
    """The checks cannot be built from what was given."""


@dataclass(frozen=True)
class Target:
    server: str
    agent: str
    unreachable: str
    python: str
    ca_file: str | None = None
    history: int = HISTORY

    def __post_init__(self) -> None:
        if self.python != "python3" and not _is_absolute(self.python):
            raise BundleError(f"{self.python!r} is neither an absolute path nor python3")
        if self.ca_file and not _is_absolute(self.ca_file):
            raise BundleError(f"{self.ca_file!r} is not an absolute path")


def _is_absolute(path: str) -> bool:
    return Path(path).is_absolute() or PureWindowsPath(path).is_absolute()


def write_bundle(folder: Path, facts: list[dict[str, Any]], sensors: Path, runner: str) -> None:
    """Write ``policy/`` and ``runtime/`` to ``folder``; ``runner`` is the module that answers this agent's hooks."""
    libraries = _with_requirements(_RUNNER_LIBRARIES)
    (folder / "policy" / "sensors").mkdir(parents=True)
    write_json(folder / "policy" / "facts.json", {"aps": facts})
    for fact in facts:
        shutil.copy(sensors / f"{fact['name']}.py", folder / "policy" / "sensors")
    _copy_runner(folder / "runtime", runner, libraries)


def hook_args(target: Target, root: str, state: str) -> list[str]:
    options = {
        "--server": target.server,
        "--agent": target.agent,
        "--sensors": f"{root}/policy/sensors",
        "--facts": f"{root}/policy/facts.json",
        "--state": state,
        "--unreachable": target.unreachable,
        "--history": str(target.history),
    }
    if target.ca_file:
        options["--ca-file"] = target.ca_file
    # -I: without it, Python also imports from the person's project, which could then replace the runner
    return ["-I", f"{root}/runtime/run.py", *(part for option in options.items() for part in option)]


def read_facts(policy: Path, sensors: Path) -> list[dict[str, Any]]:
    """Each fact's name and the events it reads: all a laptop may know of the policy."""
    aps = yaml.safe_load(policy.read_text()).get("aps", [])
    remote = [ap["name"] for ap in aps if ap.get("kind", "python") != "python"]
    if remote:
        raise BundleError(f"{', '.join(remote)} cannot be checked on laptops, and the server refuses sessions under a rule that uses such a fact: publish the policy with a Python sensor for each")
    unpinned = [ap["name"] for ap in aps if not ap.get("sensor_digest")]
    if unpinned:
        raise BundleError(f"the policy has no sensor digest for {', '.join(unpinned)}: publish it with sensor digests, or pin a local copy with vijil_dome.frv.pin")
    targets = policy_targets(policy)
    unread = [name for name, target in targets.items() if _CHECKED_EVENTS.isdisjoint(target)]
    if unread:
        raise BundleError(f"{', '.join(unread)} would never be checked, since no hook reports its events: target at least one of {', '.join(sorted(_CHECKED_EVENTS))}")
    registry = load_sensors(sensors, policy, registry=SensorRegistry())
    for ap in aps:
        if ap["name"] in registry:
            _refuse_what_laptops_cannot_run(registry[ap["name"]], sensors / f"{ap['name']}.py")
    try:
        pinned = pin_sensors(policy, registry, write=False)
    except PinError as exc:
        raise BundleError(str(exc)) from exc
    if pinned.changed:
        raise BundleError(f"these sensors are not the ones the policy was signed with, so the server would refuse them: {', '.join(pinned.changed)}")
    return [{"name": name, "target": target} for name, target in targets.items()]


def _refuse_what_laptops_cannot_run(sensor: Sensor, file: Path) -> None:
    if inspect.iscoroutinefunction(sensor.fn):
        raise BundleError(f"{file.name} is async, which the hook runner cannot run: write it as a plain function")
    missing = sorted(_imports(file) - sys.stdlib_module_names)
    if missing:
        raise BundleError(f"{file.name} imports {', '.join(missing)}, which laptops may not have: use only Python's standard library")


def _imports(file: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(file.read_bytes())):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add("." * node.level + (node.module or "").split(".")[0])
    return names


def _copy_runner(runtime: Path, runner: str, libraries: list[metadata.Distribution]) -> None:
    package = runtime / "lib" / "vijil_dome"
    (package / "frv").mkdir(parents=True)
    (package / "__init__.py").touch()
    for module in {*_RUNNER_MODULES, runner}:
        shutil.copy(Path(__file__).parent / f"{module}.py", package / "frv")
    for library in libraries:
        _copy_library(library, runtime / "lib")
    (runtime / "run.py").write_text(_RUN.format(runner=runner))


def _with_requirements(names: tuple[str, ...]) -> list[metadata.Distribution]:
    """The installed distributions of these names and of everything they need; a requirement for another Python is not installed."""
    found: dict[str, metadata.Distribution] = {}
    waiting = list(names)
    while waiting:
        name = waiting.pop().lower().replace("_", "-")
        if name in found:
            continue
        try:
            found[name] = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        if not found[name].files:
            raise BundleError(f"{name} was installed without a list of its files, so it cannot be copied: run this in a virtual environment where pip installed vijil-dome")
        waiting += [re.split(r"[^\w.-]", line, maxsplit=1)[0] for line in found[name].requires or [] if "extra ==" not in line]
    return list(found.values())


def _copy_library(library: metadata.Distribution, lib: Path) -> None:
    for file in library.files or []:
        if ".." in file.parts or "__pycache__" in file.parts:
            continue
        (lib / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(str(library.locate_file(file)), lib / file)


def write_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n")
