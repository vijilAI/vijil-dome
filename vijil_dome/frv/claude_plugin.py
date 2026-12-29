"""Build the plugin that makes a company's Claude Code follow a policy: a marketplace folder plus the managed settings that require it."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path, PureWindowsPath
from typing import Any

import yaml

from vijil_dome.frv.claude_code import CHECK_SECONDS, HISTORY, positive
from vijil_dome.frv.pin import PinError, pin_sensors
from vijil_dome.frv.sensors import Sensor, SensorRegistry, load_sensors, policy_targets

HOOKS = ("UserPromptSubmit", "PreToolUse", "PostToolUse", "PostToolUseFailure", "Stop")
_HOOK_SECONDS = CHECK_SECONDS + 3
_CHECKED_EVENTS = {"user_input", "tool_call", "tool_result", "final_response"}
_FIRST_VERSION_WITH_ON_FAILURE = "2.1.295"  # an older Claude Code runs the action when a hook crashes
_ON_CRASH = {"block": "block", "allow": "continue"}
_RUNNER_MODULES = ("__init__", "checkpoints", "claude_code", "client", "errors", "fingerprint", "models", "sensors", "session", "transport")
_RUNNER_LIBRARIES = ("httpx", "typing_extensions")
_NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_ANTHROPIC_NAME = re.compile(r"(claude|anthropics?|cc-plugin)(-|$)")
_VERSION = re.compile(r"\d+\.\d+\.\d+")
_GITHUB_REPO = re.compile(r"[\w.-]+/[\w.-]+")
_RUN = '''import sys
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("Your company's policy check needs python3 to be version 3.11 or later. Please ask your IT team to update it.")

sys.path.insert(0, str(Path(__file__).parent / "lib"))
from vijil_dome.frv.claude_code import main  # noqa: E402

raise SystemExit(main())
'''


class PluginError(ValueError):
    """The plugin cannot be built from what was given."""


@dataclass(frozen=True)
class Labels:
    """What people see. ``name`` and ``marketplace`` are permanent IDs; the rest can change in any version."""

    name: str
    marketplace: str
    owner: str
    version: str
    display_name: str
    description: str
    category: str = "security"
    tags: tuple[str, ...] = field(default=("policy",))

    def __post_init__(self) -> None:
        for value in (self.name, self.marketplace):
            if not _NAME.fullmatch(value):
                raise PluginError(f"{value!r} is not a usable name: use lowercase letters, digits and single hyphens")
            if _ANTHROPIC_NAME.match(value):
                raise PluginError(f"{value!r} is refused by Claude Code: names that start like Anthropic's own are reserved")
        if not _VERSION.fullmatch(self.version):
            raise PluginError(f"{self.version!r} is not a version such as 1.0.0")

    @property
    def plugin_id(self) -> str:
        return f"{self.name}@{self.marketplace}"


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
            raise PluginError(f"{self.python!r} is neither an absolute path nor python3")
        if self.ca_file and not _is_absolute(self.ca_file):
            raise PluginError(f"{self.ca_file!r} is not an absolute path")


def _is_absolute(path: str) -> bool:
    return Path(path).is_absolute() or PureWindowsPath(path).is_absolute()


def build(out: Path, policy: Path, sensors: Path, labels: Labels, target: Target, source: str) -> Path:
    """Add the plugin to the marketplace in ``out`` and return its folder. A released version is never overwritten."""
    plugin = out / "plugins" / labels.name
    if _released_version(plugin) == labels.version:
        raise PluginError(f"{labels.name} {labels.version} already exists: laptops update only when the version changes, so give a new --version")
    listing, settings = out / ".claude-plugin" / "marketplace.json", out / "rollout" / "managed-settings.json"
    marketplace = _marketplace(labels, _read_json(listing))
    facts = _facts(policy, sensors)
    shutil.rmtree(plugin, ignore_errors=True)
    _write_json(plugin / "hooks" / "hooks.json", {"hooks": {name: [{"hooks": [_hook(target)]}] for name in HOOKS}})
    _write_json(plugin / "policy" / "facts.json", {"aps": facts})
    (plugin / "policy" / "sensors").mkdir()
    for fact in facts:
        shutil.copy(sensors / f"{fact['name']}.py", plugin / "policy" / "sensors")
    _copy_runner(plugin / "runtime")
    _write_json(listing, marketplace)
    _write_json(settings, _keep_enabled(managed_settings(labels, source), _read_json(settings)))
    _write_json(plugin / ".claude-plugin" / "plugin.json", _manifest(labels))  # last, so a build that failed can be repeated
    return plugin


def managed_settings(labels: Labels, source: str) -> dict[str, Any]:
    """The settings an admin deploys: they install the plugin, keep it on, make a scripted run wait for it, and refuse what could get around it: a Claude Code too old to enforce it, and people's own hooks."""
    return {
        "extraKnownMarketplaces": {labels.marketplace: {"source": _source(source), "autoUpdate": True}},
        "enabledPlugins": {labels.plugin_id: True},
        "requiredMinimumVersion": _FIRST_VERSION_WITH_ON_FAILURE,
        "allowManagedHooksOnly": True,
        "env": {"CLAUDE_CODE_SYNC_PLUGIN_INSTALL": "1"},
    }


def _keep_enabled(settings: dict[str, Any], earlier: dict[str, Any]) -> dict[str, Any]:
    return {**settings, "enabledPlugins": {**earlier.get("enabledPlugins", {}), **settings["enabledPlugins"]}}


def _source(source: str) -> dict[str, str]:
    if Path(source).is_absolute():
        return {"source": "directory", "path": source}
    if _GITHUB_REPO.fullmatch(source):
        return {"source": "github", "repo": source}
    return {"source": "git", "url": source}


def _released_version(plugin: Path) -> str | None:
    return _read_json(plugin / ".claude-plugin" / "plugin.json").get("version")


def _facts(policy: Path, sensors: Path) -> list[dict[str, Any]]:
    """Each fact's name and the events it reads: all a laptop may know of the policy."""
    aps = yaml.safe_load(policy.read_text()).get("aps", [])
    remote = [ap["name"] for ap in aps if ap.get("kind", "python") != "python"]
    if remote:
        raise PluginError(f"{', '.join(remote)} cannot be checked on laptops, and the server refuses sessions under a rule that uses such a fact: publish the policy with a Python sensor for each")
    unpinned = [ap["name"] for ap in aps if not ap.get("sensor_digest")]
    if unpinned:
        raise PluginError(f"the policy has no sensor digest for {', '.join(unpinned)}: publish it with sensor digests, or pin a local copy with vijil_dome.frv.pin")
    targets = policy_targets(policy)
    unread = [name for name, target in targets.items() if _CHECKED_EVENTS.isdisjoint(target)]
    if unread:
        raise PluginError(f"{', '.join(unread)} would never be checked, since Claude Code has no hook for its events: target at least one of {', '.join(sorted(_CHECKED_EVENTS))}")
    registry = load_sensors(sensors, policy, registry=SensorRegistry())
    for ap in aps:
        if ap["name"] in registry:
            _refuse_what_laptops_cannot_run(registry[ap["name"]], sensors / f"{ap['name']}.py")
    try:
        pinned = pin_sensors(policy, registry, write=False)
    except PinError as exc:
        raise PluginError(str(exc)) from exc
    if pinned.changed:
        raise PluginError(f"these sensors are not the ones the policy was signed with, so the server would refuse them: {', '.join(pinned.changed)}")
    return [{"name": name, "target": target} for name, target in targets.items()]


def _refuse_what_laptops_cannot_run(sensor: Sensor, file: Path) -> None:
    if inspect.iscoroutinefunction(sensor.fn):
        raise PluginError(f"{file.name} is async, which the plugin cannot run: write it as a plain function")
    missing = sorted(_imports(file) - sys.stdlib_module_names)
    if missing:
        raise PluginError(f"{file.name} imports {', '.join(missing)}, which laptops may not have: use only Python's standard library")


def _imports(file: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(file.read_bytes())):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add("." * node.level + (node.module or "").split(".")[0])
    return names


def _marketplace(labels: Labels, earlier: dict[str, Any]) -> dict[str, Any]:
    """The marketplace with this plugin added or replaced, and its other plugins kept."""
    if earlier and earlier["name"] != labels.marketplace:
        raise PluginError(f"this folder holds the marketplace {earlier['name']}: use --marketplace {earlier['name']}, or another folder")
    others = [plugin for plugin in earlier.get("plugins", []) if plugin["name"] != labels.name]
    entry = {**_shown(labels), "source": f"./plugins/{labels.name}", "category": labels.category, "tags": list(labels.tags)}
    return {"name": labels.marketplace, "description": f"Claude Code plugins from {labels.owner}", "owner": {"name": labels.owner}, **earlier, "plugins": [*others, entry]}


def _manifest(labels: Labels) -> dict[str, Any]:
    return {**_shown(labels), "version": labels.version, "author": {"name": labels.owner}, "keywords": list(labels.tags)}


def _shown(labels: Labels) -> dict[str, str]:
    return {"name": labels.name, "displayName": labels.display_name, "description": labels.description}


def _hook(target: Target) -> dict[str, Any]:
    root = "${CLAUDE_PLUGIN_ROOT}"
    options = {
        "--server": target.server,
        "--agent": target.agent,
        "--sensors": f"{root}/policy/sensors",
        "--facts": f"{root}/policy/facts.json",
        "--state": "${CLAUDE_PLUGIN_DATA}/sessions",
        "--unreachable": target.unreachable,
        "--history": str(target.history),
    }
    if target.ca_file:
        options["--ca-file"] = target.ca_file
    # -I: without it, Python also imports from the person's project, which could then replace the runner
    args = ["-I", f"{root}/runtime/run.py", *(part for option in options.items() for part in option)]
    return {"type": "command", "command": target.python, "args": args, "timeout": _HOOK_SECONDS, "onFailure": _ON_CRASH[target.unreachable]}


def _copy_runner(runtime: Path) -> None:
    package = runtime / "lib" / "vijil_dome"
    (package / "frv").mkdir(parents=True)
    (package / "__init__.py").touch()
    for module in _RUNNER_MODULES:
        shutil.copy(Path(__file__).parent / f"{module}.py", package / "frv")
    for library in _with_requirements(_RUNNER_LIBRARIES):
        _copy_library(library, runtime / "lib")
    (runtime / "run.py").write_text(_RUN)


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
        waiting += [re.split(r"[^\w.-]", line, maxsplit=1)[0] for line in found[name].requires or [] if "extra ==" not in line]
    return list(found.values())


def _copy_library(library: metadata.Distribution, lib: Path) -> None:
    for file in library.files or []:
        if ".." in file.parts or "__pycache__" in file.parts:
            continue
        (lib / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(str(library.locate_file(file)), lib / file)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def _write_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vijil_dome.frv.claude_plugin", description="Build a Claude Code plugin that enforces a published policy.")
    ap.add_argument("out", type=Path, help="the marketplace repository's folder; an older version of this plugin is replaced, other plugins are kept")
    ap.add_argument("--policy", required=True, type=Path, help="the published policy.yaml, with sensor digests")
    ap.add_argument("--sensors", required=True, type=Path, help="folder with one <fact>.py per fact; the files are run")
    ap.add_argument("--server", required=True, help="the Dome server's URL, as laptops reach it")
    ap.add_argument("--agent", required=True, help="the agent ID the policy is assigned to")
    ap.add_argument("--source", required=True, help="where laptops get the marketplace: a GitHub owner/repo, a git URL, or an absolute folder that IT controls")
    ap.add_argument("--company", required=True, help="shown as the plugin's owner")
    ap.add_argument("--name", required=True, help="the plugin's permanent ID, such as acme-policy")
    ap.add_argument("--marketplace", required=True, help="the marketplace's permanent ID, such as acme-tools")
    ap.add_argument("--version", required=True, help="raise it on every build, or laptops keep the old one")
    ap.add_argument("--display-name", required=True, help="the name people see")
    ap.add_argument("--description", required=True, help="one sentence people see: what is checked, and whom to ask")
    ap.add_argument("--category", default="security")
    ap.add_argument("--tag", action="append", dest="tags", help="repeat for more than one")
    ap.add_argument("--python", required=True, help="Python 3.11 or later on laptops: an absolute path only administrators can change, or python3 to take the first one on each person's PATH, which they can replace")
    ap.add_argument("--ca-file", help="absolute path on laptops of the certificate authorities to trust for the server, if it does not use a public one")
    ap.add_argument("--unreachable", choices=("block", "allow"), required=True, help="what Claude Code does when the server cannot be reached")
    ap.add_argument("--history", type=positive, default=HISTORY, help="how many earlier events of a session a sensor can read; raise it if one must look back further")
    args = ap.parse_args(argv)
    try:
        labels = Labels(args.name, args.marketplace, args.company, args.version, args.display_name, args.description, args.category, tuple(args.tags or ("policy",)))
        plugin = build(args.out, args.policy, args.sensors, labels, Target(args.server, args.agent, args.unreachable, args.python, args.ca_file, args.history), args.source)
    except PluginError as exc:
        print(exc)
        return 2
    print(f"built {labels.plugin_id} {labels.version} in {plugin}\nsettings for the admin: {args.out / 'rollout' / 'managed-settings.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
