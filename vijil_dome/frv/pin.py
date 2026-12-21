"""Pin a policy to its sensors: write each python AP's sensor fingerprint into the policy as ``sensor_digest``.

Run it after the sensors are written and before the policy is signed, since the digest is part of what is signed::

    python -m vijil_dome.frv.pin policy.yaml sensors/          # write the digests
    python -m vijil_dome.frv.pin policy.yaml sensors/ --check  # exit 1 if the policy is out of date
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from vijil_dome.frv.sensors import SensorRegistry, load_sensors


class PinError(ValueError):
    """A python AP has no sensor, or its sensor has no fingerprint to pin."""


@dataclass(frozen=True)
class Pinned:
    digests: dict[str, str]
    changed: tuple[str, ...]


def _load(text: str) -> tuple[dict[str, Any], bool]:
    try:
        return json.loads(text), True
    except ValueError:
        return yaml.safe_load(text), False


def _dump(doc: dict[str, Any], as_json: bool) -> str:
    return json.dumps(doc, indent=2) + "\n" if as_json else yaml.safe_dump(doc, sort_keys=False)


def pin_sensors(policy: str | Path, sensors: SensorRegistry, *, write: bool = True) -> Pinned:
    """Set ``sensor_digest`` on every python AP from its registered sensor. Match APs have no sensor and are left alone.
    ``changed`` names the APs whose digest was missing or different. A YAML policy loses its comments when written."""
    path = Path(policy)
    doc, as_json = _load(path.read_text())
    python_aps = [ap for ap in doc.get("aps", []) if ap.get("kind", "python") == "python"]
    problems = [ap["name"] for ap in python_aps if ap["name"] not in sensors or ap["name"] not in sensors.fingerprints]
    if problems:
        raise PinError(f"no fingerprinted sensor for AP(s): {', '.join(problems)}")
    digests = {ap["name"]: sensors.fingerprints[ap["name"]] for ap in python_aps}
    changed = tuple(ap["name"] for ap in python_aps if ap.get("sensor_digest") != digests[ap["name"]])
    if changed and write:
        for ap in python_aps:
            ap["sensor_digest"] = digests[ap["name"]]
        path.write_text(_dump(doc, as_json))
    return Pinned(digests, changed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vijil_dome.frv.pin", description=__doc__.split("\n")[0])
    parser.add_argument("policy", type=Path)
    parser.add_argument("sensors_dir", type=Path, help="a folder of <ap>.py sensor files")
    parser.add_argument("--check", action="store_true", help="change nothing; exit 1 if any digest is missing or out of date")
    args = parser.parse_args(argv)
    try:
        result = pin_sensors(args.policy, load_sensors(args.sensors_dir, args.policy), write=not args.check)
    except PinError as exc:
        print(exc)
        return 2
    verb = "out of date" if args.check else "pinned"
    print(f"{len(result.changed)} sensor digest(s) {verb}" + (": " + ", ".join(result.changed) if result.changed else ""))
    return 1 if args.check and result.changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
