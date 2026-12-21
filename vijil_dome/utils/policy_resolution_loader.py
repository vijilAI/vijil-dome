# Copyright 2025 Vijil, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# vijil and vijil-dome are trademarks owned by Vijil Inc.

"""Load a Dome config from Console's ``POST /v1/policy-resolution/resolve``.

Console compiles the Policies assigned to an org and, optionally, a person,
device and agent into one config body. It carries no ``id``, so change
detection hashes the body.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import httpx

from vijil_dome.utils.api_config_loader import (
    _fetch_with_token,
    _get_config_cache_dir,
    _read_cache,
    _write_json,
)

logger = logging.getLogger("vijil.dome")

_STATUS_KINDS = {
    401: "auth",
    403: "permission_denied",
    404: "not_found",
    409: "conflict",
    422: "invalid_request",
}
_DETAIL_KINDS = {
    "Permission denied": "permission_denied",
    "Resource not found": "not_found",
    "Resource conflict": "conflict",
}
_DETAIL_CODES = frozenset(
    {"agent_id", "person_id", "device_id", "rule_conflict", "directory_not_configured"}
)
# Kinds where Console or the network is at fault, so the last good config still applies.
_FALLBACK_KINDS = frozenset({"unavailable", "compile_failed", "malformed"})


class PolicyResolutionError(ValueError):
    """No resolved config could be loaded.

    ``kind``: ``permission_denied``, ``not_found``, ``conflict``,
    ``compile_failed``, ``invalid_request``, ``auth``, ``malformed`` or
    ``unavailable``. ``code``: the field or reason Console named after the kind
    (e.g. ``person_id``, ``rule_conflict``), else None.
    """

    def __init__(
        self,
        status_code: Optional[int],
        detail: str,
        *,
        kind: str,
        code: Optional[str] = None,
    ):
        self.status_code = status_code
        self.detail = detail
        self.kind = kind
        self.code = code
        status = f"HTTP {status_code}: " if status_code is not None else ""
        super().__init__(f"Policy resolution failed ({status}{detail})")


def _error_from_response(response: httpx.Response) -> PolicyResolutionError:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    detail = detail if isinstance(detail, str) else str(detail or response.text)
    segments = [s.strip() for s in detail.split(":")]
    status = response.status_code
    if segments[0] == "policy_compile_failed":
        kind = "compile_failed"
    else:
        kind = (
            _DETAIL_KINDS.get(segments[0])
            or _STATUS_KINDS.get(status)
            or ("unavailable" if status >= 500 else "invalid_request")
        )
    code = segments[1] if len(segments) >= 2 and segments[1] in _DETAIL_CODES else None
    return PolicyResolutionError(status, detail, kind=kind, code=code)


def _token_error(error: ValueError) -> PolicyResolutionError:
    """Classify a failed token exchange: a rejected key is ``auth``, an outage ``unavailable``."""
    cause = error.__cause__
    if isinstance(cause, httpx.HTTPStatusError):
        status = cause.response.status_code
        kind = "unavailable" if status >= 500 else "auth"
        return PolicyResolutionError(status, str(error), kind=kind)
    if isinstance(cause, httpx.HTTPError):
        return PolicyResolutionError(None, str(error), kind="unavailable")
    return PolicyResolutionError(None, str(error), kind="malformed")


def config_body_hash(config_body: Dict[str, Any]) -> str:
    """SHA-256 of the body's canonical JSON, ignoring ``id``."""
    body = {k: v for k, v in config_body.items() if k != "id"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _fetch_resolved_config(
    base_url: str,
    team_id: str,
    jwt: str,
    context: Dict[str, str],
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Resolve *context*; ``id`` is set to the body hash, replacing any.

    A 401 raises ``httpx.HTTPStatusError`` so the caller can retry with a new token.
    """
    response = httpx.post(
        f"{base_url.rstrip('/')}/v1/policy-resolution/resolve",
        json=context,
        headers={"Authorization": f"Bearer {jwt}", "X-Vijil-Team": team_id},
        timeout=timeout,
    )
    if response.status_code == 401:
        response.raise_for_status()
    if response.status_code >= 400:
        raise _error_from_response(response)

    try:
        envelope = response.json()
    except ValueError as e:
        raise PolicyResolutionError(
            response.status_code, "non-JSON response body", kind="malformed"
        ) from e
    config_body = envelope.get("config_body") if isinstance(envelope, dict) else None
    if not isinstance(config_body, dict):
        raise PolicyResolutionError(
            response.status_code,
            f"malformed config_body (got {config_body!r}); refusing to install an empty policy",
            kind="malformed",
        )
    controls = config_body.get("controls")
    if controls is not None and not isinstance(controls, list):
        raise PolicyResolutionError(
            response.status_code,
            f"malformed controls (got {type(controls).__name__}, expected a list)",
            kind="malformed",
        )
    # Validate as the engine will, so a config that can't load never replaces the cache.
    from vijil_dome.controls.models import Control

    try:
        for control in controls or []:
            Control.model_validate(control)
    except ValueError as e:
        raise PolicyResolutionError(
            response.status_code, f"invalid control: {e}", kind="malformed"
        ) from e

    provenance = envelope.get("provenance")
    logger.info(
        "Resolved %d Policies into %d controls (strategy=%s, ids=%s)",
        len(provenance) if isinstance(provenance, list) else 0,
        len(controls or []),
        envelope.get("strategy"),
        sorted(context),
    )
    return {**config_body, "id": config_body_hash(config_body)}


def _resolution_context(
    agent_id: Optional[str], person_id: Optional[str], device_id: Optional[str]
) -> Dict[str, str]:
    # Drop only None: an empty id goes to Console, which rejects it.
    ids = (("agent_id", agent_id), ("person_id", person_id), ("device_id", device_id))
    return {k: v for k, v in ids if v is not None}


def _resolve_live(
    base_url: str,
    client_id: str,
    client_secret: str,
    team_id: str,
    context: Dict[str, str],
    access_token: Optional[str] = None,
    token_expires_at: Optional[float] = None,
) -> Tuple[Dict[str, Any], str, float]:
    """Fetch a fresh resolved config, bypassing the cache."""
    try:
        return _fetch_with_token(
            lambda jwt: _fetch_resolved_config(base_url, team_id, jwt, context),
            base_url,
            client_id,
            client_secret,
            access_token,
            token_expires_at,
        )
    except httpx.HTTPStatusError as e:
        # Only a 401 escapes _fetch_resolved_config, and only after the retry.
        raise PolicyResolutionError(
            e.response.status_code, "Console rejected a fresh token", kind="auth"
        ) from e
    except httpx.HTTPError as e:
        raise PolicyResolutionError(None, f"request failed: {e}", kind="unavailable") from e
    except PolicyResolutionError:
        raise
    except ValueError as e:
        # Raised by exchange_api_key_for_token.
        raise _token_error(e) from e


def _cache_path(
    cache_dir: Optional[str],
    base_url: str,
    team_id: str,
    client_id: str,
    context: Dict[str, str],
) -> Optional[Path]:
    key = json.dumps(
        ["resolve", base_url.rstrip("/"), team_id, client_id, sorted(context.items())]
    )
    try:
        return _get_config_cache_dir(cache_dir, key) / "config.json"
    except OSError as e:
        logger.warning("Resolved config caching disabled: %s", e)
        return None


def load_dome_config_from_resolution(
    base_url: str,
    client_id: str,
    client_secret: str,
    team_id: str,
    *,
    agent_id: Optional[str] = None,
    person_id: Optional[str] = None,
    device_id: Optional[str] = None,
    cache_dir: Optional[str] = None,
    cache_ttl_seconds: int = 300,
    access_token: Optional[str] = None,
    token_expires_at: Optional[float] = None,
) -> Tuple[Dict[str, Any], str, float]:
    """Load the config Console resolves for a context, with a TTL disk cache.

    On a network error, 5xx, or malformed response, returns the last config
    cached for the context, however stale. Rejections (401, 403, 404, 409,
    422) always raise.

    Returns:
        Tuple of (config dict, access_token, token_expires_at).

    Raises:
        PolicyResolutionError: The fetch failed and no cached config was used.
    """
    context = _resolution_context(agent_id, person_id, device_id)
    config_path = _cache_path(cache_dir, base_url, team_id, client_id, context)

    cached = _read_cache(config_path, cache_ttl_seconds) if config_path else None
    if cached is not None:
        return cached, access_token or "", token_expires_at or 0.0

    try:
        config, access_token, token_expires_at = _resolve_live(
            base_url, client_id, client_secret, team_id, context, access_token, token_expires_at
        )
    except PolicyResolutionError as error:
        last_good = (
            _read_cache(config_path)
            if config_path and error.kind in _FALLBACK_KINDS
            else None
        )
        if last_good is None:
            raise
        logger.warning(
            "Keeping the last good config (id %s): %s", last_good.get("id"), error
        )
        return last_good, access_token or "", token_expires_at or 0.0

    if config_path:
        try:
            _write_json(config_path, config)
        except OSError as e:
            logger.warning("Couldn't cache the resolved config to %s: %s", config_path, e)
    return config, access_token, token_expires_at


def resolved_config_has_changed(
    local_config: Dict[str, Any],
    base_url: str,
    client_id: str,
    client_secret: str,
    team_id: str,
    *,
    agent_id: Optional[str] = None,
    person_id: Optional[str] = None,
    device_id: Optional[str] = None,
) -> bool:
    """Whether a fresh resolve differs from *local_config*. Reads and writes no cache.

    Raises:
        PolicyResolutionError: Console couldn't resolve the config.
    """
    context = _resolution_context(agent_id, person_id, device_id)
    remote_config, _, _ = _resolve_live(base_url, client_id, client_secret, team_id, context)
    local_id = local_config.get("id") or config_body_hash(local_config)
    return remote_config["id"] != local_id
