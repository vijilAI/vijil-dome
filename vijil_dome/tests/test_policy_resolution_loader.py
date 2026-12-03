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

"""Tests for loading a Dome config from Console's policy-resolution endpoint."""

import copy
import time
from unittest.mock import MagicMock, patch

import httpx
import pytest

from vijil_dome.utils.policy_resolution_loader import (
    PolicyResolutionError,
    config_body_hash,
    load_dome_config_from_resolution,
    resolved_config_has_changed,
)

BASE_URL = "https://console-api.example.com"
CLIENT_ID = "vk_abc123"
CLIENT_SECRET = "s3cr3t"
TEAM_ID = "team-abc"
AGENT_ID = "agent-xyz"
PERSON_ID = "person-123"
DEVICE_ID = "device-456"

POLICY_CONTROL = {
    "name": "policy-p1-block",
    "scope": {"stages": ["post"]},
    "condition": {
        "selector": "output",
        "evaluator": {"name": "policy-rule-judge", "config": {"rules": ["no secrets"]}},
    },
    "action": {"decision": "deny", "on_error": "fail_closed"},
    "annotations": {
        "vijil.ai/source-policy-id": "p1",
        "vijil.ai/source-assignment-id": "a1",
        "vijil.ai/source-rule-ids": ["r1"],
    },
}

SAMPLE_CONFIG_BODY = {
    "input-guards": [],
    "output-guards": [],
    "controls": [POLICY_CONTROL],
}
CHANGED_CONFIG_BODY = {**SAMPLE_CONFIG_BODY, "controls": []}


def _resolution(config_body=None):
    return {
        "config_body": copy.deepcopy(SAMPLE_CONFIG_BODY if config_body is None else config_body),
        "context": {"org": TEAM_ID, "person": None, "device": None, "agent": AGENT_ID},
        "strategy": "scope_then_rank",
        "provenance": [{"policy_id": "p1", "assignment_id": "a1", "scope": "org", "rank": 0}],
    }


def _mock_response(status_code=200, json_body=None, text=None):
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    if text is not None:
        response.json.side_effect = ValueError("not JSON")
        response.text = text
    else:
        response.json.return_value = json_body if json_body is not None else {}
        response.text = str(json_body)
    if status_code >= 400:
        response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "error", request=MagicMock(), response=response
        )
    else:
        response.raise_for_status.side_effect = None
    return response


def _ok(config_body=None):
    return _mock_response(200, _resolution(config_body))


class FakeConsole:
    """Routes httpx.post to the token and resolve endpoints, one response per call."""

    def __init__(self, *resolve_responses, token_response=None):
        self.resolve_responses = list(resolve_responses)
        self.token_response = token_response
        self.token_calls = 0
        self.resolve_calls = []

    def __call__(self, url, **kwargs):
        if url.endswith("/v1/auth/token"):
            self.token_calls += 1
            if isinstance(self.token_response, Exception):
                raise self.token_response
            if self.token_response is not None:
                return self.token_response
            return _mock_response(200, {"access_token": f"jwt-{self.token_calls}", "expires_in": 3600})
        assert url.endswith("/v1/policy-resolution/resolve")
        self.resolve_calls.append(kwargs)
        response = self.resolve_responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def console():
    with patch("httpx.post") as mock_post:
        fake = FakeConsole()
        mock_post.side_effect = fake
        yield fake


def _load(tmp_path, **kwargs):
    params = {
        "base_url": BASE_URL,
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "team_id": TEAM_ID,
        "cache_dir": str(tmp_path),
    }
    params.update(kwargs)
    return load_dome_config_from_resolution(**params)


def _has_changed(local, **kwargs):
    return resolved_config_has_changed(local, BASE_URL, CLIENT_ID, CLIENT_SECRET, TEAM_ID, **kwargs)


# Request shape


def test_empty_context_posts_empty_body_with_team_header(console, tmp_path):
    console.resolve_responses = [_ok()]

    config, token, expires_at = _load(tmp_path)

    assert config["controls"] == [POLICY_CONTROL]
    assert token == "jwt-1"
    assert expires_at > time.time()
    (call,) = console.resolve_calls
    assert call["json"] == {}
    assert call["headers"]["X-Vijil-Team"] == TEAM_ID
    assert call["headers"]["Authorization"] == "Bearer jwt-1"


def test_full_context_passes_ids_through(console, tmp_path):
    console.resolve_responses = [_ok()]

    _load(tmp_path, agent_id=AGENT_ID, person_id=PERSON_ID, device_id=DEVICE_ID)

    assert console.resolve_calls[0]["json"] == {
        "agent_id": AGENT_ID,
        "person_id": PERSON_ID,
        "device_id": DEVICE_ID,
    }


def test_empty_id_is_sent_not_dropped(console, tmp_path):
    console.resolve_responses = [_mock_response(422, {"detail": "agent_id: too short"})]

    with pytest.raises(PolicyResolutionError) as exc_info:
        _load(tmp_path, agent_id="")

    assert console.resolve_calls[0]["json"] == {"agent_id": ""}
    assert exc_info.value.kind == "invalid_request"


def test_id_is_hash_of_config_body(console, tmp_path):
    console.resolve_responses = [_ok()]

    config, _, _ = _load(tmp_path)

    assert config["id"] == config_body_hash(SAMPLE_CONFIG_BODY)


def test_config_body_hash_is_canonical():
    reordered = {"controls": [POLICY_CONTROL], "output-guards": [], "input-guards": []}
    assert config_body_hash(reordered) == config_body_hash(SAMPLE_CONFIG_BODY)
    assert config_body_hash({**SAMPLE_CONFIG_BODY, "id": "x"}) == config_body_hash(
        SAMPLE_CONFIG_BODY
    )
    assert config_body_hash(CHANGED_CONFIG_BODY) != config_body_hash(SAMPLE_CONFIG_BODY)


def test_empty_config_body_is_valid(console, tmp_path):
    console.resolve_responses = [_ok({})]

    config, _, _ = _load(tmp_path)

    assert config == {"id": config_body_hash({})}


@pytest.mark.parametrize(
    "response",
    [
        _mock_response(200, {"context": {}}),
        _mock_response(200, {"config_body": None}),
        _mock_response(200, {"config_body": ["not", "a", "dict"]}),
        _mock_response(200, {"config_body": {"controls": {"not": "a list"}}}),
        _mock_response(200, ["not", "an", "object"]),
        _mock_response(200, text="<html>"),
        _ok({"controls": [{}]}),
        _ok({"controls": [{**POLICY_CONTROL, "action": {"decision": "explode"}}]}),
        _ok({"controls": ["not a control"]}),
    ],
)
def test_malformed_response_refused(console, response, tmp_path):
    console.resolve_responses = [response]

    with pytest.raises(PolicyResolutionError) as exc_info:
        _load(tmp_path)

    assert exc_info.value.kind == "malformed"


def test_odd_provenance_does_not_break_load(console, tmp_path):
    body = {**_resolution(), "provenance": 5, "context": "x"}
    console.resolve_responses = [_mock_response(200, body)]

    config, _, _ = _load(tmp_path)

    assert config["controls"] == [POLICY_CONTROL]


# Errors


@pytest.mark.parametrize(
    "status, detail, kind, code",
    [
        (403, "Permission denied: agent:read on team team-abc", "permission_denied", None),
        (403, "Permission denied: person_id: outside the directory organization", "permission_denied", "person_id"),
        (403, "Permission denied: device_id: outside the directory organization", "permission_denied", "device_id"),
        (404, "Resource not found: agent_id: agent-xyz", "not_found", "agent_id"),
        (404, "Resource not found: person_id: person-123", "not_found", "person_id"),
        (409, "Resource conflict: rule_conflict: r1 in p1 and p2", "conflict", "rule_conflict"),
        (409, "Resource conflict: directory_not_configured: no directory", "conflict", "directory_not_configured"),
        (409, "Resource conflict: rule_conflict", "conflict", "rule_conflict"),
        (500, "policy_compile_failed: p1", "compile_failed", None),
        (403, "Forbidden", "permission_denied", None),
        (404, "Not Found", "not_found", None),
        (409, "Conflict", "conflict", None),
        (400, "Bad Request", "invalid_request", None),
        (503, "Service Unavailable", "unavailable", None),
        (422, [{"loc": ["body", "agnet_id"], "msg": "extra fields not permitted"}], "invalid_request", None),
    ],
)
def test_error_statuses_raise_with_kind_and_code(console, status, detail, kind, code, tmp_path):
    console.resolve_responses = [_mock_response(status, {"detail": detail})]

    with pytest.raises(PolicyResolutionError) as exc_info:
        _load(tmp_path, agent_id=AGENT_ID)

    error = exc_info.value
    assert (error.status_code, error.kind, error.code) == (status, kind, code)
    if isinstance(detail, str):
        assert error.detail == detail


def test_non_json_error_body_uses_text(console, tmp_path):
    console.resolve_responses = [_mock_response(502, text="Bad Gateway")]

    with pytest.raises(PolicyResolutionError) as exc_info:
        _load(tmp_path)

    assert exc_info.value.detail == "Bad Gateway"
    assert exc_info.value.kind == "unavailable"


def test_401_retries_once_with_fresh_token(console, tmp_path):
    console.resolve_responses = [_mock_response(401, {"detail": "expired"}), _ok()]

    config, token, _ = _load(tmp_path)

    assert config["controls"] == [POLICY_CONTROL]
    assert token == "jwt-2"
    assert console.token_calls == 2
    assert [c["headers"]["Authorization"] for c in console.resolve_calls] == [
        "Bearer jwt-1",
        "Bearer jwt-2",
    ]


def test_401_twice_raises_auth(console, tmp_path):
    console.resolve_responses = [
        _mock_response(401, {"detail": "nope"}),
        _mock_response(401, {"detail": "nope"}),
    ]

    with pytest.raises(PolicyResolutionError) as exc_info:
        _load(tmp_path)

    assert (exc_info.value.status_code, exc_info.value.kind) == (401, "auth")
    assert len(console.resolve_calls) == 2


@pytest.mark.parametrize(
    "token_response, kind",
    [
        (_mock_response(401, {"detail": "invalid credentials"}), "auth"),
        (_mock_response(403, {"detail": "forbidden"}), "auth"),
        (_mock_response(503, {"detail": "down"}), "unavailable"),
        (httpx.ConnectError("refused"), "unavailable"),
        (_mock_response(200, {"token_type": "bearer"}), "malformed"),
        (_mock_response(200, {"access_token": "jwt", "expires_in": "soon"}), "malformed"),
    ],
)
def test_token_exchange_failure_without_cache(console, token_response, kind, tmp_path):
    console.token_response = token_response
    console.resolve_responses = [_ok()]

    with pytest.raises(PolicyResolutionError) as exc_info:
        _load(tmp_path)

    assert exc_info.value.kind == kind
    assert console.resolve_calls == []


def test_network_error_without_cache_raises_unavailable(console, tmp_path):
    console.resolve_responses = [httpx.ConnectError("refused")]

    with pytest.raises(PolicyResolutionError) as exc_info:
        _load(tmp_path)

    assert exc_info.value.kind == "unavailable"


# Caching and last good config


def test_cache_hit_skips_both_calls(console, tmp_path):
    console.resolve_responses = [_ok()]

    first, _, _ = _load(tmp_path, agent_id=AGENT_ID)
    second, token, _ = _load(tmp_path, agent_id=AGENT_ID)

    assert first == second
    assert token == ""
    assert console.token_calls == 1
    assert len(console.resolve_calls) == 1


@pytest.mark.parametrize(
    "other",
    [
        {"person_id": PERSON_ID},
        {"agent_id": None},
        {"team_id": "team-other"},
        {"base_url": "https://other.example.com"},
        {"client_id": "vk_other"},
    ],
)
def test_cache_key_covers_context_team_and_url(console, other, tmp_path):
    console.resolve_responses = [_ok(), _ok()]

    _load(tmp_path, agent_id=AGENT_ID)
    _load(tmp_path, **{"agent_id": AGENT_ID, **other})

    assert len(console.resolve_calls) == 2


def test_cache_key_ids_cannot_collide(console, tmp_path):
    console.resolve_responses = [_ok(), _ok()]

    _load(tmp_path, agent_id=AGENT_ID, person_id=PERSON_ID)
    _load(tmp_path, agent_id=f"{AGENT_ID}|person_id={PERSON_ID}")

    assert len(console.resolve_calls) == 2


def test_trailing_slash_shares_cache(console, tmp_path):
    console.resolve_responses = [_ok()]

    _load(tmp_path)
    _load(tmp_path, base_url=BASE_URL + "/")

    assert len(console.resolve_calls) == 1


def test_expired_cache_refetches(console, tmp_path):
    console.resolve_responses = [_ok(), _ok(CHANGED_CONFIG_BODY)]

    first, _, _ = _load(tmp_path)
    second, _, _ = _load(tmp_path, cache_ttl_seconds=0)

    assert len(console.resolve_calls) == 2
    assert first["id"] != second["id"]
    assert second["controls"] == []


def test_corrupt_cache_refetches(console, tmp_path):
    console.resolve_responses = [_ok(), _ok()]
    _load(tmp_path)
    (cache_file,) = tmp_path.rglob("config.json")
    cache_file.write_text("{trunc")

    config, _, _ = _load(tmp_path)

    assert config["controls"] == [POLICY_CONTROL]
    assert len(console.resolve_calls) == 2


def test_corrupt_cache_and_failure_fails_closed(console, tmp_path):
    console.resolve_responses = [_ok(), httpx.ConnectError("refused")]
    _load(tmp_path)
    (cache_file,) = tmp_path.rglob("config.json")
    cache_file.write_text("[]")

    with pytest.raises(PolicyResolutionError):
        _load(tmp_path, cache_ttl_seconds=0)


@pytest.mark.parametrize(
    "failure",
    [
        _mock_response(500, {"detail": "policy_compile_failed: p1"}),
        _mock_response(502, text="Bad Gateway"),
        _mock_response(200, text="<html>"),
        _ok({"controls": [{}]}),
        httpx.ConnectError("refused"),
    ],
)
def test_transient_failure_keeps_last_good_config(console, failure, tmp_path):
    console.resolve_responses = [_ok(), failure]

    first, _, _ = _load(tmp_path)
    second, _, _ = _load(tmp_path, cache_ttl_seconds=0)

    assert second == first


@pytest.mark.parametrize(
    "failures",
    [
        [_mock_response(401, {"detail": "nope"}), _mock_response(401, {"detail": "nope"})],
        [_mock_response(403, {"detail": "Permission denied: agent:read"})],
        [_mock_response(404, {"detail": "Resource not found: agent_id: x"})],
        [_mock_response(409, {"detail": "Resource conflict: rule_conflict: r1"})],
        [_mock_response(422, {"detail": "bad"})],
    ],
)
def test_rejection_raises_despite_cache(console, failures, tmp_path):
    console.resolve_responses = [_ok(), *failures]
    _load(tmp_path)

    with pytest.raises(PolicyResolutionError):
        _load(tmp_path, cache_ttl_seconds=0)


def test_token_rejection_raises_despite_cache(console, tmp_path):
    console.resolve_responses = [_ok()]
    _load(tmp_path)
    console.token_response = _mock_response(401, {"detail": "revoked"})

    with pytest.raises(PolicyResolutionError) as exc_info:
        _load(tmp_path, cache_ttl_seconds=0)

    assert exc_info.value.kind == "auth"


def test_token_outage_keeps_last_good_config(console, tmp_path):
    console.resolve_responses = [_ok()]
    first, _, _ = _load(tmp_path)
    console.token_response = _mock_response(503, {"detail": "down"})

    second, _, _ = _load(tmp_path, cache_ttl_seconds=0)

    assert second == first


def test_unexpected_error_is_not_hidden_by_cache(console, tmp_path):
    console.resolve_responses = [_ok()]
    _load(tmp_path)

    with patch(
        "vijil_dome.utils.policy_resolution_loader._fetch_resolved_config",
        side_effect=RuntimeError("bug"),
    ):
        with pytest.raises(RuntimeError, match="bug"):
            _load(tmp_path, cache_ttl_seconds=0)


def test_token_failure_keeps_last_good_config(console, tmp_path):
    console.resolve_responses = [_ok()]
    first, _, _ = _load(tmp_path)
    console.token_response = _mock_response(200, {"token_type": "bearer"})

    second, _, _ = _load(tmp_path, cache_ttl_seconds=0)

    assert second == first


def test_cache_write_failure_still_returns_config(console, tmp_path):
    console.resolve_responses = [_ok()]

    with patch(
        "vijil_dome.utils.policy_resolution_loader._write_json", side_effect=OSError("disk full")
    ):
        config, _, _ = _load(tmp_path)

    assert config["controls"] == [POLICY_CONTROL]


@pytest.mark.parametrize("ok", [True, False])
def test_unwritable_cache_dir_still_fetches(console, ok, tmp_path):
    console.resolve_responses = [_ok() if ok else httpx.ConnectError("refused")]

    with patch(
        "vijil_dome.utils.policy_resolution_loader._get_config_cache_dir",
        side_effect=PermissionError("read-only"),
    ):
        if ok:
            config, _, _ = _load(tmp_path)
            assert config["controls"] == [POLICY_CONTROL]
        else:
            with pytest.raises(PolicyResolutionError) as exc_info:
                _load(tmp_path)
            assert exc_info.value.kind == "unavailable"


# Change detection


def test_has_changed_false(console, tmp_path):
    console.resolve_responses = [_ok(), _ok()]
    local, _, _ = _load(tmp_path)

    assert _has_changed(local) is False


def test_has_changed_true(console, tmp_path):
    console.resolve_responses = [_ok(), _ok(CHANGED_CONFIG_BODY)]
    local, _, _ = _load(tmp_path)

    assert _has_changed(local) is True


def test_has_changed_writes_no_cache(console, tmp_path):
    console.resolve_responses = [_ok(), _ok(CHANGED_CONFIG_BODY)]
    local, _, _ = _load(tmp_path)

    assert _has_changed(local) is True
    cached, _, _ = _load(tmp_path)

    assert cached == local
    assert len(console.resolve_calls) == 2


def test_has_changed_raises_when_console_down(console, tmp_path):
    console.resolve_responses = [_ok(), httpx.ConnectError("refused")]
    local, _, _ = _load(tmp_path)

    with pytest.raises(PolicyResolutionError):
        _has_changed(local)


# VijilDome.create_from_policy_resolution


def _create(tmp_path, **kwargs):
    from vijil_dome.core import VijilDome

    params = {
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "team_id": TEAM_ID,
        "base_url": BASE_URL,
        "cache_dir": str(tmp_path),
    }
    params.update(kwargs)
    return VijilDome.create_from_policy_resolution(**params)


def test_vijildome_create_from_policy_resolution(console, tmp_path):
    console.resolve_responses = [_ok()]

    dome = _create(tmp_path, agent_id=AGENT_ID, device_id=DEVICE_ID)

    assert dome.agent_id == AGENT_ID
    assert dome.team_id == TEAM_ID
    assert dome._api_client_id == CLIENT_ID
    assert [c.name for c in dome.engine.controls] == ["policy-p1-block"]
    assert all(c.enabled for c in dome.engine.controls)


def test_vijildome_org_only(console, tmp_path):
    console.resolve_responses = [_ok()]

    dome = _create(tmp_path)

    assert console.resolve_calls[0]["json"] == {}
    assert dome.agent_id is None


def test_vijildome_create_fails_closed_without_cache(console, tmp_path):
    console.resolve_responses = [
        _mock_response(409, {"detail": "Resource conflict: rule_conflict: r1"})
    ]

    with pytest.raises(PolicyResolutionError) as exc_info:
        _create(tmp_path)

    assert exc_info.value.code == "rule_conflict"


def test_vijildome_config_has_changed(console, tmp_path):
    console.resolve_responses = [_ok(), _ok(), _ok(CHANGED_CONFIG_BODY)]

    dome = _create(tmp_path, person_id=PERSON_ID)

    assert dome.config_has_changed() is False
    assert dome.config_has_changed() is True
    assert all(c["json"] == {"person_id": PERSON_ID} for c in console.resolve_calls)


def test_vijildome_exported_error():
    import vijil_dome

    assert vijil_dome.PolicyResolutionError is PolicyResolutionError
