"""VijilDome — one runtime for policy controls and Dome guard pipelines.

Controls (``policy=``) carry ML models, regex and custom evaluators.
Guard pipelines (``guards=``) are the same ``Guardrail`` objects
:class:`~vijil_dome.Dome.Dome` builds, so one instance can enforce a whole
Console config.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

from vijil_dome.controls.decorator import control as control_decorator
from vijil_dome.controls.engine import ControlEngine, run_sync
from vijil_dome.controls.errors import handle_result
from vijil_dome.controls.models import Control, EvaluationResult, Step
from vijil_dome.core_guards import Level, merge_results, text_after_guards
from vijil_dome.utils.api_config_loader import DEFAULT_CONSOLE_API_BASE_URL

if TYPE_CHECKING:
    from vijil_dome.Dome import DomeConfig
    from vijil_dome.guardrails import Guardrail

logger = logging.getLogger(__name__)

_PIPELINE_SETTING_KEYS = frozenset(
    f"{side}-{option}"
    for side in ("input", "output")
    for option in ("early-exit", "run-parallel", "blocked-message", "on-error")
)

_KNOWN_CONFIG_KEYS = frozenset(
    {
        "controls",
        "input-guards",
        "output-guards",
        # Console constraint metadata consumed by TrustRuntime; known here but
        # deliberately not enforced.
        "tool-permissions",
        "organization",
        "id",
        "updated_at",
        "team_id",
        "agent_id",
        "agent_config_id",
        "agent_configuration_id",
        "user_id",
    }
    | _PIPELINE_SETTING_KEYS
)


class VijilDome:
    """Runtime enforcing policy controls and, optionally, Dome guard pipelines.

    Controls are defined in the policy; guard pipelines in ``guards``.

    Parameters
    ----------
    policy:
        Controls definition.  Can be:
        - A list of :class:`Control` objects or dicts
        - A path (str or Path) to a YAML/JSON file
        - ``None`` (empty policy — controls can be added later)
    guards:
        Dome guard configuration: a dict, a path to a ``.toml`` file, or a
        :class:`~vijil_dome.Dome.DomeConfig`.  ``None`` (default) means no
        guard pipelines.  Builds :attr:`input_guardrail` and
        :attr:`output_guardrail`.
    enforce:
        If ``True`` (default), deny/steer actions raise exceptions.
        If ``False``, violations are logged but not enforced (shadow mode).
    agent_id:
        Optional agent identifier for audit/logging.
    team_id:
        Optional team identifier for audit/logging and multi-tenant
        telemetry filtering (e.g. the ``team.id`` resource attribute
        Console's trace search already relies on).
    user_id:
        Optional end-user identifier for audit/logging.
    """

    def __init__(
        self,
        *,
        policy: list[dict | Control] | str | Path | None = None,
        guards: dict | str | DomeConfig | None = None,
        enforce: bool = True,
        agent_id: str | None = None,
        team_id: str | None = None,
        user_id: str | None = None,
    ) -> None:
        self._enforce = enforce
        self._agent_id = agent_id
        self._team_id = team_id
        self._user_id = user_id
        self._engine = ControlEngine()
        self._warned_dict_skip = False
        self.input_guardrail: Guardrail | None = None
        self.output_guardrail: Guardrail | None = None

        # Populated by create_from_s3(); let config_has_changed() detect an
        # instance that wasn't created that way, mirroring Dome.create_from_s3.
        self._s3_bucket: str | None = None
        self._s3_key: str | None = None
        self._s3_config_dict: dict[str, Any] | None = None
        self._s3_aws_kwargs: dict[str, Any] | None = None
        self._s3_cache_dir: str | None = None

        # Populated by create_from_api(); see config_has_changed().
        self._api_base_url: str | None = None
        self._api_client_id: str | None = None
        self._api_client_secret: str | None = None
        self._api_agent_id: str | None = None
        self._api_team_id: str | None = None
        self._api_config_dict: dict[str, Any] | None = None
        self._api_cache_dir: str | None = None
        self._api_access_token: str | None = None
        self._api_token_expires_at: float | None = None
        # Set by create_from_policy_resolution(); see config_has_changed().
        self._resolution_ids: dict[str, str | None] | None = None

        if isinstance(policy, (str, Path)):
            self._engine.load_controls_from_file(str(policy))
        elif isinstance(policy, list):
            defs = [
                c if isinstance(c, dict) else c.model_dump(by_alias=True)
                for c in policy
            ]
            self._engine.load_controls(defs)

        if guards is not None:
            self._build_guardrails(guards)

    def _build_guardrails(self, guards: dict | str | DomeConfig) -> None:
        # Lazy: Dome.py imports openai at module top.
        from vijil_dome.Dome import DomeConfig, create_dome_config
        from vijil_dome.guardrails import DEFAULT_ON_ERROR

        if isinstance(guards, (dict, str)):
            default_on_error = "fail_closed" if self._enforce else DEFAULT_ON_ERROR
            guards = create_dome_config(guards, default_on_error)
        elif not isinstance(guards, DomeConfig):
            raise ValueError(
                f"VijilDome received an invalid type ({type(guards)}) for guards. "
                "Use a dictionary, a path to a .toml file, or a DomeConfig object."
            )
        self.input_guardrail = guards.input_guardrail
        self.output_guardrail = guards.output_guardrail
        self._agent_id = self._agent_id or guards.get_agent_id()
        self._team_id = self._team_id or guards.get_team_id()
        self._user_id = self._user_id or guards.get_user_id()

    @staticmethod
    def from_config(
        config_body: dict[str, Any],
        *,
        enforce: bool = True,
        agent_id: str | None = None,
        team_id: str | None = None,
        user_id: str | None = None,
    ) -> "VijilDome":
        """Build a VijilDome enforcing both halves of a Console config body."""
        has_guards = bool(
            config_body.get("input-guards") or config_body.get("output-guards")
        )
        guards = (
            {k: v for k, v in config_body.items() if k != "controls"}
            if has_guards
            else None
        )

        guard_names = {
            g
            for g in (
                *(config_body.get("input-guards") or []),
                *(config_body.get("output-guards") or []),
            )
            if isinstance(g, str)
        }
        unknown = {
            k
            for k in config_body
            if k not in _KNOWN_CONFIG_KEYS and k not in guard_names
        }
        # Pipeline settings only apply to a guardrail that exists.
        if not has_guards:
            unknown |= _PIPELINE_SETTING_KEYS & config_body.keys()
        if unknown:
            logger.warning(
                "Ignoring unknown keys in Dome config: %s", ", ".join(sorted(unknown))
            )

        return VijilDome(
            policy=config_body.get("controls") or [],
            guards=guards,
            enforce=enforce,
            agent_id=agent_id
            or config_body.get("agent_id")
            or config_body.get("agent_config_id"),
            team_id=team_id or config_body.get("team_id"),
            user_id=user_id or config_body.get("user_id"),
        )

    @staticmethod
    def create_from_s3(
        bucket: str,
        key: str | None = None,
        team_id: str | None = None,
        agent_id: str | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        region_name: str | None = None,
        cache_dir: str | None = None,
        cache_ttl_seconds: int = 300,
        enforce: bool = True,
    ) -> "VijilDome":
        """Create a VijilDome instance from a config stored in S3.

        Reads the ``config.json`` Console's agent-scoped ``DomeConfig``
        writes and enforces both its guards and its ``controls``.
        TTL/ETag caching is unchanged, reused as-is from
        :func:`~vijil_dome.utils.config_loader.load_dome_config_from_s3` --
        no new freshness mechanism was needed here.

        The S3 key can be provided directly, or constructed from *team_id*
        and *agent_id* using the standard path
        ``teams/{team_id}/agents/{agent_id}/dome/config.json``.

        The loaded config is cached locally and the S3 coordinates are
        stored on the instance so that :meth:`config_has_changed` can later
        check for remote updates.
        """
        from vijil_dome.utils.config_loader import (
            _resolve_key,
            load_dome_config_from_s3,
        )

        aws_kwargs = {
            "aws_access_key_id": aws_access_key_id,
            "aws_secret_access_key": aws_secret_access_key,
            "aws_session_token": aws_session_token,
            "region_name": region_name,
        }
        config_dict = load_dome_config_from_s3(
            bucket=bucket,
            key=key,
            team_id=team_id,
            agent_id=agent_id,
            cache_dir=cache_dir,
            cache_ttl_seconds=cache_ttl_seconds,
            **aws_kwargs,
        )

        vijil_dome = VijilDome.from_config(
            config_dict, enforce=enforce, agent_id=agent_id, team_id=team_id
        )

        vijil_dome._s3_bucket = bucket
        vijil_dome._s3_key = _resolve_key(key, team_id, agent_id)
        vijil_dome._s3_config_dict = config_dict
        vijil_dome._s3_aws_kwargs = aws_kwargs
        vijil_dome._s3_cache_dir = cache_dir
        return vijil_dome

    @staticmethod
    def create_from_api(
        client_id: str,
        client_secret: str,
        agent_id: str,
        team_id: str,
        base_url: str = DEFAULT_CONSOLE_API_BASE_URL,
        cache_dir: str | None = None,
        cache_ttl_seconds: int = 300,
        enforce: bool = True,
    ) -> "VijilDome":
        """Create a VijilDome instance from Console's API, instead of S3.

        No S3 bucket name or AWS credentials needed. *client_id* and
        *client_secret* are a Console API key -- mint one for the team on
        Console's API Keys page (Profile > API Keys) -- exchanged here for a
        short-lived JWT, which is then used to call Console's
        ``GET /{agent_id}/dome-configs/active`` endpoint. That endpoint only
        ever returns a config with ``status = active``, so this can't load
        an unreviewed pending draft.

        The loaded config is cached locally (TTL ``cache_ttl_seconds``) and
        the API coordinates are stored on the instance so that
        :meth:`config_has_changed` can later check for remote updates.
        """
        from vijil_dome.utils.api_config_loader import load_dome_config_from_api

        config_dict, access_token, token_expires_at = load_dome_config_from_api(
            base_url=base_url,
            client_id=client_id,
            client_secret=client_secret,
            agent_id=agent_id,
            team_id=team_id,
            cache_dir=cache_dir,
            cache_ttl_seconds=cache_ttl_seconds,
        )

        vijil_dome = VijilDome.from_config(
            config_dict, enforce=enforce, agent_id=agent_id, team_id=team_id
        )

        vijil_dome._bind_console_source(
            base_url, client_id, client_secret, agent_id, team_id,
            config_dict, cache_dir, access_token, token_expires_at,
        )
        return vijil_dome

    @staticmethod
    def create_from_policy_resolution(
        client_id: str,
        client_secret: str,
        team_id: str,
        *,
        agent_id: str | None = None,
        person_id: str | None = None,
        device_id: str | None = None,
        base_url: str = DEFAULT_CONSOLE_API_BASE_URL,
        cache_dir: str | None = None,
        cache_ttl_seconds: int = 300,
        enforce: bool = True,
    ) -> "VijilDome":
        """Create a VijilDome from Console's policy resolution for a context.

        Resolves *team_id*'s Policies plus any given person, device and agent
        (Identify ids, passed through as given). Separate from
        :meth:`create_from_api`; the two are never merged. On a network error,
        5xx or malformed response, the last config cached for the context is
        used, however stale.

        Raises:
            PolicyResolutionError: Console rejected the request (401, 403, 404,
                409, 422), or failed with nothing cached.
        """
        from vijil_dome.utils.policy_resolution_loader import (
            load_dome_config_from_resolution,
        )

        config_dict, access_token, token_expires_at = load_dome_config_from_resolution(
            base_url,
            client_id,
            client_secret,
            team_id,
            agent_id=agent_id,
            person_id=person_id,
            device_id=device_id,
            cache_dir=cache_dir,
            cache_ttl_seconds=cache_ttl_seconds,
        )

        vijil_dome = VijilDome.from_config(
            config_dict, enforce=enforce, agent_id=agent_id, team_id=team_id
        )
        vijil_dome._bind_console_source(
            base_url, client_id, client_secret, agent_id, team_id,
            config_dict, cache_dir, access_token, token_expires_at,
        )
        vijil_dome._resolution_ids = {
            "agent_id": agent_id,
            "person_id": person_id,
            "device_id": device_id,
        }
        return vijil_dome

    def _bind_console_source(
        self,
        base_url: str,
        client_id: str,
        client_secret: str,
        agent_id: str | None,
        team_id: str,
        config_dict: dict[str, Any],
        cache_dir: str | None,
        access_token: str,
        token_expires_at: float,
    ) -> None:
        self._api_base_url = base_url
        self._api_client_id = client_id
        self._api_client_secret = client_secret
        self._api_agent_id = agent_id
        self._api_team_id = team_id
        self._api_config_dict = config_dict
        self._api_cache_dir = cache_dir
        self._api_access_token = access_token
        self._api_token_expires_at = token_expires_at

    def config_has_changed(self) -> bool:
        """Check whether the remote config has changed since this instance was created.

        Only works for instances created via :meth:`create_from_s3`,
        :meth:`create_from_api` or :meth:`create_from_policy_resolution`.

        Returns:
            ``True`` if the remote config differs from the one used to
            create this instance, ``False`` otherwise.

        Raises:
            ValueError: If the instance was not created from S3 or the API.
        """
        if self._s3_bucket is not None and self._s3_key is not None:
            from vijil_dome.utils.config_loader import config_has_changed as _config_has_changed

            return _config_has_changed(
                local_config=self._s3_config_dict,  # type: ignore[arg-type]
                bucket=self._s3_bucket,
                key=self._s3_key,
                cache_dir=self._s3_cache_dir,
                **(self._s3_aws_kwargs or {}),
            )

        if self._resolution_ids is not None:
            from vijil_dome.utils.policy_resolution_loader import resolved_config_has_changed

            return resolved_config_has_changed(
                local_config=self._api_config_dict,  # type: ignore[arg-type]
                base_url=self._api_base_url,  # type: ignore[arg-type]
                client_id=self._api_client_id,  # type: ignore[arg-type]
                client_secret=self._api_client_secret,  # type: ignore[arg-type]
                team_id=self._api_team_id,  # type: ignore[arg-type]
                **self._resolution_ids,
            )

        if self._api_base_url is not None and self._api_agent_id is not None:
            from vijil_dome.utils.api_config_loader import api_config_has_changed

            return api_config_has_changed(
                local_config=self._api_config_dict,  # type: ignore[arg-type]
                base_url=self._api_base_url,
                client_id=self._api_client_id,  # type: ignore[arg-type]
                client_secret=self._api_client_secret,  # type: ignore[arg-type]
                agent_id=self._api_agent_id,
                team_id=self._api_team_id,  # type: ignore[arg-type]
                cache_dir=self._api_cache_dir,
            )

        raise ValueError(
            "config_has_changed() is only available for VijilDome instances "
            "created via VijilDome.create_from_s3(), VijilDome.create_from_api() "
            "or VijilDome.create_from_policy_resolution()."
        )

    @property
    def engine(self) -> ControlEngine:
        """The underlying control engine."""
        return self._engine

    @property
    def agent_id(self) -> str | None:
        return self._agent_id

    @property
    def team_id(self) -> str | None:
        return self._team_id

    @property
    def user_id(self) -> str | None:
        return self._user_id

    @property
    def enforce(self) -> bool:
        return self._enforce

    # ------------------------------------------------------------------
    # Guard methods
    # ------------------------------------------------------------------

    async def _guard_text(
        self,
        level: Level,
        text: str | dict[str, Any],
        context: dict[str, Any] | None,
        step_name: str,
        agent_id: str | None,
        team_id: str | None,
        user_id: str | None,
    ) -> EvaluationResult:
        stage: Literal["pre", "post"] = "pre" if level == "input" else "post"
        guardrail = self.input_guardrail if level == "input" else self.output_guardrail
        original = text if isinstance(text, str) else ""

        if isinstance(text, dict) and guardrail is not None and guardrail.guard_list:
            if not self._warned_dict_skip:
                logger.warning(
                    "VijilDome skips guards for dict input; only controls run on it."
                )
                self._warned_dict_skip = True
            guardrail = None

        guard_result = None
        if guardrail is not None and guardrail.guard_list:
            guard_result = await guardrail.async_scan(
                original,
                agent_id=agent_id or self._agent_id,
                team_id=team_id or self._team_id,
                user_id=user_id or self._user_id,
            )

        controls = None
        if not (guard_result and guard_result.flagged and self._enforce):
            controls_text = (
                text_after_guards(guard_result, original) if guard_result else text
            )
            step = Step(
                type="llm",
                name=step_name,
                **{level: controls_text},
                context=context or {},
            )
            controls = await self._engine.evaluate(step, stage=stage)

        result = merge_results(level, original, guard_result, controls)
        handle_result(result, self._enforce, stage)
        return result

    def guard_input(
        self,
        text: str | dict[str, Any],
        *,
        context: dict[str, Any] | None = None,
        step_name: str = "input",
        agent_id: str | None = None,
        team_id: str | None = None,
        user_id: str | None = None,
    ) -> EvaluationResult:
        """Run input guards, then input controls (sync)."""
        return run_sync(
            self._guard_text(
                "input", text, context, step_name, agent_id, team_id, user_id
            )
        )

    async def async_guard_input(
        self,
        text: str | dict[str, Any],
        *,
        context: dict[str, Any] | None = None,
        step_name: str = "input",
        agent_id: str | None = None,
        team_id: str | None = None,
        user_id: str | None = None,
    ) -> EvaluationResult:
        """Run input guards, then input controls (async)."""
        return await self._guard_text(
            "input", text, context, step_name, agent_id, team_id, user_id
        )

    def guard_output(
        self,
        text: str | dict[str, Any],
        *,
        context: dict[str, Any] | None = None,
        step_name: str = "output",
        agent_id: str | None = None,
        team_id: str | None = None,
        user_id: str | None = None,
    ) -> EvaluationResult:
        """Run output guards, then output controls (sync)."""
        return run_sync(
            self._guard_text(
                "output", text, context, step_name, agent_id, team_id, user_id
            )
        )

    async def async_guard_output(
        self,
        text: str | dict[str, Any],
        *,
        context: dict[str, Any] | None = None,
        step_name: str = "output",
        agent_id: str | None = None,
        team_id: str | None = None,
        user_id: str | None = None,
    ) -> EvaluationResult:
        """Run output guards, then output controls (async)."""
        return await self._guard_text(
            "output", text, context, step_name, agent_id, team_id, user_id
        )

    def guard_tool_call(
        self,
        tool_name: str,
        tool_input: Any = None,
        *,
        context: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        """Evaluate a tool call against the policy (sync)."""
        step = Step(
            type="tool",
            name=tool_name,
            input=tool_input,
            context=context or {},
        )
        result = self._engine.evaluate_sync(step, stage="pre")
        handle_result(result, self._enforce, "pre")
        return result

    async def async_guard_tool_call(
        self,
        tool_name: str,
        tool_input: Any = None,
        *,
        context: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        """Evaluate a tool call against the policy (async)."""
        step = Step(
            type="tool",
            name=tool_name,
            input=tool_input,
            context=context or {},
        )
        result = await self._engine.evaluate(step, stage="pre")
        handle_result(result, self._enforce, "pre")
        return result

    # ------------------------------------------------------------------
    # Decorator
    # ------------------------------------------------------------------

    def control(
        self,
        *,
        step_type: Literal["tool", "llm"] = "llm",
        step_name: str | None = None,
        input_mapper: Callable | None = None,
        output_mapper: Callable | None = None,
        context_mapper: Callable | None = None,
    ) -> Callable:
        """Return a decorator that uses this instance's engine and enforce mode."""
        return control_decorator(
            engine=self._engine,
            step_type=step_type,
            step_name=step_name,
            enforce=self._enforce,
            input_mapper=input_mapper,
            output_mapper=output_mapper,
            context_mapper=context_mapper,
        )

