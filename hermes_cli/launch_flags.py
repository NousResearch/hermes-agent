"""Canonical normalisation of the launch flags that are gateway ``session.create`` policy.

Two callers need the same answer to "what policy did this command line ask for": the built
``HermesCLI`` (``cli_init_mixin._gateway_launch``, which resumes the session) and
``gateway_session_store.typed_launch`` (``chat -c <title> --create-if-missing``, which creates it
before any CLI exists). A session frozen with one reading and resumed with another refuses its own
flags, so each normalisation lives here once and both callers go through it:

- :func:`resolve_startup_route`: ``-m`` / ``--provider`` / ``--base-url`` / ``--api-key`` against the
  profile config (aliases, ``provider:model``, ``moa:<preset>``).
- :func:`explicit_reasoning`, :func:`explicit_toolsets`, :func:`explicit_skills`.
- :func:`launch_policy`: the policy dict both callers send.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StartupRoute:
    """The route a command line selects, before any runtime credential resolution."""

    model: str | None  # config default or ``-m``, after alias / ``provider:model`` / ``moa:`` resolution
    config_model: str
    explicit_model: bool
    moa_provider: str | None
    startup_provider: str
    startup_base_url: str
    nested_provider: str | None
    config_provider: str | None
    explicit_provider: str | None  # what the command line (or its alias) chose, never the config default
    typed_provider: str | None  # ``--provider`` itself: the only pick a launch without ``-m`` sends
    default_alias_route: dict | None  # a URL-bearing ``model.default`` alias, with no flag overriding it
    api_key: str | None  # ``--api-key``, else the alias endpoint's own credential
    base_url: str | None


def resolve_startup_route(model, provider, api_key, base_url, config) -> StartupRoute:
    """Priority: command line > alias endpoint > config. ``config`` is the loaded CLI config."""
    from cli import _normalize_moa_model, _split_model_config_default
    model_config = config["model"]
    # A dict-valued default carries its own provider, which must feed requested_provider
    # instead of being replaced by the merged model.provider (typically "auto").
    config_model, nested_provider = _split_model_config_default(
        model_config.get("default") or model_config.get("model") or "")
    resolved = model or config_model or ""
    config_provider = model_config.get("provider") or os.getenv("HERMES_INFERENCE_PROVIDER")
    startup_provider = startup_base_url = startup_api_key = ""
    if resolved:
        from hermes_cli.model_switch import resolve_startup_model_route
        route = resolve_startup_model_route(
            resolved,
            explicit_provider=provider or "",
            current_provider=(provider or nested_provider or config_provider or ""),
            user_providers=config.get("providers"),
            custom_providers=config.get("custom_providers"),
        )
        if route is not None:
            resolved = route.model
            startup_provider, startup_base_url, startup_api_key = route.provider, route.base_url, route.api_key
    # ``moa:<preset>`` selects the MoA virtual provider before provider resolution so the
    # real provider never sees the unknown model; the prefix wins over --provider (#56828).
    moa_provider, resolved = _normalize_moa_model(resolved)
    return StartupRoute(
        model=resolved, config_model=config_model, explicit_model=bool(model), moa_provider=moa_provider,
        startup_provider=startup_provider, startup_base_url=startup_base_url,
        nested_provider=nested_provider, config_provider=config_provider,
        explicit_provider=moa_provider or provider or startup_provider or None,
        typed_provider=provider or None,
        default_alias_route=({"model": resolved, "provider": startup_provider or None}
                             if startup_base_url and not (model or provider or base_url) else None),
        # --api-key wins; otherwise a URL-bearing startup alias carries its own credential (#28660).
        api_key=api_key or startup_api_key or None,
        base_url=base_url or startup_base_url or None)


def explicit_reasoning(reasoning, *, warn=True) -> str | None:
    """``--reasoning`` as the policy value: stripped, and only when it parses. An unparseable one is
    warned about and ignored (the configured level stays), as the built CLI always did. ``warn=False``
    is for the pre-CLI read (``typed_launch``): the built CLI that follows warns, once."""
    if reasoning is None or not str(reasoning).strip():
        return None
    from cli import _parse_reasoning_config
    if _parse_reasoning_config(reasoning) is None:
        if warn:
            logger.warning("Unknown --reasoning '%s', keeping the configured level", reasoning)
        return None
    return str(reasoning).strip()


def explicit_toolsets(toolsets) -> list[str] | None:
    """A typed ``-t`` (comma string, or the several values Fire may pass) as a list, else None."""
    if isinstance(toolsets, str):
        toolsets = [toolsets]
    names = [name.strip() for item in toolsets or () for name in str(item).split(",")]
    return [name for name in names if name] or None


def effective_ignore_rules(flag) -> bool:
    from utils import is_truthy_value
    return bool(flag) or is_truthy_value(os.environ.get("HERMES_IGNORE_RULES"))


def explicit_skills(skills, *, ignore_rules, config) -> list[str] | None:
    """The ``-s/--skills`` names the gateway renders into the session once at creation. The
    ``skills.auto_load`` names are left out: the gateway's agent loads those itself."""
    from agent.skill_commands import resolve_auto_load_skills
    from cli import _parse_skills_argument
    requested = _parse_skills_argument(skills)
    auto = set() if ignore_rules else set(resolve_auto_load_skills(config))
    return [name for name in requested if name not in auto] or None


def launch_policy(*, model, explicit_model, provider, typed_provider, alias_route, resumed, api_key, base_url,
                  toolsets, reasoning, max_turns, checkpoints, pass_session_id, ignore_rules, run_budget,
                  verbose, skills) -> dict:
    """This run's explicit launch flags as ``session.create`` policy (main handed them to AIAgent).
    Unset flags are None: the gateway resolves the profile default."""
    # Without -m only a TYPED `--provider` is a pick (a config-default alias's provider is the gateway's to
    # resolve), and only for a NEW session: on a resume the frozen route stands. Its model is never sent:
    # the owner fills the entry default, which must not be alias-decoded like a typed -m.
    pick = provider if explicit_model else typed_provider
    if pick in {"", "auto"} or (not explicit_model and resumed):
        pick = None
    model = model if explicit_model else None
    if alias_route and not explicit_model and not resumed:
        # A URL-bearing default alias already sends its endpoint (and key): its model goes with them,
        # the owner never decodes a model beside an explicit endpoint.
        model, pick = alias_route["model"], alias_route["provider"]
    return {"model": model,
            "provider": pick,
            "api_key": api_key,
            "base_url": base_url,
            "toolsets": toolsets,
            "reasoning": reasoning,
            "max_turns": max_turns,
            "checkpoints": checkpoints or None,
            "pass_session_id": pass_session_id or None,
            "ignore_rules": ignore_rules or None,
            "run_budget": run_budget,
            "verbose": verbose or None,
            "skills": skills}


def _launch_from_args(args, *, with_default_alias) -> dict:
    from cli import CLI_CONFIG

    def typed(name):
        return getattr(args, name, None)

    route = resolve_startup_route(typed("model"), typed("provider"), typed("api_key"), typed("base_url"), CLI_CONFIG)
    # Only a typed --ignore-rules is policy to compare: HERMES_IGNORE_RULES is creation policy that
    # ``_creation_policy`` adds itself, and a resume checks just the typed flag. The env does still
    # decide whether ``skills.auto_load`` names are left out, as on the built CLI.
    typed_ignore_rules = bool(typed("ignore_rules"))
    auto_load_skipped = effective_ignore_rules(typed_ignore_rules)
    # No model, provider or base URL typed: whatever route the config's default alias brings is not typed.
    configured = route.default_alias_route is not None and not with_default_alias
    policy = launch_policy(
        model=route.model, explicit_model=route.explicit_model, provider=route.explicit_provider,
        typed_provider=route.typed_provider, resumed=False,
        alias_route=None if configured else route.default_alias_route,
        api_key=typed("api_key") if configured else route.api_key,
        base_url=None if configured else route.base_url,
        toolsets=explicit_toolsets(typed("toolsets")),
        reasoning=explicit_reasoning(typed("reasoning"), warn=False), max_turns=typed("max_turns"),
        checkpoints=typed("checkpoints"), pass_session_id=typed("pass_session_id"), ignore_rules=typed_ignore_rules,
        run_budget=typed("run_budget"), verbose=typed("verbose"),
        skills=explicit_skills(typed("skills"), ignore_rules=auto_load_skipped, config=CLI_CONFIG))
    return {key: value for key, value in policy.items() if value is not None and value is not False}


def typed_launch(args) -> dict:
    """What was typed on ``chat -c <title> --create-if-missing``, before a CLI exists to ask: the policy a
    reused session is held to, and what ``--tui`` cannot apply. Identity, not truthiness (``--max-turns 0``
    is a value). A ``model.default`` alias's route is configuration, not typed: see :func:`creation_launch`."""
    return _launch_from_args(args, with_default_alias=False)


def creation_launch(args) -> dict:
    """The policy the session a title creates is frozen with: :func:`typed_launch` plus the route of a
    URL-bearing ``model.default`` alias no flag overrides, as a fresh built CLI sends (``_gateway_launch``)."""
    return _launch_from_args(args, with_default_alias=True)
