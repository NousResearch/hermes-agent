"""Mixture-of-Agents configuration and slash-command helpers."""

from __future__ import annotations

import json
import math
import shlex
from copy import deepcopy
from typing import Any

from utils.booleans import parse_bool


def _coerce_bool(value: Any, default: bool = True) -> bool:
    """Retained for catalog plugin compatibility (hermes-council imports hermes_cli.moa_config._coerce_bool)."""
    if value is not None and not isinstance(value, str):
        return bool(value)
    return parse_bool(value, default)


DEFAULT_MOA_PRESET_NAME = "default"

DEFAULT_MOA_REFERENCE_MODELS: list[dict[str, str]] = [
    {"provider": "openai-codex", "model": "gpt-6.1-sol"},
    {"provider": "openrouter", "model": "deepseek/deepseek-v4-pro"}]

DEFAULT_MOA_AGGREGATOR: dict[str, str] = {
    "provider": "openrouter", "model": "anthropic/claude-opus-4.8"}

DEFAULT_MOA_REFERENCE_TIMEOUT: float | None = None


def _default_reference_models() -> list[dict[str, Any]]:
    return [{**slot, "enabled": True} for slot in deepcopy(DEFAULT_MOA_REFERENCE_MODELS)]


def _coerce_number(value: Any, cast, default=None, *, positive: bool = False):
    """Coerce ``value`` with ``cast`` (float/int); ``default`` when unset/blank/invalid.

    ``int`` also accepts float-looking strings ("3.0"). With ``positive`` the result must be > 0
    or ``default`` is returned. Non-finite floats always fall back to ``default``."""
    if value is None or value == "":
        return default
    try:
        number = cast(value)
    except (TypeError, ValueError, OverflowError):
        if cast is not int:
            return default
        try:
            number = int(float(value))
        except (TypeError, ValueError, OverflowError):
            return default
    if (cast is float and not math.isfinite(number)) or (positive and number <= 0):
        return default
    return number


def _coerce_reference_timeout(value: Any) -> float | None:
    """Finite positive advisor timeout, or None to inherit ``auxiliary.moa_reference.timeout``.

    No artificial cap: long-thinking advisor models legitimately run far beyond five minutes."""
    if isinstance(value, bool):
        return DEFAULT_MOA_REFERENCE_TIMEOUT
    return _coerce_number(value, float, DEFAULT_MOA_REFERENCE_TIMEOUT, positive=True)


def _coerce_fanout(value: Any) -> str:
    """Normalize the fan-out cadence to ``per_iteration`` | ``user_turn`` | ``every_n:<N>`` (N >= 2);
    the mapping form ``{mode: every_n, n: N}`` becomes the string, ``every_n:1`` collapses to
    ``per_iteration``, anything unparseable falls back to ``user_turn`` (the cheapest cadence).

    The ``every_n`` cadence also accepts the mapping form ``{mode: every_n, n: N}`` from hand-edited YAML
    and normalizes it to the canonical string, so the rest of the pipeline (presets, flattened view,
    runtime) only ever sees one shape. See #67199.
    """
    def _every_n(n: int) -> str:
        return f"every_n:{n}" if n >= 2 else ("per_iteration" if n == 1 else "user_turn")

    if isinstance(value, dict):
        # Non-every_n mapping modes fall through to the string path (e.g. {mode: user_turn}).
        mode = str(value.get("mode") or "").strip().lower()
        if mode == "every_n":
            return _every_n(_coerce_number(value.get("n"), int, 0))
        value = mode
    mode = str(value or "").strip().lower()
    if mode in {"per_iteration", "user_turn"}:
        return mode
    if mode.startswith("every_n"):
        _, sep, rest = mode.partition(":")
        return _every_n(_coerce_number(rest.strip(), int, 0) if sep else 0)
    return "user_turn"


def coerce_privacy_filter(value: Any) -> str:
    """Normalize ``moa.privacy_filter`` to '' (off, the default), 'display', or 'full'.

    ``false``/``None``/unknown values land on '' so a hand-edited config degrades to prior
    behavior. 'display' redacts user-visible surfaces only (reference blocks in the UI and saved
    MoA trace records).

    - ``''`` (empty string): filter off — the default. The aggregator still sees raw advisor text, so answer
    quality is unaffected. - ``'full'``: additionally redact the advisor text injected into the aggregator
    prompt (issue #59959's literal ask). A hand-edited boolean ``true`` maps here because the issue framed
    the toggle as "redact before passing to the aggregator".
    """
    if value is True:
        return "full"
    if value is None or value is False:
        return ""
    mode = str(value).strip().lower()
    return mode if mode in {"display", "full"} else ("full" if mode in {"true", "on", "yes", "1"} else "")


def _clean_reasoning_effort(value: Any) -> str | None:
    """Canonical per-slot reasoning effort, or None when unset/invalid."""
    from hermes_constants import parse_reasoning_effort
    parsed = None if value is None or value is True else parse_reasoning_effort(value)
    if parsed is None:
        return None
    return "none" if parsed.get("enabled") is False else parsed.get("effort")


def _slot_problem(slot: Any) -> str | None:
    """Human-readable problem for a slot ``_clean_slot`` would drop; None when complete and valid.

    Mirrors ``_clean_slot`` exactly so the write-boundary validator (``validate_moa_payload``) and
    the tolerant runtime normalizer can never disagree about what is acceptable."""
    if not isinstance(slot, dict):
        return "must be an object with 'provider' and 'model'"
    provider = str(slot.get("provider") or "").strip()
    model = str(slot.get("model") or "").strip()
    if not provider and not model:
        return "provider and model are required"
    if not provider:
        return "provider is required"
    if not model:
        return f"model is required (provider '{provider}' has no model selected)"
    # MoA is a virtual provider whose presets are themselves MoA runs; allowing one as a slot
    # would create a recursive MoA tree that the runtime guards only catch mid-turn.
    if provider.lower() == "moa":
        return "the Mixture of Agents provider cannot be used inside a preset (recursive MoA)"
    return None


def _clean_slot(slot: Any, *, include_enabled: bool = False) -> dict[str, Any] | None:
    # Any slot ``_slot_problem`` rejects is dropped, falling back to the preset's defaults.
    if _slot_problem(slot) is not None:
        return None
    clean: dict[str, Any] = {"provider": str(slot["provider"]).strip(), "model": str(slot["model"]).strip()}
    effort = _clean_reasoning_effort(slot.get("reasoning_effort"))
    if effort:
        clean["reasoning_effort"] = effort

    if include_enabled:
        clean["enabled"] = _coerce_bool(slot.get("enabled"), True)
    return clean


def _reference_slots(raw_refs: Any) -> list:
    """``reference_models`` as a list: a JSON string (hand-edited config.yaml) is decoded, a single
    mapping is wrapped, and any other scalar / bad type degrades to ``[]`` instead of crashing."""
    if isinstance(raw_refs, str):
        try:
            raw_refs = json.loads(raw_refs)
        except (json.JSONDecodeError, ValueError):
            raw_refs = []
    if not isinstance(raw_refs, list):
        raw_refs = [raw_refs] if isinstance(raw_refs, dict) else []
    return raw_refs


def validate_moa_payload(raw: Any) -> list[str]:
    """Return the problems ``normalize_moa_config`` would silently paper over (empty = safe to save).

    Read-time tolerance (a hand-edited config degrades to defaults instead of crashing) is a
    corruption engine at write time: a half-filled slot would silently replace the whole preset.

    ``normalize_moa_config`` is deliberately tolerant: at *read* time a hand-edited config must degrade to
    defaults rather than crash the agent. API write paths call this first and reject invalid payloads loudly
    instead of saving something the user never chose. See #64156.
    """
    if not isinstance(raw, dict):
        return ["MoA config must be an object"]

    presets_raw = raw.get("presets")
    # Legacy flat payload: the top-level object is the default preset.
    presets: dict[Any, Any] = presets_raw if isinstance(presets_raw, dict) and presets_raw else {DEFAULT_MOA_PRESET_NAME: raw}

    problems: list[str] = []
    for name, preset in presets.items():
        label = str(name or "").strip() or "(unnamed)"
        if not isinstance(preset, dict):
            problems.append(f"preset '{label}': must be an object")
            continue

        refs = preset.get("reference_models")
        if not isinstance(refs, list):
            refs = [refs] if isinstance(refs, dict) else []
        issues = [(index, _slot_problem(slot)) for index, slot in enumerate(refs)]
        problems.extend(f"preset '{label}' reference {index + 1}: {issue}" for index, issue in issues if issue)
        if all(issue for _, issue in issues):
            problems.append(f"preset '{label}': needs at least one complete reference model")

        agg_issue = _slot_problem(preset.get("aggregator"))
        if agg_issue:
            problems.append(f"preset '{label}' aggregator: {agg_issue}")
    return problems


def _slot_names(*slots: dict[str, str]) -> str:
    return ", ".join(f"{slot['provider']}:{slot['model']}" for slot in slots)


def dropped_slot_notices(moa: Any, only_preset: str | None = None) -> list[str]:
    """One line per configured slot of ``moa.presets`` that ``_normalize_preset`` drops, naming what
    runs in its place. A slot nobody configured is not a problem: its default is the documented value."""
    presets = moa.get("presets") if isinstance(moa, dict) else None
    # Keyed as ``normalize_moa_config`` keys them, so a padded name finds the preset that runs.
    by_name = {str(name or "").strip(): preset for name, preset in presets.items()} if isinstance(presets, dict) else {}
    notices: list[str] = []
    for name, preset in by_name.items():
        if not name or not isinstance(preset, dict) or (only_preset is not None and name != only_preset.strip()):
            continue
        fix = f"Give it both a provider and a model, or run `hermes moa configure {shlex.quote(name)}`."
        problem = _slot_problem(preset["aggregator"]) if preset.get("aggregator") is not None else None
        if problem:
            fallback = _slot_names(DEFAULT_MOA_AGGREGATOR)
            notices.append(f"⚠ MoA preset '{name}' ignores its aggregator ({problem}) and uses {fallback}. {fix}")
        raw_refs = preset.get("reference_models")
        problems = [_slot_problem(slot) for slot in _reference_slots(raw_refs)]
        defaults = f"uses the default reference models ({_slot_names(*DEFAULT_MOA_REFERENCE_MODELS)})"
        if raw_refs and not problems:
            notices.append(
                f"⚠ MoA preset '{name}' ignores its reference_models (must be a list of objects with 'provider' "
                f"and 'model') and {defaults}. {fix}")
        outcome = defaults if all(problems) else "runs without it"
        notices.extend(
            f"⚠ MoA preset '{name}' ignores reference model {index} ({problem}) and {outcome}. {fix}"
            for index, problem in enumerate(problems, start=1) if problem)
    return notices


def config_set_slot_notice(user_config: dict[str, Any], parts: list[str]) -> str:
    """What ``hermes config set`` says when the MoA preset it just wrote to has a slot the runtime drops.
    A warning, not a refusal: provider and model are separate keys, so one is always written first."""
    if parts[:2] != ["moa", "presets"]:
        return ""
    from hermes_cli.config import _greedy_literal_match
    moa = user_config.get("moa")
    # An unescaped dotted name was written to the preset this match finds, not to ``parts[2]``.
    match = _greedy_literal_match(moa.get("presets"), parts[2:]) if isinstance(moa, dict) else None
    return "\n".join(dropped_slot_notices(moa, match[0] if match else None))


def _normalize_preset(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {}

    cleaned = (_clean_slot(item, include_enabled=True) for item in _reference_slots(raw.get("reference_models")))
    refs = [item for item in cleaned if item is not None]
    policy = str(raw.get("degraded_reference_policy") or "loud").strip().lower()
    return {
        "enabled": _coerce_bool(raw.get("enabled"), True),
        "reference_models": refs or _default_reference_models(),
        "aggregator": _clean_slot(raw.get("aggregator")) or deepcopy(DEFAULT_MOA_AGGREGATOR),
        # None means 'don't send it — provider default applies'.
        "reference_temperature": _coerce_number(raw.get("reference_temperature"), float),
        "aggregator_temperature": _coerce_number(raw.get("aggregator_temperature"), float),
        "reference_timeout": _coerce_reference_timeout(raw.get("reference_timeout")),
        # Failed-advisor disclosure policy; unknown values fail loud.
        "degraded_reference_policy": policy if policy in {"loud", "silent"} else "loud",

        # "user_turn" (default, cheapest): advisors run ONCE per user turn; "per_iteration": every
        # tool iteration; "every_n:<N>": first iteration of each turn and every Nth after.
        "fanout": _coerce_fanout(raw.get("fanout"))}


_FLAT_PRESET_KEYS = (
    "reference_models", "aggregator", "reference_temperature", "aggregator_temperature",
    "reference_timeout", "degraded_reference_policy",
    "fanout", "enabled")


# Aggregator slot fields ``_clean_slot`` reads, accepted under any preset name (the schema walk only
# knows the seeded ``default`` preset's provider/model). As there, a slot left without provider or model
# is dropped by the normalizer and the default aggregator applies. The ``fanout`` mapping keys keep the
# notice: ``n`` only takes effect beside ``mode: every_n`` (either one alone normalizes to ``user_turn``),
# and ``fanout every_n:N`` sets the cadence in one write.
_AGGREGATOR_SLOT_FIELDS = frozenset({"provider", "model", "reasoning_effort"})


def is_preset_field_path(parts: list[str]) -> bool:
    """True for a split ``moa.presets.<name>.<field>`` path whose field ``_normalize_preset`` reads, or
    ``moa.presets.<name>.aggregator.<slot field>``.

    ``<name>`` may be anything except blank or whitespace-padded: :func:`normalize_moa_config` strips
    names, so a ``" review "`` entry would silently replace the ``review`` preset. Such a path is
    not a field path and keeps the unknown-key notice.
    """
    if len(parts) not in (4, 5) or parts[:2] != ["moa", "presets"] or parts[3] not in _FLAT_PRESET_KEYS:
        return False
    if not parts[2] or parts[2] != parts[2].strip():
        return False
    return len(parts) == 4 or (parts[3] == "aggregator" and parts[4] in _AGGREGATOR_SLOT_FIELDS)


# When the reference fan-out runs. "user_turn" (default) runs the advisors ONCE per user turn (the original
# MoA shape, and the cheapest cadence — #67199): the aggregator gets their upfront plan-level advice, then
# acts alone for the rest of the tool loop. "per_iteration" re-runs the advisors whenever the advisory view
# changes — i.e. every tool iteration, so advice tracks live task state at the cost of multiplying advisor
# spend by tool-loop depth. "every_n:<N>" (N >= 2) is the middle ground: advisors run on the first iteration
# of each user turn and every Nth tool iteration after it; in-between iterations reuse the cached guidance
# from the last advisor run. Also accepts the mapping form {mode: every_n, n: N}, normalized to the
# canonical string.
def normalize_moa_config(raw: Any) -> dict[str, Any]:
    """Return validated MoA config with named presets."""
    if not isinstance(raw, dict):
        raw = {}

    presets_raw = raw.get("presets")
    presets: dict[str, dict[str, Any]] = {}
    if isinstance(presets_raw, dict):
        for name, preset in presets_raw.items():
            clean_name = str(name or "").strip()
            if clean_name:
                presets[clean_name] = _normalize_preset(preset)
    if not presets:  # Legacy flat config becomes the default preset.
        presets[DEFAULT_MOA_PRESET_NAME] = _normalize_preset(raw)

    default_name = str(raw.get("default_preset") or "").strip()
    if not default_name or default_name not in presets:
        default_name = next(iter(presets))  # never empty: legacy flat config seeds the default

    active_name = str(raw.get("active_preset") or "").strip()
    if active_name not in presets:
        active_name = ""
    return {
        "default_preset": default_name,
        "active_preset": active_name,
        "presets": presets,
        # Compatibility/flattened view for existing dashboard/desktop callers.
        **{key: deepcopy(presets[default_name][key]) for key in _FLAT_PRESET_KEYS},
        # MoA-level (not per-preset) toggle; see coerce_privacy_filter for the modes.
        "privacy_filter": coerce_privacy_filter(raw.get("privacy_filter"))}


def resolve_moa_preset(config: Any, name: str | None = None) -> dict[str, Any]:
    cfg = normalize_moa_config(config)
    preset_name = str(name or cfg.get("default_preset") or DEFAULT_MOA_PRESET_NAME).strip()
    preset = cfg["presets"].get(preset_name)
    if preset is None:
        from agent.errors import MoAPresetNotFoundError
        available = ", ".join(cfg["presets"]) or "(none)"
        raise MoAPresetNotFoundError(
            f"MoA preset '{preset_name}' was not found. Available presets: "
            f"{available}. Run `hermes moa list`.")
    return deepcopy(preset)


def skip_deep_merge(prefix: str, key: str) -> bool:
    """True when the generic missing-config recursion must NOT descend into this section key.

    ``moa.presets`` is a named map; a present-but-partial user map is authoritative
    (see :func:`apply_user_moa_presets`), so the new-key probe must not imply a
    union into it.
    """
    return prefix == "moa" and key == "presets"


def apply_user_moa_presets(merged: dict[str, Any], raw: Any) -> None:
    """Treat an explicit user MoA preset map as authoritative.

    ``moa.presets`` is a named map. Generic default merging must not union the
    schema's built-in names into a user map, because that resurrects presets
    the user deleted. An omitted ``moa.presets`` key still receives defaults;
    an explicit empty map remains empty. Called by the config load/merge paths
    right after ``_deep_merge``.
    """
    raw_moa = raw.get("moa") if isinstance(raw, dict) else None
    if not isinstance(raw_moa, dict) or "presets" not in raw_moa:
        return
    raw_presets = raw_moa.get("presets")
    if not isinstance(raw_presets, dict):
        return
    merged_moa = merged.get("moa")
    if not isinstance(merged_moa, dict):
        return
    merged_moa["presets"] = deepcopy(raw_presets)


def exact_moa_preset_name(config: Any, text: str) -> str | None:
    """Return the preset name iff ``text`` exactly matches an *enabled* preset.

    Used by the no-explicit-provider switch path for a bare ``/model <preset>``. Because the match
    is implicit it honors the per-preset ``enabled`` opt-out: a plain model switch that collides
    with a disabled preset's name must not silently pivot onto the MoA provider. Explicit
    ``--provider moa`` / picker selection bypasses this, so disabled presets stay reachable.

    See #55187.
    """
    wanted = str(text or "").strip()
    if not wanted:
        return None
    preset = normalize_moa_config(config)["presets"].get(wanted)
    return None if preset is None or not preset.get("enabled", True) else wanted


def moa_usage() -> str:
    return "Usage: /moa <prompt>  (runs one prompt through the default MoA preset, then restores your model; pick a preset from the model picker to switch for the session)"
