"""One owned provider slice, interpreted in memory before the tagged disk projection."""

import base64
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any, Never
from urllib.parse import urlparse

from ruamel.yaml.error import YAMLError as RuamelError
from yaml import YAMLError

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.engine.versions import index_of
from hermes_upgrade.lib.envfile import decode_input
from hermes_upgrade.lib.writers import config, jsonfiles
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine

AUTH = "auth.json"


def save_auth(home: HomeView, doc: dict, state: PassState) -> None:
    if not home.exists(AUTH) and state.extra.modeled_start is not True:
        return
    machine = state.machine
    image = jsonfiles.auth(state.target, doc, machine.now().isoformat(), platform=machine.platform)
    home.write_bytes(AUTH, image.data)
    if image.mode is not None:
        home.chmod(AUTH, image.mode)
        if state.extra.modeled_start is True:
            _secure_auth_parent(home, state)


def _secure_auth_parent(home: HomeView, state: PassState) -> None:
    # v2026.8.13:hermes_constants.py:811-828; install-tree guard starts at
    # v2026.9.7:hermes_constants.py:748-767. Unknown containment cannot authorize chmod.
    location = home.location()
    if len(PurePosixPath(location).parts) < 3:
        return
    has_tree_guard = index_of(state.target) >= index_of("0.21.1")
    if has_tree_guard and state.machine.inside_install_tree(location) is not False:
        return
    info = home.info()
    if info is not None and info.mode is not None and info.mode != 0o700 and info.owned_by_effective_user:
        home.chmod("", 0o700)


ANTHROPIC = ".anthropic_oauth.json"
SINGLETONS = ("nous", "openai-codex", "xai-oauth", "minimax-oauth")
ANTHROPIC_ENV = ("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY")

# Copied from hermes-agent v2026.8.13 hermes_cli/auth.py:137-140,265-544 and
# hermes_constants.py:1378; changes: core API key inputs only, no plugin registration or exchange.
ENV_INPUTS = {
    "openrouter": (("OPENROUTER_API_KEY",), "https://openrouter.ai/api/v1", ""),
    "openai-api": (("OPENAI_API_KEY",), "https://api.openai.com/v1", "OPENAI_BASE_URL"),
    "lmstudio": (("LM_API_KEY",), "http://127.0.0.1:1234/v1", "LM_BASE_URL"),
    "gemini": (
        ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        "https://generativelanguage.googleapis.com/v1beta",
        "GEMINI_BASE_URL",
    ),
    "zai": (("GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY"), "https://api.z.ai/api/paas/v4", "GLM_BASE_URL"),
    "kimi-coding": (("KIMI_API_KEY", "KIMI_CODING_API_KEY"), "https://api.moonshot.ai/v1", "KIMI_BASE_URL"),
    "kimi-coding-cn": (("KIMI_CN_API_KEY",), "https://api.moonshot.cn/v1", ""),
    "stepfun": (("STEPFUN_API_KEY",), "https://api.stepfun.ai/step_plan/v1", "STEPFUN_BASE_URL"),
    "arcee": (("ARCEEAI_API_KEY",), "https://api.arcee.ai/api/v1", "ARCEE_BASE_URL"),
    "gmi": (("GMI_API_KEY",), "https://api.gmi-serving.com/v1", "GMI_BASE_URL"),
    "actual": (("ACTUAL_API_KEY",), "https://api.actual.inc/v1", "ACTUAL_BASE_URL"),
    "minimax": (("MINIMAX_API_KEY",), "https://api.minimax.io/anthropic", "MINIMAX_BASE_URL"),
    "anthropic": (ANTHROPIC_ENV, "https://api.anthropic.com", "ANTHROPIC_BASE_URL"),
    "alibaba": (
        ("DASHSCOPE_API_KEY",),
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "DASHSCOPE_BASE_URL",
    ),
    "alibaba-coding-plan": (
        ("ALIBABA_CODING_PLAN_API_KEY", "DASHSCOPE_API_KEY"),
        "https://coding-intl.dashscope.aliyuncs.com/v1",
        "ALIBABA_CODING_PLAN_BASE_URL",
    ),
    "minimax-cn": (("MINIMAX_CN_API_KEY",), "https://api.minimaxi.com/anthropic", "MINIMAX_CN_BASE_URL"),
    "deepseek": (("DEEPSEEK_API_KEY",), "https://api.deepseek.com/v1", "DEEPSEEK_BASE_URL"),
    "xai": (("XAI_API_KEY",), "https://api.x.ai/v1", "XAI_BASE_URL"),
    "nvidia": (("NVIDIA_API_KEY",), "https://integrate.api.nvidia.com/v1", "NVIDIA_BASE_URL"),
    "ai-gateway": (("AI_GATEWAY_API_KEY",), "https://ai-gateway.vercel.sh/v1", "AI_GATEWAY_BASE_URL"),
    "opencode-zen": (("OPENCODE_ZEN_API_KEY",), "https://opencode.ai/zen/v1", "OPENCODE_ZEN_BASE_URL"),
    "opencode-go": (("OPENCODE_GO_API_KEY",), "https://opencode.ai/zen/go/v1", "OPENCODE_GO_BASE_URL"),
    "kilocode": (("KILOCODE_API_KEY",), "https://api.kilo.ai/api/gateway", "KILOCODE_BASE_URL"),
    "huggingface": (("HF_TOKEN",), "https://router.huggingface.co/v1", "HF_BASE_URL"),
    "xiaomi": (("XIAOMI_API_KEY",), "https://api.xiaomimimo.com/v1", "XIAOMI_BASE_URL"),
    "tencent-tokenhub": (("TOKENHUB_API_KEY",), "https://tokenhub.tencentmaas.com/v1", "TOKENHUB_BASE_URL"),
    "ollama-cloud": (("OLLAMA_API_KEY",), "https://ollama.com/v1", "OLLAMA_BASE_URL"),
    "azure-foundry": (("AZURE_FOUNDRY_API_KEY",), "", ""),
}

# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:159-209,242-261;
# changes: ordered dict model of the dataclass and its selected extra keys.
STATUS = (
    "last_status",
    "last_status_at",
    "last_error_code",
    "last_error_reason",
    "last_error_message",
    "last_error_reset_at",
)
FIELDS = (
    "id",
    "label",
    "auth_type",
    "priority",
    "source",
    "access_token",
    "refresh_token",
    *STATUS,
    "base_url",
    "expires_at",
    "expires_at_ms",
    "last_refresh",
    "inference_base_url",
    "agent_key",
    "agent_key_expires_at",
    "request_count",
)
EXTRA = frozenset(
    {
        "token_type",
        "scope",
        "client_id",
        "portal_base_url",
        "obtained_at",
        "expires_in",
        "agent_key_id",
        "agent_key_expires_in",
        "agent_key_reused",
        "agent_key_obtained_at",
        "tls",
        "secret_source",
        "secret_fingerprint",
        "failure_reason",
    }
)

# Copied from hermes-agent v2026.8.13 agent/credential_persistence.py:20-94; changes: none.
OWNED = frozenset(
    {
        ("anthropic", "hermes_pkce"),
        ("minimax-oauth", "oauth"),
        ("nous", "device_code"),
        ("openai-codex", "device_code"),
        ("xai-oauth", "device_code"),
    }
)
SAFE_NAMES = frozenset(
    {
        "secret_fingerprint",
        "secret_source",
        "token_type",
        "scope",
        "client_id",
        "agent_key_id",
        "agent_key_expires_at",
        "agent_key_expires_in",
        "agent_key_reused",
        "agent_key_obtained_at",
        "expires_at",
        "expires_at_ms",
        "expires_in",
        "last_refresh",
        *STATUS,
    }
)
SECRET_NAMES = frozenset(
    {
        "access_token",
        "refresh_token",
        "agent_key",
        "api_key",
        "apikey",
        "api_token",
        "auth_token",
        "authorization",
        "bearer_token",
        "client_secret",
        "credential",
        "credentials",
        "id_token",
        "oauth_token",
        "private_key",
        "secret_key",
        "session_token",
        "password",
        "secret",
        "token",
        "tokens",
    }
)
SECRET_SUFFIXES = (
    "_api_key",
    "_api_token",
    "_access_token",
    "_auth_token",
    "_refresh_token",
    "_bearer_token",
    "_client_secret",
    "_id_token",
    "_oauth_token",
    "_private_key",
    "_session_token",
    "_secret_key",
    "_password",
    "_secret",
    "_token",
    "_key",
)
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


@dataclass(slots=True, repr=False)
class Work:
    provider: str
    doc: dict
    raw_rows: list[dict]
    rows: list[dict]
    dirty: bool = False

    @property
    def is_custom(self) -> bool:
        return self.provider.startswith("custom:")


@dataclass(slots=True, repr=False)
class Fork:
    local: dict
    root: dict
    local_changed: bool = False
    root_changed: bool = False
    singleton: dict | None = None
    drop_local_singleton: bool = False
    ambiguous: bool = False
    protected_rows: list[dict] = field(default_factory=list)
    damaged: bool = False
    block_adopted: bool = False
    account_fold: bool = False  # A32: 0.21.1 joined two sign-ins of one account

    @property
    def pending(self) -> bool:
        return (
            self.local_changed
            or self.root_changed
            or self.singleton is not None
            or self.drop_local_singleton
            or self.damaged
        )


@dataclass(slots=True, repr=False)
class Memory:
    cfg: dict | None = None
    env: dict[str, str] = field(default_factory=dict)
    custom: dict[str, dict] = field(default_factory=dict)
    singleton: dict | None = None
    fallback_rows: bool = False
    damage: bool = False
    diagnostic: bool = False
    env_inputs: dict = field(default_factory=lambda: ENV_INPUTS)
    fork: Fork | None = None
    fallback_update_only: bool = False
    custom_candidates: bool = False
    modeled_start: bool | None = None
    defer_creation: bool = False
    store: str = AUTH  # The physical store whose rows the typed opener loads, by home name.
    borrowed_copy: bool = False  # Root rows loaded by a profile that saves them to its own store.


type State = PassState[Memory]

UNREADABLE = "Credential store could not be opened safely; pool changes withheld."


# Original: A03 names the physical store whose content stops the open (one report per store;
# a borrower names the root store it reads, so its report coincides with the root's) (P4-04).
# The receipt is a function of the store alone: every opener that stops on one store (typed
# open, fork projection, typed save) owes the identical item, which the engine coalesces.
def damaged_receipt(state: State) -> str:
    return f"{state.extra.store}: {UNREADABLE}"


# Original: stop the member with the store's canonical receipt.
def stop_damaged(state: State) -> Never:
    state.stop("A03", damaged_receipt(state))


# Original: the same named report as a hold, for a failure after the committed raw prefix.
def hold_damaged(state: State) -> None:
    state.hold("A03", damaged_receipt(state))


def mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:305-307;
# changes: string conversion only for the already-validated source or sanitizer's normalized input.
def manual(source: Any) -> bool:
    value = str(source or "").strip().lower()
    return value == "manual" or value.startswith("manual:")


# Copied from hermes-agent v2026.8.13 agent/credential_persistence.py:103-111; changes: none.
def borrowed(source: Any, provider: str) -> bool:
    value = str(source or "").strip().lower()
    return bool(value) and not manual(value) and (provider.strip().lower(), value) not in OWNED


# Copied from hermes-agent v2026.8.13 agent/credential_persistence.py:97-100,114-120; changes: combine.
def secret_name(key: str) -> bool:
    normalized = CAMEL.sub("_", key.strip()).lower().replace("-", "_").replace(".", "_")
    return normalized not in SAFE_NAMES and (
        normalized in SECRET_NAMES or normalized.endswith(SECRET_SUFFIXES)
    )


# Copied from hermes-agent v2026.8.13 agent/credential_persistence.py:123-148; changes: share the iterator.
def fingerprint(payload: dict) -> str | None:
    preferred = ("agent_key", "access_token", "refresh_token", "api_key", "token", "secret")
    for key in (*preferred, *(key for key in payload if secret_name(key))):
        value = payload.get(key)
        if value is not None and (text := str(value)):
            digest = hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()
            return f"sha256:{digest[:16]}"
    prior = payload.get("secret_fingerprint")
    return prior if isinstance(prior, str) and prior.startswith("sha256:") else None


# Copied from hermes-agent v2026.8.13 agent/credential_persistence.py:151-174; changes: none.
def sanitize(row: dict, provider: str) -> dict:
    if not borrowed(row.get("source"), provider):
        return dict(row)
    result = {key: value for key, value in row.items() if not secret_name(key)}
    if stamp := fingerprint(row):
        result["secret_fingerprint"] = stamp
    return result


# Copied from hermes-agent v2026.8.3 agent/credential_pool.py:156-164; changes: accepts a raw row.
def auth_type(provider: str, row: dict) -> str:
    token = row.get("access_token")
    if provider == "anthropic" and isinstance(token, str) and token.startswith("sk-ant-oat"):
        return "oauth"
    return str(row.get("auth_type") or "api_key")


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:345-372; changes: explicit local zone.
def timestamp(raw: Any, machine: Machine) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        numeric = float(raw)
        if numeric <= 0:
            return None
        return numeric / 1000.0 if numeric > 1_000_000_000_000 else numeric
    if isinstance(raw, str):
        value = raw.strip()
        if not value:
            return None
        try:
            numeric = float(value)
            return numeric / 1000.0 if numeric > 1_000_000_000_000 else numeric
        except ValueError:
            pass
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt.timestamp() if dt.tzinfo is not None else machine.local_timestamp(dt)
        except ValueError:
            return None
    return None


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:225-240;
# changes: no UUID allocated while probing or for an already materialized row.
GUEST_FIELDS = frozenset({"auth_method", "account_tier", "anon_token", "user_id", "org_id"})


def extra_fields(target: str) -> frozenset[str]:
    return EXTRA | GUEST_FIELDS if index_of(target) >= index_of("0.21.2") else EXTRA


# Copied from hermes-agent v2026.9.21 agent/credential_pool.py:211-240; changes: gate new fields.
def carried_fields(target: str) -> tuple[str, ...]:
    if index_of(target) < index_of("0.21.4"):
        return FIELDS
    cut = FIELDS.index("base_url")
    return (*FIELDS[:cut], "status_cleared_at", *FIELDS[cut:], "model_cooldowns")


def typed(row: dict, provider: str, machine: Machine, target: str) -> dict:
    data = {key: row[key] for key in carried_fields(target) if key in row}
    data.setdefault("label", row.get("source", provider))
    data.setdefault("auth_type", "api_key")
    data.setdefault("priority", 0)
    data.setdefault("source", "manual")
    data.setdefault("access_token", "")
    data.setdefault("request_count", 0)
    if isinstance(data.get("last_status_at"), str):
        data["last_status_at"] = timestamp(data["last_status_at"], machine)
    data.update(projected_extras(row, target))
    return data


def projected_extras(row: dict, target: str) -> dict:
    if index_of(target) >= index_of("0.21.4"):
        fields = {*carried_fields(target), "provider", "extra"}
        return {key: value for key, value in row.items() if key not in fields and value is not None}
    return {key: value for key, value in row.items() if key in extra_fields(target) and value is not None}


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:242-261; changes: ordered field projection.
def export(row: dict, provider: str, target: str) -> dict:
    data = {key: row.get(key) for key in carried_fields(target) if row.get(key) is not None or key in STATUS}
    data.update(projected_extras(row, target))
    return sanitize(data, provider)


# Copied from hermes-agent v2026.9.21 agent/credential_pool_model_cooldowns.py; changes: none.
def merge_model_cooldowns(*maps: object) -> dict[str, float]:
    merged = {}
    for cooldowns in maps:
        if isinstance(cooldowns, dict):
            for model, until in cooldowns.items():
                if isinstance(until, (int, float)):
                    merged[model] = max(float(until), merged.get(model, 0.0))
    return merged


# Copied from hermes-agent v2026.8.13 hermes_cli/auth.py:1659-1685 and
# agent/credential_pool.py:124-126,423-435; changes: injected clock; no concurrent-change inference.
def persisted_status_fields(target: str) -> tuple[str, ...]:
    return (*STATUS, "status_cleared_at") if index_of(target) >= index_of("0.21.4") else STATUS


def merge_status(row: dict, disk: dict, state: State) -> dict:
    original = row
    prior = disk.get("last_status")
    status_fields = persisted_status_fields(state.target)
    if "status_cleared_at" in status_fields:
        merged = merge_model_cooldowns(disk.get("model_cooldowns"), row.get("model_cooldowns"))
        if merged:
            row = {**row, "model_cooldowns": merged}
        cleared = timestamp(disk.get("status_cleared_at"), state.machine) or 0.0
        mem_time = timestamp(row.get("last_status_at"), state.machine) or 0.0
        if row.get("last_status") in ("dead", "exhausted") and cleared > mem_time:
            return {**row, **{key: disk.get(key) for key in status_fields}}
    if prior not in ("dead", "exhausted"):
        return row
    left, right = row.get("access_token"), disk.get("access_token")
    if left and right and left != right:
        return original
    try:
        machine = state.machine
        disk_time = timestamp(disk.get("last_status_at"), machine) or 0.0
        if disk_time <= (timestamp(row.get("last_status_at"), machine) or 0.0):
            return row
        if prior == "exhausted":
            until = timestamp(disk.get("last_error_reset_at"), machine)
            if until is None and disk_time:
                code = disk.get("last_error_code")
                ttl = 300 if code == 401 else 3600
                if (
                    code not in (401, 402)
                    and disk.get("failure_reason") == "billing_unverified"
                    and state.target != "0.20.1"
                ):
                    ttl = 60
                until = disk_time + ttl
            if until is None or until <= machine.now().timestamp():
                return row
        return {**row, **{key: disk.get(key) for key in status_fields}}
    except ValueError, TypeError, OverflowError, OSError:
        return row


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:301-302,2391-2447;
# changes: dry run needs no ID; generated ID allocated by the machine when persisting.
def reconcile(work: Work, state: State, *, apply: bool, fingerprint_rotation: bool = False) -> bool:
    entries = work.rows if apply else [dict(row) for row in work.rows]
    changed = False
    payloads, _, _ = sources(work, state)
    for payload in payloads:
        source = payload["source"]
        indices = [i for i, row in enumerate(entries) if row.get("source") == source]
        if not indices:
            if not apply:
                return True
            priority = max((row["priority"] for row in entries), default=-1) + 1
            row = {**payload, "priority": priority, "id": state.machine.new_uuid_hex()[:6]}
            row["auth_type"] = auth_type(work.provider, row)
            entries.append(typed(row, work.provider, state.machine, state.target))
            changed = True
            continue
        i, *duplicates = indices
        for index in reversed(duplicates):
            del entries[index]
        existing = entries[i]
        incoming = payload.get("access_token")
        updated = {
            **existing,
            **{
                key: value
                for key, value in payload.items()
                if value is not None
                and key not in ("id", "priority")
                and not (key == "label" and existing.get(key))
            },
        }
        changed_token = incoming is not None and incoming != existing.get("access_token")
        previous_fingerprint = existing.get("secret_fingerprint")
        # v2026.8.31 agent/credential_pool.py:2786-2802 compares the disk reference on rehydration.
        if (
            fingerprint_rotation
            and changed_token
            and not existing.get("access_token")
            and isinstance(previous_fingerprint, str)
            and previous_fingerprint
        ):
            changed_token = fingerprint({"access_token": incoming}) != previous_fingerprint
        if changed_token and existing.get("last_status") is not None:
            updated.update(dict.fromkeys(STATUS))
        updated["auth_type"] = auth_type(work.provider, updated)
        new_disk = export(updated, work.provider, state.target)
        # The release's writer merge can restore still-binding status even without a competing writer.
        original = {} if state.extra.borrowed_copy else next(
            (row for row in reversed(work.raw_rows) if row.get("id") == existing.get("id")), {}
        )
        if work.dirty or duplicates or new_disk != export(existing, work.provider, state.target):
            new_disk = merge_status(new_disk, original, state)
        if state.extra.fallback_update_only and state.extra.fork is not None:
            pool = mapping(state.extra.fork.root.get("credential_pool"))
            changed |= any(
                merge_status(new_disk, raw, state) != raw
                for raw in pool.get(work.provider, [])
                if raw.get("id") == existing.get("id")
            )
        else:
            changed |= bool(duplicates) or new_disk != export(existing, work.provider, state.target)
        entries[i] = updated
    return changed


# Copied from hermes-agent v2026.8.13 hermes_cli/auth.py:1253-1319,2305-2317;
# changes: return None on invalid envelope and do not write an empty fallback.
def auth_document(home: HomeView, target: str) -> dict | None:
    try:
        raw = jsonfiles.load(target, home.read_bytes(AUTH), family="auth")
    except FileNotFoundError:
        return {"version": 1, "providers": {}}
    except OSError, UnicodeError, json.JSONDecodeError, RecursionError:
        return None
    if not isinstance(raw, dict):
        return None
    if isinstance(raw.get("providers"), dict) or isinstance(raw.get("credential_pool"), dict):
        raw.setdefault("providers", {})
        nous = mapping(mapping(raw.get("providers")).get("nous"))
        try:
            url = (nous.get("portal_base_url") or "").strip()
            if url and urlparse(url).hostname == "api.nousresearch.com":
                nous["portal_base_url"] = "https://portal.nousresearch.com"
        except ValueError, AttributeError:
            return None
        return raw
    systems = raw.get("systems")
    if isinstance(systems, dict):
        providers = {"nous": systems["nous_portal"]} if "nous_portal" in systems else {}
        return {"version": 1, "providers": providers, "active_provider": "nous" if providers else None}
    return None


# Copied from hermes-agent v2026.8.13 hermes_cli/auth.py:1258-1299; changes: no fallback or logging.
def diagnostic_copy_needed(home: HomeView, target: str) -> bool:
    try:
        data = home.read_bytes(AUTH)
        jsonfiles.load(target, data, family="auth")
    except UnicodeError, json.JSONDecodeError, RecursionError:
        return True
    except OSError:
        return False
    return False


# Copied from hermes-agent v2026.8.13 hermes_cli/auth.py:1274-1285; changes: overlay verbatim save.
def stage_diagnostic(state: State) -> None:
    home = state.home
    try:
        original = home.info(AUTH)
        if original is None:
            return
        rel, image = jsonfiles.corrupt_auth(
            state.target, home.read_bytes(AUTH), original.mode, platform=state.machine.platform
        )
        old = home.info(rel)
        if old is None:
            home.copy(AUTH, rel)
        elif old.kind == "file" and home.read_bytes(rel) != image.data:
            stage = home.writable(rel)
            if image.mode is not None:
                home.chmod(rel, image.mode)
            stage.write_bytes(image.data)
        elif (
            old.kind == "file" and state.extra.modeled_start is True
            and image.mode is not None and old.mode != image.mode
        ):
            home.chmod(rel, image.mode)
    except OSError:
        # The release's best-effort copy cannot turn bad input into a writable empty store.
        return


# Copied from hermes-agent v2026.8.13 hermes_cli/config.py:3747-3767,3803-3821;
# changes: reuse the shared decoder, no memoization, secret-bearing values remain local.
def read_env(home: HomeView) -> dict[str, str]:
    try:
        decoded, _ = decode_input(home.read_bytes(".env"), repair=False)
    except OSError:
        return {}
    result = {}
    for body in re.split(r"\r\n|\r|\n", decoded):
        line = body.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = re.sub(r'\\(["\\])', r"\1", value[1:-1])
        elif len(value) >= 2 and value[0] == value[-1] == "'":
            value = value[1:-1]
        result[key.strip()] = value
    return result


# Copied from hermes-agent v2026.8.13 agent/anthropic_adapter.py:1514-1515,1661-1671;
# changes: distinguish missing backing (empty) from unreadable backing (unresolved).
def read_pkce(home: HomeView) -> dict | None:
    try:
        raw = jsonfiles.load("0.20.1", home.read_bytes(ANTHROPIC), family="pkce")
    except FileNotFoundError:
        return {}
    except OSError, UnicodeError, json.JSONDecodeError, RecursionError:
        return None
    return raw if isinstance(raw, dict) else None


def read_config(home: HomeView, target: str) -> dict | None:
    try:
        return config.load(target, home.read_bytes("config.yaml"))
    except FileNotFoundError:
        return {}
    except OSError, UnicodeError, ValueError, YAMLError, RuamelError:
        return None


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:438-466,510-518 and
# hermes_cli/config.py:1302-1402,1408-1410,1518-1529,1547-1581,2942-2950;
# changes: minimal compatibility view, no config interpolation, diagnostics or unused metadata.
def custom_entries(cfg: dict | None, target: str) -> dict[str, dict]:
    cfg = cfg or {}
    legacy = cfg.get("custom_providers")
    if legacy is not None and not isinstance(legacy, list):
        return {}
    legacy = legacy or []
    if target in ("0.20.1", "0.20.2", "0.20.3", "0.20.4", "0.20.5") and isinstance(
        cfg.get("custom_providers"), list
    ):
        rows = [row for row in legacy if isinstance(row, dict) and isinstance(row.get("name"), str)]
    else:
        rows = _compatible_entries(legacy, mapping(cfg.get("providers")))
    out = {}
    for row in rows:
        key = "custom:" + row["name"].strip().lower().replace(" ", "-")
        out.setdefault(key, row)
    return out


# Copied from hermes-agent v2026.8.27 agent/credential_pool.py:460-480 and
# v2026.8.13 hermes_cli/config.py:1302-1402,1408-1410,1518-1529,1547-1581,2942-2950;
# changes: keep only fields used to match/seeds pools; no managed settings, interpolation or logs.
def _compatible_entries(legacy: list, providers: dict) -> list[dict]:
    rows = []
    seen_keys = set()
    seen_names = set()
    for key, entry in [("", e) for e in legacy] + list(providers.items()):
        if not isinstance(entry, dict):
            continue
        flag = entry.get("enabled", True)
        enabled = (
            flag.strip().lower() not in {"false", "0", "no", "off"} if isinstance(flag, str) else bool(flag)
        )
        if key and not enabled:
            continue
        name = text(entry.get("name")) or str(key).strip()
        aliases = (entry.get("base_url", entry.get("baseUrl")), entry.get("url"), entry.get("api"))
        url = next((v for a in aliases if (v := text(a)) and valid_url(v)), "")
        if not name or not url:
            continue
        provider_key = str(key).strip().lower()
        model = text(entry.get("model") or entry.get("default_model", entry.get("defaultModel")))
        signature = (name.lower(), url.rstrip("/").lower(), model.lower())
        if provider_key in seen_keys or signature in seen_names:
            continue
        if provider_key:
            seen_keys.add(provider_key)
        seen_names.add(signature)
        rows.append(
            {
                "name": name,
                "base_url": url,
                "api_key": text(entry.get("api_key", entry.get("apiKey"))),
                "provider_key": provider_key,
            }
        )
    return rows


def valid_url(url: str) -> bool:
    if re.search(r"\{[^}]+\}", url):
        return True
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    return bool(parsed.scheme and parsed.netloc)


def text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def unresolved(value: str) -> bool:
    return value.startswith("op://") or "${" in value


# Copied from hermes-agent v2026.8.13 hermes_cli/auth.py:1784-1791; changes: use open document.
def suppressed(work: Work, source: str) -> bool:
    raw = mapping(work.doc.get("suppressed_sources")).get(work.provider)
    return isinstance(raw, (list, dict, str)) and source in raw


# Copied from hermes-agent v2026.8.13 hermes_cli/auth.py:2415-2425 and
# agent/credential_pool.py:292-298; changes: single offline projection, no exception payloads.
def token_label(token: Any, fallback: str) -> str:
    if isinstance(token, str) and token.count(".") == 2:
        payload = token.split(".")[1]
        try:
            claims = mapping(json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))))
        except ValueError, UnicodeError, RecursionError:
            claims = {}
        for key in ("email", "preferred_username", "upn"):
            if label := text(claims.get(key)):
                return label
    return fallback


# Copied from hermes-agent v2026.8.31 hermes_cli/auth.py:529-536; changes: inert API-key constants only.
def provider_env_inputs(target: str) -> dict:
    if index_of(target) >= index_of("0.21.0"):
        return {
            **ENV_INPUTS,
            "tencent-tokenplan": (
                ("TOKENPLAN_API_KEY",),
                "https://api.lkeap.cloud.tencent.com/plan/anthropic",
                "TOKENPLAN_BASE_URL",
            ),
        }
    return ENV_INPUTS


def env_value(env: dict[str, str], key: str) -> str:
    value = text(env.get(key))
    return "" if unresolved(value) else value


# Copied from hermes-agent v2026.8.13 hermes_cli/auth.py:640-665,1846-1958;
# changes: use only observed dotenv and configured/owned selections.
def explicit_anthropic(work: Work, memory: Memory) -> bool:
    if text(work.doc.get("active_provider")).lower() == "anthropic":
        return True
    cfg = memory.cfg or {}
    if text(mapping(cfg.get("model")).get("provider")).lower() == "anthropic":
        return True
    moa = mapping(cfg.get("moa"))
    for group in (moa, *mapping(moa.get("presets")).values()):
        group = mapping(group)
        refs = group.get("reference_models")
        slots = [*(refs if isinstance(refs, list) else []), group.get("aggregator")]
        if any(text(mapping(slot).get("provider")).lower() == "anthropic" for slot in slots):
            return True
    placeholders = {
        "*",
        "**",
        "***",
        "changeme",
        "your_api_key",
        "your_api_key_here",
        "your-api-key",
        "placeholder",
        "example",
        "dummy",
        "null",
        "none",
    }
    referenced = [
        r["source"].partition(":")[2].strip() for r in work.rows if str(r["source"] or "").startswith("env:")
    ]
    for key in (*ANTHROPIC_ENV[::2], *referenced):
        value = env_value(memory.env, key)
        if len(value) >= 4 and value.lower() not in placeholders:
            return True
    return any(
        manual(r["source"]) or r["source"].strip().lower() in ("device_code", "loopback_pkce", "hermes_pkce")
        for r in work.raw_rows
        if isinstance(r.get("source"), str)
    )


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:2497-2634,2743-2850;
# changes: file-backed owner only, no external acquisition. Return explicit pruning separately.
def singleton_sources(work: Work, state: State) -> tuple[list[dict], set[str], set[str]]:
    provider, memory = work.provider, state.extra
    if provider == "anthropic":
        if not explicit_anthropic(work, memory):
            return [], {"hermes_pkce", "claude_code"}, set()
        oauth_names = ANTHROPIC_ENV[:2]
        api_key = env_value(memory.env, "ANTHROPIC_API_KEY")
        scoped_unknown = not any(env_value(memory.env, name) for name in oauth_names)
        # v2026.9.21 P:2545-2553 (same at v2026.9.24) with agent/credential_sources.py:32-49.
        auth_cfg = mapping(memory.cfg).get("auth")
        external_disabled = index_of(state.target) >= index_of("0.21.4") and not (
            not isinstance(auth_cfg, dict) or bool(auth_cfg.get("adopt_external_logins", True))
        )
        if api_key and scoped_unknown:
            # Every tag reads `_env_file.get(key) or _get_secret(key, "")`, and
            # get_secret falls through to the process environment:
            # v2026.8.13 P:2527-2534 + agent/secret_scope.py; v2026.8.27 P:2607-2612;
            # v2026.9.7 P:2318-2321, secret_scope.py:106-116; v2026.9.14 P:2292-2295;
            # v2026.9.21 P:2531-2534. A dotenv miss (or empty assignment) is
            # therefore unknown, never an opt-out: no prune and no material
            # replacement on it, at any target (PC-4). Both tagged branches drop
            # `claude_code` under an explicit opt-out (the API-key branch drops both
            # sources at P:2535-2539, the other at P:2547-2553), so that deletion is
            # determined whichever way the unknown value falls (P4-05); `hermes_pkce`
            # is not: only the API-key branch drops it.
            if external_disabled:
                return [], {"hermes_pkce"}, {"claude_code"}
            return [], {"hermes_pkce", "claude_code"}, set()
        keep = set() if external_disabled else {"claude_code"}
        deleted = {"claude_code"} if external_disabled else set()
        local = memory.singleton
        if local and (token := local.get("accessToken")) and not suppressed(work, "hermes_pkce"):
            return (
                [
                    {
                        "source": "hermes_pkce",
                        "auth_type": "oauth",
                        "access_token": token,
                        "refresh_token": local.get("refreshToken"),
                        "expires_at_ms": local.get("expiresAt"),
                        "label": token_label(token, "hermes_pkce"),
                    }
                ],
                keep,
                deleted,
            )
        if local is None:
            keep.add("hermes_pkce")
        return [], keep, deleted
    local = memory.singleton or {}
    if provider == "nous":
        if local and not (
            str(local.get("access_token") or "").strip() or str(local.get("agent_key") or "").strip()
        ):
            return [], set(), {"device_code", "manual:device_code"}
        if not local or suppressed(work, "device_code"):
            return [], set(), set()
        keys = (
            "refresh_token",
            "expires_at",
            "token_type",
            "scope",
            "client_id",
            "portal_base_url",
            "inference_base_url",
            "agent_key",
            "agent_key_expires_at",
            "obtained_at",
            "expires_in",
            "agent_key_id",
            "agent_key_expires_in",
            "agent_key_reused",
            "agent_key_obtained_at",
        )
        seed = {key: local.get(key) for key in keys}
        if index_of(state.target) >= index_of("0.21.2"):
            seed.update((key, local.get(key)) for key in GUEST_FIELDS)
        token = local.get("access_token", "")
        seed.update(
            source="device_code",
            auth_type="oauth",
            access_token=token,
            label=str(local.get("label") or "").strip() or token_label(token, "device_code"),
        )
        if isinstance(local.get("tls"), dict):
            seed["tls"] = local["tls"]
        return [seed], set(), set()
    if provider == "minimax-oauth" and local.get("access_token") and not suppressed(work, "oauth"):
        token = local["access_token"]
        expiry = local.get("expires_at")
        try:
            dt = datetime.fromisoformat(expiry)
            epoch = dt.timestamp() if dt.tzinfo is not None else state.machine.local_timestamp(dt)
            ms = int(epoch * 1000)
        except ValueError, TypeError, OverflowError, OSError:
            ms = None
        return (
            [
                {
                    "source": "oauth",
                    "auth_type": "oauth",
                    "access_token": token,
                    "refresh_token": local.get("refresh_token"),
                    "expires_at_ms": ms,
                    "base_url": str(local.get("inference_base_url") or "").rstrip("/"),
                    "label": local.get("label") or token_label(token, "oauth"),
                }
            ],
            set(),
            set(),
        )
    urls = {"openai-codex": "https://chatgpt.com/backend-api/codex", "xai-oauth": "https://api.x.ai/v1"}
    tokens = mapping(local.get("tokens"))
    if provider in urls and (token := tokens.get("access_token")) and not suppressed(work, "device_code"):
        label = str(local.get("label") or "").strip() if provider == "openai-codex" else ""
        return (
            [
                {
                    "source": "device_code",
                    "auth_type": "oauth",
                    "access_token": token,
                    "refresh_token": tokens.get("refresh_token"),
                    "base_url": urls[provider],
                    "last_refresh": local.get("last_refresh"),
                    "label": label or token_label(token, "device_code"),
                }
            ],
            set(),
            set(),
        )
    return [], set(), set()


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:2861-2877,2922-3004 and
# hermes_cli/auth.py:620-636,830-849; changes: no ambient or remote endpoint discovery.
# Copied from hermes-agent v2026.9.21 agent/credential_pool.py:2839-2863; changes: installed dotenv only.
def env_candidates(keys, rows: list[dict], env: dict[str, str], target: str) -> list[str]:
    names = list(keys)
    if index_of(target) < index_of("0.21.4"):
        return names
    for base in keys:
        number = 2
        while env_value(env, name := f"{base}_{number}"):
            names.append(name)
            number += 1
    for row in rows:
        source = row.get("source")
        if isinstance(source, str) and source.startswith("env:"):
            name = source.partition(":")[2].strip()
            if name and name not in names:
                names.append(name)
    return names


def env_sources(work: Work, memory: Memory, target: str) -> list[dict]:
    spec = memory.env_inputs.get(work.provider)
    if not spec:
        return []
    keys, default, url_var = spec
    if url_var and unresolved(text(memory.env.get(url_var))):
        return []
    override = env_value(memory.env, url_var).rstrip("/")
    result = []
    for key in env_candidates(keys, work.rows, memory.env, target):
        token = env_value(memory.env, key)
        source = "env:" + key
        if not token or suppressed(work, source):
            continue
        url = override or default
        if not override and work.provider == "kimi-coding" and token.startswith("sk-kimi-"):
            url = "https://api.kimi.com/coding"
        if not override and work.provider == "zai":
            cached = mapping(mapping(memory.singleton).get("detected_endpoint"))
            if (
                not cached.get("base_url")
                or cached.get("key_hash") != hashlib.sha256(token.encode()).hexdigest()[:16]
            ):
                continue
            url = cached["base_url"]
        result.append(
            {"source": source, "auth_type": "api_key", "access_token": token, "base_url": url, "label": key}
        )
    return result


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:478-496,3042-3112;
# changes: use the installed config only and mark unresolved references as protected from pruning.
# Copied from hermes-agent v2026.9.7 agent/credential_pool.py:483-520; changes: use collected config rows.
def model_pool_keys(custom: dict[str, dict], url: str, candidates: bool) -> set[str]:
    for key, entry in custom.items():
        if str(entry.get("base_url") or "").strip().rstrip("/") != url:
            continue
        keys = {key}
        if candidates and (slug := text(entry.get("provider_key"))):
            keys.add(slug.lower().replace(" ", "-"))
        return keys
    return set()


def custom_sources(work: Work, memory: Memory) -> tuple[list[dict], set[str], set[str]]:
    result = []
    protected = set()
    if memory.cfg is None:
        return [], {row["source"] for row in work.rows}, set()
    entry = memory.custom.get(work.provider)
    if entry:
        name = str(entry.get("name") or "").strip()
        access = str(entry.get("api_key") or "").strip()
        url = str(entry.get("base_url") or "").strip().rstrip("/")
        source = "config:" + name
        if unresolved(access) or unresolved(url):
            protected.add(source)
        elif access and not suppressed(work, source):
            result.append(
                {
                    "source": source,
                    "auth_type": "api_key",
                    "access_token": access,
                    "base_url": url,
                    "label": name or source,
                }
            )
    model = mapping(memory.cfg.get("model"))
    url = str(model.get("base_url") or "").strip().rstrip("/")
    access = text(model.get("api_key")) or text(model.get("api"))
    if str(model.get("provider") or "").strip().lower() == "custom" and url and access:
        if unresolved(url) or unresolved(access):
            protected.add("model_config")
        else:
            matched = model_pool_keys(memory.custom, url, memory.custom_candidates)
            if work.provider in matched and not suppressed(work, "model_config"):
                result.append(
                    {
                        "source": "model_config",
                        "auth_type": "api_key",
                        "access_token": access,
                        "base_url": url,
                        "label": "model_config",
                    }
                )
    return result, protected, set()


def sources(work: Work, state: State) -> tuple[list[dict], set[str], set[str]]:
    memory = state.extra
    if work.is_custom:
        seeds, protected, deleted = custom_sources(work, memory)
        if memory.fallback_rows:
            return [], {row["source"] for row in work.rows}, set()
        return seeds, protected, deleted
    seeds, protected, deleted = singleton_sources(work, state)
    observed = {"hermes_pkce", "claude_code"} if work.provider == "anthropic" else set()
    protected |= {
        source
        for row in work.rows
        if isinstance(source := row.get("source"), str)
        and source not in observed
        and not suppressed(work, source)
    }
    if memory.fallback_rows and not memory.fallback_update_only:
        return [], protected, set()
    seeds.extend(env_sources(work, memory, state.target))
    if memory.fork is not None:
        protected_sources = {row.get("source", "manual") for row in memory.fork.protected_rows}
        seeds = [seed for seed in seeds if seed["source"] not in protected_sources]
    if memory.fallback_update_only:
        # A borrower upserts every seed into the rows it loaded (v2026.9.21 P:2393-2405): a new
        # source becomes an in-memory row that takes part in the rank (P:2454-2475) and is
        # dropped by the update-only write-through (P:857-893, by ID). It is not a stored row,
        # but the priorities it shifts on borrowed rows are written through.
        inherited = {
            source for row in work.rows if row.get("id") and isinstance(source := row.get("source"), str)
        }
        return seeds, protected | inherited, set()
    return seeds, protected, deleted
