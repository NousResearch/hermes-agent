"""One pre-update snapshot; only the raw candidate is writable. Never load a plugin."""

import ast
import codecs
import re
from copy import deepcopy
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib import effective_config as effective
from hermes_upgrade.lib import envfile, jsonio
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import Deviation, PassState

INSTALLED = "_left_core_installed"
SCOPED = "_left_core_scoped"
USED = "_left_core_used"
SPLIT = Deviation(
    "C55",
    "Withhold creation on unresolved split use; carry only safe home browser settings",
    "A first stamp erases age evidence; external paths and administrator values cannot be copied.",
    "PASSES.md#4-notices config-split-use",
)
OFFLINE = Deviation(
    "H03",
    "Only persisted use and existing local trees; no installer or live inputs",
    "External credentials and plugin installation cannot be reproduced offline.",
    "home-layout.md#left-core-preserve-scope",
)

# Extracted for every v0.23.1..v1.0.2: hermes_cli/platforms.py PLATFORMS keys plus git grep -l .
# plugins/platforms/*/plugin.yaml parent names, moved row platform names, acp, msgraph_webhook, relay.
# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/platform_use.py:197-211; changes:
# freeze union.
PLATFORMS = [
    "a2a",
    "acp",
    "api_server",
    "bluebubbles",
    "buzz",
    "cli",
    "cron",
    "dingtalk",
    "discord",
    "email",
    "feishu",
    "google_chat",
    "homeassistant",
    "irc",
    "line",
    "matrix",
    "mattermost",
    "msgraph_webhook",
    "ntfy",
    "photon",
    "qqbot",
    "raft",
    "relay",
    "signal",
    "simplex",
    "slack",
    "sms",
    "teams",
    "telegram",
    "webhook",
    "wecom",
    "wecom_callback",
    "weixin",
    "whatsapp",
    "whatsapp_cloud",
    "yuanbao",
]


@dataclass
class Memory:
    original: bytes | None
    raw: dict
    config: dict
    env: dict
    pins: frozenset[str]
    valid: bool
    additions: dict = field(default_factory=dict)
    order: tuple = ()
    browser: dict | None = field(default_factory=dict)  # None: first-stamp moves not carried (C52)
    secrets: dict = field(default_factory=dict)  # the home's .env as the profile tokenizer reads it
    rejected: set = field(default_factory=set)  # rows whose write the release refuses (omission guard)
    error: str | None = None  # unreadable input: reported, nothing converted in this home
    merge_checked: bool = False  # merge_rejected() ran for this snapshot


type State = PassState[Memory]


class Unknown(Exception):
    """An unresolved input cannot prove a positive or the absence of a veto."""


def known(value):
    if value is effective.UNRESOLVED or value is effective.NOT_REPRODUCIBLE:
        raise Unknown
    return value


def block(value):
    return value if isinstance(known(value), dict) else {}


def items(value):
    return value if isinstance(known(value), list) else []


def text(value):
    return str(known(value) or "").strip()


def setting(state, key):
    return known(effective.lookup(state.extra.config, key))


def env(state, name):
    return text(state.extra.env.get(name))


# Copied from hermes-agent v0.21.6 agent/secret_scope.py:257-276; changes: none.
def _strip_inline_comment(value):
    value = value.strip()
    if not value:
        return value
    quote = value[0]
    if quote in ("'", '"'):
        i = 1
        while i < len(value):
            ch = value[i]
            if quote == '"' and ch == "\\":
                i += 2
                continue
            if ch == quote:
                return value[: i + 1] if value[i + 1 :].lstrip().startswith("#") else value
            i += 1
        return value
    return re.split(r"\s+#", value, maxsplit=1)[0].strip()


# Copied from hermes-agent v0.21.6 agent/secret_scope.py:279-295; changes: none.
def _parse_env_value(raw_value):
    value = raw_value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        quoted = value[1:-1]
        parsed = []
        i = 0
        while i < len(quoted):
            escaped = quoted[i] == "\\" and quoted[i + 1 : i + 2] in ('"', "\\")
            parsed.append(quoted[i + 1] if escaped else quoted[i])
            i += 2 if escaped else 1
        return "".join(parsed)
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1]
    return value


# The profile-local, non-interpolating `load_env_file` the left-core use checks call on the home's own
# .env (v0.21.6 hermes_cli/left_core_migration.py:79-97; v1.0.2 left_core_migration/platform_use.py:24):
# a raw presence test, `${VAR}` stays literal. Through 0.23.5 its own tokenizer (identical bodies at
# v0.21.6 agent/secret_scope.py:324-348, v0.22.5, v0.23.5); from 0.23.6 the dotenv grammar without
# interpolation (v0.23.6 hermes_cli/env_loader.py:415-436, v1.0.2 hermes_cli/profile_env.py:131-134).
# Copied from hermes-agent v0.21.6 agent/secret_scope.py:324-348; changes: bytes in, no cache.
def secrets(data: bytes, target: str) -> dict:
    if since(target, "0.23.6"):
        return {b.name: b.raw for b in envfile.bindings(data, target) if b.raw is not None}
    data = data.removeprefix(codecs.BOM_UTF8)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    result = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key:
            result[key] = _parse_env_value(_strip_inline_comment(value))
    return result


def document(home: HomeView, path: str) -> dict:
    try:
        return block(jsonio.loads(home.read_bytes(path).decode("utf-8-sig"))) if home.is_file(path) else {}
    except OSError, ValueError:
        return {}


# Copied from hermes-agent v0.21.6 hermes_cli/toolset_validation.py:12-30; changes: annotations omitted.
def selection(value):
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            parsed = ast.literal_eval(value.strip())
        except ValueError, SyntaxError:
            return None
        if isinstance(parsed, list):
            return list(map(str, parsed))
    return None


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/homes.py:101-114; changes:
# older list-only reader.
def listed(state, own, names):
    raw = state.extra.raw
    rows = block(raw.get("platform_toolsets"))
    values = [selection(v) if since(state.target, "0.23.6") else v for k, v in rows.items() if k != own]
    return any(str(x) in names for v in [*values, raw.get("toolsets")] for x in items(v))


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/homes.py:123-157; changes:
# effective lists only. A known matching entry decides even beside an unresolved one (the tag tests
# `any(str(n) in ...)`, v0.22.6 hermes_cli/left_core_migration.py:152-162); only an unresolved entry
# without a known match is unknown.
def plugins(state, key, *names):
    unknown = False
    for x in items(setting(state, "plugins." + key)):
        if x is effective.UNRESOLVED or x is effective.NOT_REPRODUCIBLE:
            unknown = True
        elif x in names:
            return True
    if unknown:
        raise Unknown
    return False


# Original: three-valued OR of independent use tests: a proved positive wins over an unknown sibling.
def either(*tests):
    unknown = False
    for test in tests:
        try:
            if test():
                return True
        except Unknown:
            unknown = True
    if unknown:
        raise Unknown
    return False


# gateway/config.py:547-576: fold untyped fields under explicit extra. Only use fields consumed below.
# Copied from hermes-agent v1.0.2 gateway/config_loader.py:149-183; changes: merge a single platform.
def platform(state, name):
    row = block(block(document(state.home, "gateway.json").get("platforms")).get(name)).copy()
    authored = {}
    for key in ("gateway.platforms.", "platforms.", "gateway."):
        part = block(setting(state, key + name))
        extra = {**block(row.get("extra")), **block(part.get("extra"))}
        if "enabled" in part:
            extra["_enabled_explicit"] = True
        authored.update(block(part.get("extra")))
        row.update(part, extra=extra)
    extra = {k: v for k, v in row.items() if k not in ("enabled", "token", "extra")}
    extra.update(row.get("extra", {}))
    if since(state.target, "0.23.1"):
        root = block(setting(state, name))
        if "enabled" in root:
            row["enabled"] = root["enabled"]
        extra.update({k: v for k, v in root.items() if k not in ("enabled", "token", "extra")})
        extra.update(block(root.get("extra")))
        extra.update(authored)
    return row, extra


# Extracted for every v0.21.6..v0.23.5: gateway/config.py `Platform` values plus bundled
# plugins/platforms/<dir>/ with __init__.py and plugin.yaml (yuanbao is a Platform value until v0.23.0).
GATEWAY_PLATFORMS = frozenset({
    "a2a", "api_server", "bluebubbles", "buzz", "dingtalk", "discord", "email", "feishu", "google_chat",
    "irc", "line", "local", "matrix", "mattermost", "msgraph_webhook", "ntfy", "photon", "qqbot", "raft",
    "relay", "signal", "simplex", "slack", "sms", "teams", "telegram", "webhook", "wecom",
    "wecom_callback", "weixin", "whatsapp", "whatsapp_cloud",
})


# Copied from hermes-agent v0.22.5 gateway/config_loader.py:139-172 (`merge_platform_sections`, the same
# function at v0.21.6..v0.23.5 by `ast` comparison); changes: only find where the merge raises. Every
# platform block is merged, not only `name`'s, and `{**existing.get("extra", {}), **block.get("extra",
# {})}` raises TypeError for a non-mapping `extra` (a scalar, a list, null) in any merged block or in
# the gateway.json entry a block is merged onto. A `gateway.<key>` block is merged when `key` is `name`
# or a Platform (gateway/config.py `_missing_`: a value, a bundled or a runtime-registered plugin
# platform, stripped and lowercased); the runtime registry cannot be read offline, so another non-blank
# text key raises Unknown. Returns the dotted path of the first block that makes the merge raise, or None.
def merge_rejects(state, name):
    def mapping(value):
        return value if isinstance(value, dict) else {}

    legacy = mapping(document(state.home, "gateway.json").get("platforms"))
    nested = mapping(effective.lookup(state.extra.config, "gateway"))
    platforms = GATEWAY_PLATFORMS if since(state.target, "0.23.1") else GATEWAY_PLATFORMS | {"yuanbao"}
    keyed = {k: v for k, v in nested.items() if k != "platforms" and isinstance(v, dict)
             and (k == name or (isinstance(k, str) and k.strip()))}
    merged = set()
    for prefix, source in (
        ("gateway.platforms", nested.get("platforms")),
        ("platforms", effective.lookup(state.extra.config, "platforms")),
        ("gateway", keyed),
    ):
        for plat, part in mapping(source).items():
            if not isinstance(part, dict):
                continue
            base = None if plat in merged else legacy.get(plat)
            merged.add(plat)
            if isinstance(base, dict) and "extra" in base and not isinstance(base["extra"], dict):
                bad = f"gateway.json platforms.{plat}.extra"
            elif "extra" in part and not isinstance(part["extra"], dict):
                bad = f"{prefix}.{plat}.extra"
            else:
                continue
            if prefix == "gateway" and plat != name and plat.strip().lower() not in platforms:
                raise Unknown  # merged only if a plugin registered this name at runtime
            return bad
    # v0.23.1..v0.23.5 hermes_cli/left_core_migration.py `_merged_platform_block` (v0.23.5 :93-99): a
    # top-level `<name>:` block is bridged with `{**(block.get("extra") or {}), ...}`; only gateway.json's
    # own entry can still carry a non-mapping `extra` there (a merged one is always a mapping).
    root = effective.lookup(state.extra.config, name)
    if since(state.target, "0.23.1") and name not in merged and isinstance(root, dict):
        base = legacy.get(name)
        if isinstance(base, dict) and base.get("extra") and not isinstance(base["extra"], dict):
            return f"gateway.json platforms.{name}.extra"
    return None


# Original: v0.21.6..v0.23.5 `_pending` asks Home Assistant first (LEFT_CORE order, nothing is written
# before it) unless that row is marked installed; `homeassistant_in_use` reads the home's HASS_TOKEN
# before the merge (v0.22.5 hermes_cli/left_core_migration.py:95-114,445-448). A merge that raises skips
# the whole home (`migrate_all_homes` :536-543 logs and continues). From 0.23.6 a malformed block falls
# back to gateway.json alone (gateway_platform). Sets this home's error once, so every slot reports it.
def merge_rejected(state):
    memory = state.extra
    if memory.error is not None or memory.merge_checked or since(state.target, "0.23.6"):
        return memory.error is not None
    memory.merge_checked = True
    if not memory.valid or marked(memory.raw, INSTALLED, "homeassistant"):
        return False
    if str(memory.secrets.get("HASS_TOKEN") or "").strip():
        return False
    try:
        path = merge_rejects(state, "homeassistant")
    except Unknown:
        path, certain = "a platform block's extra", False
    else:
        certain = True
    if path is None:
        return False
    memory.error = (f"{path} is not a mapping, so the release's gateway platform merge "
                    f"{'fails' if certain else 'may fail'} for this home and the update skips it; "
                    "left unconverted.")
    return True


# Copied from hermes-agent v0.21.6 utils.py:23-32; changes: reject unresolved first.
def truth(value):
    value = known(value)
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1", "on")
    return bool(value)


def on(row):
    if "enabled" in row:
        return truth(row["enabled"])
    return bool(text(row.get("token")))


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/platform_use.py:44-128; changes:
# no live scope.
# Additional field sets :142-182,252-255. WeCom bot and callback share a receipt.
def adapter(state, name):
    plugin = "wecom" if name == "wecom_callback" else name
    if plugins(state, "disabled", "platforms/" + plugin, plugin + "-platform"):
        return False
    row, extra = platform(state, name)

    def field(key, *names):
        return text(extra.get(key)) or any(env(state, n) for n in names)

    if name == "weixin":
        account_env = env(state, "WEIXIN_ACCOUNT_ID")
        token_env = env(state, "WEIXIN_TOKEN")
        if account_env and token_env:
            return True
        account = text(extra.get("account_id")) or account_env
        explicit = known(extra.get("_enabled_explicit")) or "enabled" in block(state.extra.raw.get(name))
        if not account or not (
            ("enabled" in row and on(row)) or (not explicit and (account_env or token_env or field("token")))
        ):
            return False
        if text(row.get("token")) or field("token") or token_env:
            return True
        if account.startswith(".") or any(c in account for c in "/\\:\x00"):
            return False
        return bool(text(document(state.home, f"weixin/accounts/{account}.json").get("token")))
    tools = {
        "yuanbao": ("yuanbao", "hermes-yuanbao"),
        "feishu": ("feishu_doc", "feishu_drive", "hermes-feishu"),
        "qqbot": ("hermes-qqbot",),
        "dingtalk": ("hermes-dingtalk",),
    }
    if listed(state, name, tools.get(name, ())) or on(row):
        return True
    if name == "dingtalk" and field("webhook_url", "DINGTALK_WEBHOOK_URL"):
        return True
    if "enabled" in row:
        return False
    match name:
        case "yuanbao":
            return field("app_id", "YUANBAO_APP_ID", "YUANBAO_APP_KEY") and field(
                "app_secret", "YUANBAO_APP_SECRET"
            )
        case "qqbot":
            return field("app_id", "QQ_APP_ID") and field("client_secret", "QQ_CLIENT_SECRET")
        case "feishu":
            return field("app_id") or (env(state, "FEISHU_APP_ID") and env(state, "FEISHU_APP_SECRET"))
        case "dingtalk":
            return field("client_id", "DINGTALK_CLIENT_ID") and field(
                "client_secret", "DINGTALK_CLIENT_SECRET"
            )
        case "wecom":
            return field("bot_id") or (env(state, "WECOM_BOT_ID") and field("secret", "WECOM_SECRET"))
        case "wecom_callback":
            return (
                field("corp_id")
                or field("apps")
                or (
                    env(state, "WECOM_CALLBACK_CORP_ID")
                    and field("corp_secret", "WECOM_CALLBACK_CORP_SECRET")
                )
            )
    return False


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/feature_use.py:99-118; changes:
# persisted only.
def camofox(state):
    browser = block(state.extra.raw.get("browser"))
    if text(browser.get("cdp_url")) or env(state, "BROWSER_CDP_URL"):
        return False
    if truth(browser.get("use_gateway")):
        return False
    provider = text(browser.get("cloud_provider")).lower()
    return provider == "camofox" if provider else bool(env(state, "CAMOFOX_URL"))


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/feature_use.py:20-96; changes:
# shared readers.
# Home Assistant: v0.21.6 hermes_cli/left_core_migration.py:71-97; own exclusion from v0.22.0:82-114.
def uses(state, name, exclude_own):
    match name:
        case "homeassistant":
            return either(
                lambda: str(state.extra.secrets.get("HASS_TOKEN") or "").strip(),
                lambda: on(platform(state, name)[0]),
                lambda: listed(state, name if exclude_own else None, (name, "hermes-homeassistant")),
            )
        case "spotify":
            auth = block(block(document(state.home, "auth.json").get("providers")).get(name))
            return auth.get("access_token") or auth.get("refresh_token") or listed(state, "", (name,))
        case "langfuse" | "teams-pipeline" | "google-meet":
            alias = ALIASES[name]
            enabled = (alias,) if name == "google-meet" else (alias, name)
            return plugins(state, "enabled", *enabled) and not plugins(state, "disabled", name, alias)
        case "singularity":
            # v0.22.5 hermes_cli/left_core_migration.py:174-178 (same through v1.0.2 feature_use.py:
            # 81-84): `str(backend or env_type or "").strip()`, chosen before trimming, so a blank but
            # truthy backend wins and falls through to TERMINAL_ENV (SK04).
            configured = ""
            for k in ("terminal.backend", "terminal.env_type"):
                if effective.lookup(state.extra.raw, k) is None and k not in state.extra.pins:
                    continue
                if value := setting(state, k):
                    configured = str(value).strip()
                    break
            return (configured or env(state, "TERMINAL_ENV")).lower() == name
        case "agent-importers":
            return state.home.is_file("import-sync.json")
        case "camofox":
            return camofox(state)
        case "github-copilot" | "google":
            return provider(state, name)
        case "wecom":
            return adapter(state, name) or adapter(state, "wecom_callback")
        case _:
            return adapter(state, name)


ALIASES = {
    "langfuse": "observability/langfuse",
    "teams-pipeline": "teams_pipeline",
    "google-meet": "google_meet",
    **{p: "platforms/" + p for p in ("wecom", "weixin", "yuanbao", "qqbot", "feishu", "dingtalk")},
}


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/homes.py:176-214; changes:
# home-only identity.
def present(state, name, placement):
    if not state.home.is_dir("plugins/" + name):
        return False
    if not placement:
        return True
    prefixes = (
        ("left-core.placed",)
        if placement == 1
        else (
            "left-core.placed",
            "left-core.installing",
            "default-plugins.placed",
            "default-plugins.installing",
        )
    )
    if not any(state.home.exists(f"cache/{p}-{name}") for p in prefixes):
        return True
    names = (name,) if placement == 1 else (name, ALIASES.get(name, name))
    if placement == 2 and ALIASES.get(name, "").startswith("platforms/"):
        names = (*names, name + "-platform")
    return plugins(state, "enabled", *names) or plugins(state, "disabled", *names)


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/migrate.py:142-173; changes: plugin string.
def marked(raw, key, name):
    return name in map(str, items(raw.get(key)))


def mark(raw, key, name):
    raw[key] = sorted({*map(str, items(raw.get(key))), name})


def eligible(state, name, exclude_own, placement=None):
    raw = state.extra.raw
    if not state.extra.valid or marked(raw, INSTALLED, name) or name in refused(state):
        return False
    if placement is None and marked(raw, SCOPED, name):
        return False
    threshold = {"camofox": 52, "dingtalk": 55, "wecom": 55}.get(name)
    if threshold and not marked(raw, USED, name):
        if "_config_version" not in raw:
            if threshold == 55:
                return False
        else:
            try:
                if int(raw["_config_version"]) >= threshold:
                    return False
            except TypeError, ValueError, OverflowError:
                return False
    # A new document must also stamp its pre-split use; an unresolved one is reported at save (C55).
    try:
        return bool((placement is None or present(state, name, placement)) and uses(state, name, exclude_own))
    except Unknown:
        return False


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/migrate.py:100-115; changes:
# inline composites.
def carried(selection, tools, off):
    result = set()
    for name in map(str, selection or []):
        if name in tools:
            result.add(name)
        elif (
            (name == "browser" and tools == ("camofox",))
            or (name == "hermes" and "cli" not in off)
            or (name.startswith("hermes-") and name[7:].replace("-", "_") not in off)
        ):
            return set(tools)
    return result


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/migrate.py:176-207; changes: one replacement.
# Disabled list syntax: v1.0.2 agent/skill_utils.py:258-275.
def disable(raw, name, tools, saved):
    agent = block(raw.get("agent"))
    value = agent.get("disabled_toolsets")
    disabled = list(map(str, selection(value) or []))
    if isinstance(value, str) and selection(value) is None and value:
        disabled = [value]
    if name == "camofox":
        for k, v in saved.items():
            selected = selection(v)
            if selected and "browser" in map(str, selected):
                kept = [x for x in selected if str(x) != "browser"]
                saved[k] = kept + [x for x in tools if x not in map(str, kept)]
        if "browser" not in disabled:
            disabled.append("browser")
        elif "camofox" not in disabled:
            disabled.append("camofox")
    elif name in ("yuanbao", "feishu") and not {"hermes-" + name, "hermes-gateway"}.isdisjoint(disabled):
        disabled.extend(x for x in tools if x not in disabled)
    else:
        return
    agent["disabled_toolsets"] = disabled
    raw["agent"] = agent


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/migrate.py:234-257; changes: scope slot only.
def preserve(raw, name):
    tools = ("feishu_doc", "feishu_drive") if name == "feishu" else (name,)
    off = {"camofox": ["webhook"], "homeassistant": ["acp", "webhook"]}.get(
        name, [p for p in PLATFORMS if p != name]
    )
    saved = block(raw.get("platform_toolsets"))
    selections = {str(k): selection(v) for k, v in saved.items()}
    for key in off:
        selections.setdefault(key, None)
    known_tools = block(raw.get("known_plugin_toolsets"))
    for key, selected in selections.items():
        if (selected is None and key not in off) or key == name == "feishu":
            continue
        active = carried(selected, tools, off)
        current = items(known_tools.get(key))
        missing = [x for x in tools if x not in active and x not in current]
        if missing:
            known_tools[key] = sorted({*map(str, current), *missing})
    if known_tools:
        raw["known_plugin_toolsets"] = known_tools
    disable(raw, name, tools, saved)
    mark(raw, SCOPED, name)


# Copied from hermes-agent v1.0.2 hermes_cli/auth.py:280-312; changes: persisted strings only.
def usable(value):
    value = text(value).lower()
    if len(value) < 4 or value in {
        "changeme",
        "your_api_key",
        "your_api_key_here",
        "your-api-key",
        "placeholder",
        "example",
        "dummy",
        "null",
        "none",
    }:
        return False
    if value.startswith("your_") and value.endswith("_here"):
        return False
    for prefix in ("sk-", "ghp_", "hf_"):
        if value.startswith(prefix) and set(value[len(prefix) :]) == {"x"}:
            return False
    return set(value) - set(" -_") != {"x"}


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/provider_use.py:15-108; changes:
# stored slots.
def routes(state):
    def chain(value):
        return [value] if isinstance(value, dict) else items(value)

    slots = [
        block(setting(state, "model")),
        *chain(setting(state, "fallback_providers")),
        *chain(setting(state, "fallback_model")),
        *block(setting(state, "auxiliary")).values(),
        {"provider": setting(state, "cron.model_provider")},
    ]
    delegation = block(setting(state, "delegation"))
    delegates = [delegation]
    for backend in block(delegation.get("backends")).values():
        delegates.extend(items(block(backend).get("options")))
    for route in delegates:
        slots.extend([route, *chain(block(route).get("fallback_providers"))])
    for preset in block(setting(state, "moa.presets")).values():
        slots.extend([*items(block(preset).get("reference_models")), block(preset).get("aggregator")])
    slots.extend(items(document(state.home, "cron/jobs.json").get("jobs")))
    custom = setting(state, "custom_providers")
    entries = items(custom).copy()
    for source in (custom, setting(state, "providers")):
        entries.extend({"name": key, **block(value)} for key, value in block(source).items())
    shadow = set()
    for entry in map(block, entries):
        if url := text(entry.get("base_url")):
            slots.append({"base_url": url})
            shadow.update(text(entry.get(k)).lower() for k in ("name", "provider_key"))
    return list(map(block, slots)), shadow


# Copied from hermes-agent v1.0.2 agent/gemini_urls.py:62-67; changes: inline Vertex Express (:24-30).
def native(url):
    return not url.endswith("/openai") and (
        "generativelanguage.googleapis.com" in url
        or ("aiplatform.googleapis.com" in url and "/endpoints/" not in url)
    )


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/provider_use.py:113-188; changes:
# local env only.
# v0.22.6 hermes_cli/left_core_migration.py:339-348,514,590; include hosts even without a named provider.
def provider(state, name):
    slots, shadow = routes(state)
    auth = document(state.home, "auth.json")
    primary = env(state, "HERMES_INFERENCE_PROVIDER").lower()
    chosen = {text(row.get("provider")).lower() for row in slots}
    chosen.update((primary, text(auth.get("active_provider")).lower()))
    chosen -= shadow
    urls = {text(row.get("base_url")).lower().rstrip("/") for row in slots}
    if name == "github-copilot":
        if chosen & {
            "copilot",
            "github-copilot",
            "github-models",
            "github-model",
            "github",
            "copilot-acp",
            "github-copilot-acp",
            "copilot-acp-agent",
        }:
            return True
        for url in urls:
            try:
                host = urlsplit(url).hostname or ""
            except ValueError:
                continue
            if any(
                host == domain or host.endswith("." + domain)
                for domain in ("githubcopilot.com", "models.github.ai")
            ):
                return True
        return False
    if chosen & {
        "gemini",
        "google",
        "google-gemini",
        "google-ai-studio",
        "google-ai-ultra",
        "google-account",
        "solstice",
        "solstice-oauth",
    } or any(map(native, urls)):
        return True
    if primary not in ("", "auto"):
        return False
    for key in ("model.provider", "model.base_url"):
        if effective.lookup(state.extra.raw, key) is not None or key in state.extra.pins:
            value = text(setting(state, key)).lower()
            if value and not (key == "model.provider" and value == "auto"):
                return False
    pool = block(auth.get("credential_pool"))
    if any(
        usable(block(row).get(key))
        for row in items(pool.get("openrouter"))
        for key in ("api_key", "access_token", "agent_key")
    ):
        return False
    if any(usable(env(state, k)) for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY")):
        return False
    return any(usable(env(state, k)) for k in ("GOOGLE_API_KEY", "GEMINI_API_KEY"))


# Original: rows refused in this member's invocation (kept across reopens; see BINDING.invocation).
def refused(state):
    return state.invocation if isinstance(state.invocation, set) else state.extra.rejected


# Copied from hermes-agent v0.21.6 hermes_cli/config.py:2000-2021; changes: none.
def omitted(existing, proposed, prefix=()):
    result = []
    for key, old_value in existing.items():
        path = (*prefix, str(key))
        if key not in proposed:
            result.append(".".join(path))
            continue
        new_value = proposed[key]
        if isinstance(old_value, dict):
            if isinstance(new_value, dict):
                result.extend(omitted(old_value, new_value, path))
            elif old_value:
                result.append(".".join(path))
    return result


# Original: preserve insertion order of first change per key across the two logical slots. The
# release writes each row through atomic_config_write, which refuses a write that would drop
# existing mapping settings (v0.21.6 hermes_cli/config.py:2023-2048, same through v1.0.2); the row's
# error is reported and the next row goes on (left_core_migration.py:264-278). Such a row is
# reverted and reported here, in both of its slots (scope and receipt share one write). A receipt
# list that is a nonempty mapping refuses the row's whole write, so its scope is not kept either.
def apply_row(work, state, name, rows=None):
    rejected = refused(state)
    if name in rejected:
        return
    previous = deepcopy(work)
    installed = work.get(INSTALLED)
    if rows is None and isinstance(installed, dict) and installed and state.home.is_dir("plugins/" + name):
        lost = [INSTALLED]
    else:
        if rows is None:
            preserve(work, name)
        else:
            state.extra.order = rows
            mark(work, INSTALLED, name)
        lost = omitted(previous, work)
    if lost:
        work.clear()
        work.update(previous)
        rejected.add(name)
        state.ctx.owe(
            "damaged",
            f"left-core: {name}: config.yaml would lose settings omitted by this write "
            f"({', '.join(lost[:3])}); left unconverted, as the release leaves it.",
        )
        return
    for key in work.keys() - previous.keys():
        state.extra.additions[key] = name


# Original: an input the tool cannot read, or one the release's gateway merge rejects before 0.23.6
# (merge_rejected), makes every slot of this home report once (variants wrap their predicate and
# action with these two).
def unreadable(pending):
    def check(work, state):
        return state.extra.error is not None or merge_rejected(state) or pending(work, state)

    return check


# Original: see unreadable(); the hold vetoes this home's later publications.
def reported(run):
    def action(work, state):
        if state.extra.error is not None or merge_rejected(state):
            state.hold("left-core", state.extra.error)
            return
        run(work, state)

    return action
