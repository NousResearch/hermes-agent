"""One pre-update snapshot; only the raw candidate is writable. Never load a plugin."""

import ast
import codecs
import re
from copy import deepcopy
from dataclasses import dataclass, field

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib import effective_config as effective
from hermes_upgrade.lib import envfile, jsonio
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes import left_core_routes as routes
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
    rows: tuple = ()  # the target's sweep order (record slot rows), for a sweep the release stops
    stop: tuple | None = None  # (row the sweep stops at, rows after it), computed once per open
    stop_reason: str | None = None  # why the sweep stops there (reported with the stop row)
    browser: dict | None = field(default_factory=dict)  # None: first-stamp moves not carried (C52)
    secrets: dict = field(default_factory=dict)  # the home's .env as the profile tokenizer reads it
    rejected: set = field(default_factory=set)  # rows whose write the release refuses (omission guard)
    error: str | None = None  # unreadable input: reported, nothing converted in this home
    merge_checked: bool = False  # merge_rejected() ran for this snapshot


type State = PassState[Memory]


# An unresolved input cannot prove a positive or the absence of a veto (shared with the route rows).
Unknown = routes.Unknown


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
    value = setting(state, "plugins." + key)
    # v0.23.6 hermes_cli/plugin_identity.py:64-68 (v1.0.2 :71-75): list, tuple or set, string entries only;
    # through v0.23.5 a list (hermes_cli/left_core_migration.py `_plugins_listed`, `str(n) in names`).
    collections = (list, tuple, set, frozenset) if since(state.target, "0.23.6") else (list,)
    for x in value if isinstance(value, collections) else ():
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


# Old bundled manifest names of the platforms that left core (v1.0.2 hermes_cli/left_core_migration/hints.py
# :160-165 from rows.py:242-312 plugin_names; the same six rows at v0.23.6 rows.py:225-295).
_RETIRED = {f"{p}-platform": p for p in ("yuanbao", "dingtalk", "wecom", "weixin", "qqbot", "feishu")}


# Copied from hermes-agent v0.23.6 gateway/config.py `platform_value` (v1.0.2 :336-346); changes: a bundled
# plugin's other manifest name is not resolved (no left-core platform has one).
def platform_value(key) -> str:
    if not isinstance(key, str) or not key.strip():
        return ""
    value = key.strip().lower()
    return _RETIRED.get(value, value)


class _Malformed(Exception):
    """`{**extra}` of a non-mapping: the loader's merge raises TypeError."""


# Copied from hermes-agent v1.0.2 gateway/config_loader.py:149-176 (identical v0.22.6..v1.0.2 by `ast`);
# changes: raise _Malformed where the release raises TypeError.
def _merge(platforms: dict, source) -> None:
    for key, part in source.items() if isinstance(source, dict) else ():
        if not isinstance(part, dict):
            continue
        existing = platforms.get(key, {})
        existing = existing if isinstance(existing, dict) else {}
        old, new = existing.get("extra", {}), part.get("extra", {})
        if not isinstance(old, dict) or not isinstance(new, dict):
            raise _Malformed
        extra = {**old, **new}
        if "enabled" in part:
            extra["_enabled_explicit"] = True
        merged = {**existing, **part}
        if extra:
            merged["extra"] = extra
        platforms[key] = merged


# From 0.23.6 the rows read `config_loader.platform_blocks` (v0.23.6 hermes_cli/left_core_migration/
# homes.py `_merged_platform_block`, same through v1.0.2; v1.0.2 gateway/config_loader.py:670-726): every
# layer merged by its original key in the loader's order (gateway.json, gateway.platforms, platforms,
# gateway.<name>), then each key normalized (`platform_value`: case and the retired manifest names) and the
# LAST block naming the platform taken (r3 #3). A malformed `extra` anywhere in config.yaml's blocks makes
# the loader drop config.yaml for this read (`with_yaml_fallback`, :545-562): gateway.json alone (r3 #4).
# Copied from hermes-agent v1.0.2 gateway/config_loader.py:670-726; changes: no managed cross-shape pins
# (the managed overlay is already in the gateway view), a top-level `<name>:` block bridged as below.
def gateway_platform(state, name):
    config = state.extra.config
    gateway = block(config.get("gateway"))
    base = block(document(state.home, "gateway.json").get("platforms"))
    shorthand = {k: v for k, v in gateway.items() if k != "platforms" and isinstance(v, dict)
                 and (platform_value(k) == name or platform_value(k) in PLATFORMS)}
    sources = (gateway.get("platforms"), config.get("platforms"), shorthand)
    platforms, authored, fallback = dict(base), {}, False
    try:
        for source in sources:
            _merge(platforms, source)
        for source in sources:
            _merge(authored, source)
    except _Malformed:
        platforms, authored, fallback = dict(base), {}, True
    named = [(k, b) for k, b in platforms.items() if platform_value(k) == name and isinstance(b, dict)]
    row = dict(named[-1][1]) if named else {}
    nested = [block(b.get("extra")) for k, b in authored.items() if platform_value(k) == name]
    nested = nested[-1] if nested else {}
    nested = {k: v for k, v in nested.items() if k != "_enabled_explicit"}
    extra = {k: v for k, v in row.items() if k not in ("enabled", "token", "extra")}
    extra.update(block(row.get("extra")))
    root = {} if fallback else block(setting(state, name))
    if "enabled" in root:
        row["enabled"] = root["enabled"]
    extra.update({k: v for k, v in root.items() if k not in ("enabled", "token", "extra")})
    extra.update(block(root.get("extra")))
    extra.update(nested)
    return row, extra


# gateway/config.py:547-576: fold untyped fields under explicit extra. Only use fields consumed below.
# Copied from hermes-agent v1.0.2 gateway/config_loader.py:149-183; changes: merge a single platform.
def platform(state, name):
    if since(state.target, "0.23.6"):
        return gateway_platform(state, name)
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


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/platform_use.py:44-87 `platform_in_use`
# (v0.23.1 hermes_cli/left_core_migration.py:151-174 the same for Yuanbao); changes: no live scope. The
# credential sets :140-182,252-255. Alternatives are three-valued (r3 #11): a proved one wins over an
# unresolved sibling. WeCom bot and callback share a receipt.
_TOOLS = {
    "yuanbao": ("yuanbao", "hermes-yuanbao"),
    "feishu": ("feishu_doc", "feishu_drive", "hermes-feishu"),
    "qqbot": ("hermes-qqbot",),
    "dingtalk": ("hermes-dingtalk",),
}
_CREDENTIALS = {
    "yuanbao": ((("app_id", "YUANBAO_APP_ID", "YUANBAO_APP_KEY"), ("app_secret", "YUANBAO_APP_SECRET")),),
    "qqbot": ((("app_id", "QQ_APP_ID"), ("client_secret", "QQ_CLIENT_SECRET")),),
    # v1.0.2 platform_use.py:252-255: the env pair's fields carry the key "" too, so `extra: {"": x}`
    # satisfies both (r3 #14).
    "feishu": ((("", "FEISHU_APP_ID"), ("", "FEISHU_APP_SECRET")), (("app_id",),)),
    "dingtalk": ((("client_id", "DINGTALK_CLIENT_ID"), ("client_secret", "DINGTALK_CLIENT_SECRET")),),
    "wecom": ((("bot_id",),), (("bot_id", "WECOM_BOT_ID"), ("secret", "WECOM_SECRET"))),
    "wecom_callback": (
        (("corp_id",),),
        (("apps",),),
        (("corp_id", "WECOM_CALLBACK_CORP_ID"), ("corp_secret", "WECOM_CALLBACK_CORP_SECRET")),
    ),
}


def every(*tests):
    unknown = False
    for test in tests:
        try:
            if not test():
                return False
        except Unknown:
            unknown = True
    if unknown:
        raise Unknown
    return True


def adapter(state, name):
    plugin = "wecom" if name == "wecom_callback" else name
    if plugins(state, "disabled", "platforms/" + plugin, plugin + "-platform"):
        return False
    row, extra = platform(state, name)
    if name == "weixin":
        return weixin(state, row, extra)

    def present(key, *names):
        return either(lambda: text(extra.get(key)), *(lambda n=n: env(state, n) for n in names))

    def credentials():
        return either(*(lambda f=f: every(*(lambda x=x: present(*x) for x in f)) for f in _CREDENTIALS[name]))

    tests = [lambda: listed(state, name, _TOOLS.get(name, ())), lambda: on(row)]
    if name == "dingtalk":
        tests.append(lambda: present("webhook_url", "DINGTALK_WEBHOOK_URL"))
    if "enabled" not in row:
        tests.append(credentials)
    return either(*tests)


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/platform_use.py:100-128 (identical from
# v0.23.6); changes: none. The token is the first truthy of the block's and extra's, trimmed after (r3 #5);
# the saved login file is refused only for a separator or leading dot (r3 #6); a NUL cannot name a file
# (the release's open raises ValueError, caught), nor a colon on Windows (an NTFS stream, not the file).
def weixin(state, row, extra):
    account_env, token_env = env(state, "WEIXIN_ACCOUNT_ID"), env(state, "WEIXIN_TOKEN")
    if account_env and token_env:
        return True
    root = block(state.extra.raw.get("weixin"))
    explicit = bool(known(extra.get("_enabled_explicit"))) or "enabled" in root
    account = text(extra.get("account_id")) or account_env
    token = str(known(row.get("token")) or known(extra.get("token")) or "").strip() or token_env
    enabled = ("enabled" in row and on(row)) or (
        not explicit and bool(token_env or account_env or (account and text(extra.get("token")))))
    if not enabled or not account:
        return False
    if token:
        return True
    windows = state.machine.family == "win32"
    if any(c in account for c in ("/", "\\", "\x00", *(":" if windows else ()))) or account.startswith("."):
        return False
    return bool(text(document(state.home, f"weixin/accounts/{account}.json").get("token")))


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/feature_use.py:99-118; changes:
# persisted only.
def camofox(state):
    browser = block(state.extra.raw.get("browser"))
    if text(browser.get("cdp_url")) or env(state, "BROWSER_CDP_URL"):
        return False
    if truth(browser.get("use_gateway")):
        return False
    # v0.22.6 hermes_cli/left_core_migration.py:234-238 (v1.0.2 feature_use.py:114-118): only None is
    # no selection; `false`, 0 or an empty container stringify to a nonempty one (r1 #2).
    provider = known(browser.get("cloud_provider"))
    selected = str(provider).strip().lower() if provider is not None else ""
    return selected == "camofox" if selected else bool(env(state, "CAMOFOX_URL"))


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
            return routes.in_use(name, state.extra.config, document(state.home, "auth.json"),
                                 document(state.home, "cron/jobs.json").get("jobs"),
                                 state.extra.env.get, state.target)
        case "wecom":
            return either(lambda: adapter(state, name), lambda: adapter(state, "wecom_callback"))
        case _:
            return adapter(state, name)


ALIASES = {
    "langfuse": "observability/langfuse",
    "teams-pipeline": "teams_pipeline",
    "google-meet": "google_meet",
    "google": "model-providers/google",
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
    names = (name,) if placement == 1 else tree_identity(state, name)
    return plugins(state, "enabled", *names) or plugins(state, "disabled", *names)


# v0.23.6 hermes_cli/left_core_migration/homes.py `_tree_lists` (v1.0.2 :147-150,206-214): an unfinished
# tree answers to the names the loader gives it (`plugin_identity.tree_identity`, v1.0.2 :281-291): a
# loaded winner's manifest identity, else its directory and catalog names with their legacy keys (r3 #1;
# Google's `model-providers/google` from 1.0.0, r3 #2). The data-only discovery of plugin-defaults
# (routines/plugins_record_settled_defaults/identity.py, v1.0.x) applies at 0.23.6 as at 1.0.0:
# v0.23.6 and v1.0.0 hermes_cli/plugin_identity.py are one blob and their bundled manifest sets are equal.
# Original: the shared reader, keyed by the release whose identity rules match.
def tree_identity(state, name) -> tuple[str, ...]:
    from hermes_upgrade.routines.left_core_record_existing_install import tree_names

    rules = state.target if since(state.target, "1.0.0") else "1.0.0"
    found = tree_names(state.home, rules).get("plugins/" + name)
    if found is None:
        found = {name, *([ALIASES[name]] if name in ALIASES else [])}  # the Google row exists from 1.0.0 only
        if ALIASES.get(name, "").startswith("platforms/"):
            found.add(name + "-platform")
    return tuple(sorted(found))


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/migrate.py:142-173; changes: plugin string.
def marked(raw, key, name):
    return name in map(str, items(raw.get(key)))


def mark(raw, key, name):
    raw[key] = sorted({*map(str, items(raw.get(key))), name})


THRESHOLDS = {"camofox": 52, "dingtalk": 55, "wecom": 55}


# v0.22.6 hermes_cli/left_core_migration.py:837-842,948-955,1069-1075 (v0.23.5 :1083-1088,1216-1223,
# 1394-1400; v1.0.2 left_core_migration/migrate.py:156-159,298-314,540-546): `_predates_split` catches only
# (TypeError, ValueError) around int(_config_version), after the row's use test and before its write
# catch. An infinite stamp on an in-use threshold row escapes to the per-home handler: the rows already
# written stay, this row and every later row in the sweep are left (r1 #7, r2 #11, r3 #15).
_INFINITE_STAMP = "_config_version is not a finite number"


def _stamp_stop(state, name):
    raw = state.extra.raw
    if (name not in THRESHOLDS or marked(raw, INSTALLED, name) or marked(raw, USED, name)
            or "_config_version" not in raw):
        return None
    try:
        int(raw["_config_version"])
        return None
    except TypeError, ValueError:
        return None
    except OverflowError:
        pass
    try:
        used = uses(state, name, True)
    except Unknown:
        used = True
    return _INFINITE_STAMP if used else None


# v0.23.1 hermes_cli/left_core_migration.py:151-169,1092-1102,1213-1219 (v0.23.5 :159-177,1206-1222,
# 1394-1400): `_pending` walks LEFT_CORE in order, skips a row marked installed, and asks each row's use.
# Yuanbao's use (after a `plugins.disabled` read that can end it) calls the whole gateway merge
# (`_merged_platform_block`, v0.23.5 gateway/config_loader.py:158-179), which raises for a non-mapping
# `extra` in ANY merged block; the TypeError escapes `_pending` to `migrate_all_homes`' per-home catch.
# The rows written before it stay (`_record_migration` writes per row), Yuanbao and the rest are left.
# Home Assistant, the first row, is merge_rejected's (the whole home). From 0.23.6 the loader falls back.
def _merge_stop(state, name):
    if name != "yuanbao" or not since(state.target, "0.23.1") or since(state.target, "0.23.6"):
        return None
    if not state.extra.valid or marked(state.extra.raw, INSTALLED, name):
        return None
    certain = True
    try:
        if plugins(state, "disabled", "platforms/yuanbao", "yuanbao-platform"):
            return None
    except Unknown:
        certain = False  # the disabled list may end the use test before the merge
    try:
        path = merge_rejects(state, name)
    except Unknown:
        path, certain = "a platform block's extra", False
    if path is None:
        return None
    return (f"{path} is not a mapping, so the release's gateway platform merge "
            f"{'fails' if certain else 'may fail'} while this row's use is asked")


# Original: (row the sweep stops at, rows after it), the first row in the target's sweep order whose
# use test escapes the release's per-row handling; an unresolved use of that row may stop it too.
def sweep_stop(state):
    if state.extra.stop is None:
        found = None, frozenset()
        for i, name in enumerate(state.extra.rows):
            reason = _merge_stop(state, name) or _stamp_stop(state, name)
            if reason is not None:
                found = name, frozenset(state.extra.rows[i + 1:])
                state.extra.stop_reason = reason
                break
        state.extra.stop = found
    return state.extra.stop


def eligible(state, name, exclude_own, placement=None):
    raw = state.extra.raw
    if not state.extra.valid or marked(raw, INSTALLED, name) or name in refused(state):
        return False
    stop, after = sweep_stop(state)
    if name == stop:
        return True  # apply_row reports the stop
    if name in after or (placement is None and marked(raw, SCOPED, name)):
        return False
    threshold = THRESHOLDS.get(name)
    if threshold and not marked(raw, USED, name):
        if "_config_version" not in raw:
            if threshold == 55:
                return False
        else:
            try:
                if int(raw["_config_version"]) >= threshold:
                    return False
            except TypeError, ValueError:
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
    disabled = string_list(value) if value else []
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


# Copied from hermes-agent v0.22.6 agent/skill_utils.py:293-309 (v1.0.2 :258-275); changes: a set's
# members sorted (the release iterates it in hash order). A YAML !!set loads as one (hermes_yaml.py safe).
def string_list(value) -> list[str]:
    if isinstance(value, str):
        if value.strip().startswith("["):
            try:
                parsed = ast.literal_eval(value.strip())
            except ValueError, SyntaxError:
                parsed = None
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        return [value]
    if isinstance(value, set | frozenset):
        return sorted(map(str, value))
    return [str(item) for item in value] if isinstance(value, list | tuple) else []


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
    if name == sweep_stop(state)[0]:
        rejected.add(name)
        reason = state.extra.stop_reason or _INFINITE_STAMP
        state.ctx.owe(
            "damaged",
            f"left-core: {name}: {reason}; the release stops this home's sweep at this row, so it and the "
            "later rows are left unconverted.",
        )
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
