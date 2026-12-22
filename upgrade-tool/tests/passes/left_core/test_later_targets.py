"""SK01: left-core at the twelve later targets (0.22.6..1.0.2), published and checked against each tag.

Each case is a home at pass entry (exact bytes; `None` marks a directory) with the outcome the target's
own release gives it, read from that tag (citations per case). The cases are the r1-r4 audit fixtures
of the skills fix rounds; every case runs at every target where its tagged reading holds.
"""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import yaml

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes.machine import Machine

LATER = RELEASES[RELEASES.index("0.22.6") :]
R1 = ["0.22.6", "0.22.7", "0.23.0"]
R2 = ["0.23.1", "0.23.2", "0.23.3", "0.23.4", "0.23.5"]
R3 = ["0.23.6", "1.0.0", "1.0.1", "1.0.2"]
TO_1_0_0 = R1 + R2 + ["0.23.6", "1.0.0"]
V1 = ["1.0.0", "1.0.1", "1.0.2"]
INST, SCOPED = "_left_core_installed", "_left_core_scoped"


def test_targets():
    assert list(LATER) == [*R1, *R2, *R3]


def migrate(root, target):
    """The published registry (plan + every published variant), as the tool runs it."""
    from hermes_upgrade.passes import left_core, plan
    from hermes_upgrade.passes.api import Registry

    machine = replace(
        Machine.current(),
        umask=0o027,
        managed_file=lambda k: None,
        hermes_env=lambda _: None,
        host_file=lambda _: None,
    )
    selected = {t: {"left-core": plan.PLANS[t]["left-core"]} for t in RELEASES[RELEASES.index("0.21.6") :]}
    registry = Registry(
        selected, plan.PASSES, {"left-core": replace(left_core.BINDING, machine=machine)}, left_core.VARIANTS
    )
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, registry.steps(target))
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [migration], reporter=reporter, evidence=detect(installation))
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list], result.owed


def build(tmp_path, files):
    root = tmp_path / "home"
    root.mkdir()
    for rel, data in files.items():
        path = root / rel
        if data is None:
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return root


@pytest.mark.parametrize("target", LATER)
def test_registry_publishes_left_core(target):
    from hermes_upgrade.passes.registry import coverage, steps

    assert "left-core" in coverage()[target].implemented_passes
    assert "left-core" in [s.id for s in steps(target)]


@pytest.mark.parametrize("target", LATER)
def test_positive_control_and_repeat(tmp_path, target):
    root = build(
        tmp_path,
        {"plugins/homeassistant": None, ".env": b"HASS_TOKEN=x\n", "config.yaml": b"# kept\nuser: 3\n"},
    )
    assert migrate(root, target)[0] == [False]
    path = root / "config.yaml"
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert yaml.safe_load(before[0]) == {
        "user": 3,
        INST: ["homeassistant"],
        SCOPED: ["homeassistant"],
        "known_plugin_toolsets": {"acp": ["homeassistant"], "webhook": ["homeassistant"]},
    }
    assert migrate(root, target)[0] == [True]
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def d(*names):
    return {f"plugins/{n}": None for n in names}


def C(text):
    return {"config.yaml": text}


def same(data, cfg, owed, files):
    return data == files.get("config.yaml")


def installed(*names):
    return lambda data, cfg, owed, files: bool(cfg) and cfg.get(INST) == list(names)


def has(key, value):
    def check(data, cfg, owed, files):
        cur = cfg or {}
        for part in key.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        return cur == value

    return check


def order(*keys):
    return lambda data, cfg, owed, files: bool(cfg) and list(cfg) == list(keys)


def both(*checks):
    return lambda *a: all(c(*a) for c in checks)


ROUTE, G = d("github-copilot"), d("google")
# (id, targets, home, tagged outcome). Citations: v0.22.6 hermes_cli/left_core_migration.py (L22),
# v0.23.5 the same file (L235), v1.0.2 hermes_cli/left_core_migration/*.py (P102).
CASES = [
    # L22:234-238, L235:343-347, P102 feature_use.py:114-118: only None is no stored selection.
    (
        "cloud-provider-false",
        LATER,
        {**d("camofox"), **C(b"browser: {cloud_provider: false}\n"), ".env": b"CAMOFOX_URL=x\n"},
        same,
    ),
    # L22:873-877 with agent/skill_utils.py:300-309: a YAML set of disabled toolsets is a list of names.
    (
        "disabled-set",
        LATER,
        {
            **d("camofox"),
            **C(b"browser: {cloud_provider: camofox}\nagent: {disabled_toolsets: !!set {browser: null}}\n"),
        },
        has("agent.disabled_toolsets", ["browser", "camofox"]),
    ),
    # L22:388-394,409-417 (through v1.0.0 env_loader.py:493-505): a final bare name cancels.
    ("bare-cancels", TO_1_0_0, {**d("camofox"), ".env": b"CAMOFOX_URL=x\nCAMOFOX_URL\n"}, same),
    # env_loader.py:350-364 (v1.0.0 :426-436): no NUL repair in the resolver; reported, nothing written.
    ("nul-name", TO_1_0_0, {**d("singularity"), ".env": b"TERMINAL_\x00ENV=singularity\n"}, same),
    ("nul-hass", ["0.23.6", "1.0.0"], {".env": b"HASS_TO\x00KEN=x\n"}, same),
    # L22:837-842,1069-1075; P102 migrate.py:156-159,540-546: an infinite stamp stops the home's sweep.
    (
        "inf-stops-sweep",
        LATER,
        {
            **d("singularity", "camofox"),
            **C(
                b"browser: {cloud_provider: camofox}\n_config_version: .inf\n"
                b"terminal: {backend: singularity}\n"
            ),
        },
        same,
    ),
    (
        "inf-stops-later-row",
        R3,
        {
            **d("agent-importers"),
            "import-sync.json": b"",
            **C(b"_config_version: .inf\nbrowser: {cloud_provider: camofox}\n"),
        },
        same,
    ),
    # L22:896-936 with utils.py:666-676: first-stamp keys follow the creating row's keys.
    (
        "first-stamp-order",
        LATER,
        {**d("homeassistant", "camofox"), ".env": b"HASS_TOKEN=x\nCAMOFOX_URL=x\n"},
        order(INST, "known_plugin_toolsets", SCOPED, "_config_version", "_left_core_used", "agent"),
    ),
    (
        "first-stamp-order-browser",
        R3,
        {
            **d("agent-importers"),
            "import-sync.json": b"",
            ".env": b"HASS_TOKEN=x\nAGENT_BROWSER_ENGINE=chrome\n",
        },
        order("known_plugin_toolsets", SCOPED, "_config_version", "browser", INST),
    ),
    # config_migrations_browser.py:22-60: the resolver strips the inline comment.
    (
        "browser-comment",
        LATER,
        {**d("homeassistant"), ".env": b"HASS_TOKEN=x\nAGENT_BROWSER_ENGINE=chrome # n\n"},
        has("browser", {"engine": "chrome"}),
    ),
    (
        "browser-multiline",
        R2 + R3,
        {**d("homeassistant"), ".env": b'HASS_TOKEN=x\nAGENT_BROWSER_ARGS="--a\n--b"\n'},
        has("browser", {"chromium_args": ["--a", "--b"]}),
    ),
    # L22:152-162; P102 plugin_identity.py:71-75: a known list member decides beside an unresolved one.
    (
        "unresolved-sibling",
        LATER,
        {**d("langfuse"), **C(b'plugins: {enabled: ["${MISSING}", langfuse]}\n')},
        installed("langfuse"),
    ),
    (
        "set-enables",
        R3,
        {**d("langfuse"), **C(b"plugins: {enabled: !!set {langfuse: null}}\n")},
        installed("langfuse"),
    ),
    # Routes, L22:241-346 = P102 provider_use.py:15-128 (identical by ast, see left_core_routes.py).
    (
        "route-unrelated-unresolved",
        LATER,
        {**ROUTE, **C(b'model: {provider: github}\nauxiliary: {vision: {base_url: "${MISSING}"}}\n')},
        installed("github-copilot"),
    ),
    ("route-gateway-view", LATER, {**ROUTE, **C(b"model: {api_base: https://models.github.ai}\n")}, same),
    ("route-root-provider", LATER, {**ROUTE, **C(b"provider: github\n")}, same),
    ("route-incomplete-fallback", LATER, {**ROUTE, **C(b"fallback_providers: [{provider: github}]\n")}, same),
    (
        "route-flat-moa",
        LATER,
        {**ROUTE, **C(b"moa: {aggregator: {provider: github, model: m}}\n")},
        installed("github-copilot"),
    ),
    (
        "route-blank-preset",
        LATER,
        {**ROUTE, **C(b'moa: {presets: {" ": {aggregator: {provider: github, model: m}}}}\n')},
        same,
    ),
    (
        "route-moa-mapping",
        LATER,
        {**ROUTE, **C(b"moa: {presets: {p: {reference_models: {provider: github, model: m}}}}\n")},
        installed("github-copilot"),
    ),
    (
        "route-moa-json",
        LATER,
        {
            **ROUTE,
            **C(
                b"moa:\n  presets:\n    p:\n      reference_models: |\n"
                b'        [{"provider":"github","model":"m"}]\n'
            ),
        },
        installed("github-copilot"),
    ),
    (
        "route-moa-url-dropped",
        LATER,
        {
            **ROUTE,
            **C(
                b"moa: {presets: {p: {aggregator: {provider: other, model: m, base_url: https://models.github.ai}}}}\n"
            ),
        },
        same,
    ),
    (
        "route-bare-host",
        LATER,
        {**ROUTE, **C(b"model: {base_url: models.github.ai/v1}\n")},
        installed("github-copilot"),
    ),
    (
        "route-dns-dot",
        LATER,
        {**ROUTE, **C(b"model: {base_url: https://api.githubcopilot.com./v1}\n")},
        installed("github-copilot"),
    ),
    ("route-scheme-relative", LATER, {**ROUTE, **C(b"model: {base_url: //models.github.ai/v1}\n")}, same),
    (
        "route-api-key",
        LATER,
        {**ROUTE, **C(b"providers: {p: {api: https://models.github.ai}}\n")},
        installed("github-copilot"),
    ),
    (
        "route-url-precedence",
        LATER,
        {**ROUTE, **C(b"custom_providers: [{name: p, base_url: invalid, api: https://models.github.ai}]\n")},
        installed("github-copilot"),
    ),
    (
        "route-named-endpoint",
        LATER,
        {**ROUTE, **C(b"model: {provider: github}\nproviders: {github: {api: https://example.org}}\n")},
        same,
    ),
    (
        "route-disabled-provider",
        LATER,
        {**ROUTE, **C(b"providers: {p: {enabled: false, base_url: https://models.github.ai}}\n")},
        same,
    ),
    (
        "route-disabled-shadow",
        LATER,
        {
            **ROUTE,
            **C(
                b"model: {provider: github}\nproviders: {github: {enabled: false, base_url: https://local.test}}\n"
            ),
        },
        installed("github-copilot"),
    ),
    (
        "route-legacy-mapping",
        LATER,
        {**ROUTE, **C(b"custom_providers: {p: {base_url: https://models.github.ai}}\n")},
        same,
    ),
    (
        "route-legacy-unnamed",
        LATER,
        {**ROUTE, **C(b"custom_providers: [{base_url: https://models.github.ai}]\n")},
        same,
    ),
    (
        "route-invalid-url-no-shadow",
        LATER,
        {**ROUTE, **C(b"model: {provider: github}\ncustom_providers: [{name: github, base_url: noop}]\n")},
        installed("github-copilot"),
    ),
    (
        "route-display-name",
        LATER,
        {
            **ROUTE,
            **C(
                b"model: {provider: github}\nproviders: {github: {name: Work, base_url: https://local.test}}\n"
            ),
        },
        same,
    ),
    (
        "route-space-alias",
        LATER,
        {
            **ROUTE,
            **C(
                b"model: {provider: github-models}\ncustom_providers: [{name: GitHub Models, base_url: https://x.test}]\n"
            ),
        },
        same,
    ),
    (
        "route-supplied-key-ignored",
        LATER,
        {
            **ROUTE,
            **C(
                b"model: {provider: github}\ncustom_providers: [{name: Work, provider_key: github, base_url: https://x.test}]\n"
            ),
        },
        installed("github-copilot"),
    ),
    (
        "route-duplicate-key",
        LATER,
        {
            **ROUTE,
            **C(b"providers: {p: {base_url: https://local.test}, P: {base_url: https://models.github.ai}}\n"),
        },
        same,
    ),
    (
        "route-bare-env-1.0.1",
        ["1.0.1", "1.0.2"],
        {**ROUTE, ".env": b"HERMES_INFERENCE_PROVIDER=github\nHERMES_INFERENCE_PROVIDER\n"},
        installed("github-copilot"),
    ),
    # v1.0.1 hermes_cli/env_loader.py:570-575: a run-elsewhere home has no own resolver layer.
    (
        "route-run-elsewhere",
        ["1.0.1", "1.0.2"],
        {
            **ROUTE,
            ".env": b"HERMES_INFERENCE_PROVIDER=github\n",
            "profiles_run_elsewhere/default.json": b"{}",
        },
        same,
    ),
    # v1.0.1 hermes_cli/dotenv_parser.py:21-38: invalid UTF-16 reads as Latin-1.
    (
        "route-utf16-fallback",
        ["1.0.1", "1.0.2"],
        {**ROUTE, ".env": b"\xff\xfe\nHERMES_INFERENCE_PROVIDER=github\n#"},
        installed("github-copilot"),
    ),
    # Google (from 1.0.0): P102 provider_use.py:131-188, hermes_cli/auth.py:280-312.
    (
        "google-invalid-url-no-shadow",
        ["1.0.1"],
        {
            **G,
            "cron/jobs.json": b'{"jobs":[{"provider":"gemini"}]}',
            **C(b"custom_providers: [{name: gemini, base_url: local}]\n"),
        },
        installed("google"),
    ),
    (
        "google-secret-length",
        V1,
        {
            **G,
            ".env": b"GOOGLE_API_KEY=abcd\n",
            "auth.json": b'{"credential_pool":{"openrouter":[{"api_key":"\\u0130ab"}]}}',
        },
        installed("google"),
    ),
    (
        "google-fallback-dedup",
        V1,
        {
            **G,
            **C(
                b"fallback_providers: [{provider: other, model: m}, "
                b"{provider: other, model: m, base_url: [generativelanguage.googleapis.com]}]\n"
            ),
        },
        same,
    ),
    (
        "ignore-user-config",
        V1,
        {**ROUTE, **C(b"model: {provider: github}\n"), ".env": b"HERMES_IGNORE_USER_CONFIG=1\n"},
        installed("github-copilot"),
    ),
    # L235:1113-1118,1206-1210: Camofox's rewritten list names Yuanbao for the next row.
    (
        "camofox-exposes-yuanbao",
        R2,
        {
            **d("camofox", "yuanbao"),
            **C(
                b"platform_toolsets: {cli: \"['browser', 'yuanbao']\"}\nbrowser: {cloud_provider: camofox}\n"
            ),
        },
        both(installed("camofox", "yuanbao"), has(SCOPED, ["camofox", "yuanbao"])),
    ),
    # v0.23.4 agent/secret_scope.py:409-412: the profile tokenizer reads a run-elsewhere home as empty.
    (
        "hass-run-elsewhere",
        ["0.23.4", "0.23.5", *R3],
        {**d("homeassistant"), ".env": b"HASS_TOKEN=x\n", "profiles_run_elsewhere/default.json": b"{}"},
        same,
    ),
    (
        "utf16-fallback-hass",
        ["1.0.1", "1.0.2"],
        {".env": b"\xff\xfe\nHASS_TOKEN=x\n!"},
        has(SCOPED, ["homeassistant"]),
    ),
    # P102 homes.py:206-214 with plugin_identity.py:212-291: a tree answers to its loader names.
    (
        "tree-identity-manifest",
        ["1.0.2"],
        {
            **C(b"toolsets: [spotify]\nplugins: {enabled: [music]}\n"),
            "cache/left-core.placed-spotify": b"",
            "plugins/spotify/plugin.json": b'{"name":"music"}',
        },
        installed("spotify"),
    ),
    (
        "tree-identity-not-dir",
        ["0.23.6", "1.0.2"],
        {
            **C(b"toolsets: [spotify]\nplugins: {enabled: [spotify]}\n"),
            "cache/left-core.placed-spotify": b"",
            "plugins/spotify/plugin.json": b'{"name":"music"}',
        },
        same,
    ),
    (
        "tree-identity-google",
        V1,
        {
            **G,
            **C(b"model: {provider: google}\nplugins: {disabled: [model-providers/google]}\n"),
            "cache/default-plugins.installing-google": b"",
        },
        installed("google"),
    ),
    # v1.0.2 gateway/config_loader.py:545-562,670-726 (from v0.23.6): normalized keys, last block, fallback.
    ("gateway-retired-key", R3, {**C(b"gateway: {feishu-platform: {app_id: x}}\n")}, has(SCOPED, ["feishu"])),
    (
        "gateway-last-block",
        R3,
        {**C(b"platforms: {homeassistant: {enabled: true}, HOMEASSISTANT: {enabled: false}}\n")},
        same,
    ),
    (
        "gateway-malformed-sibling",
        R3,
        {**C(b"platforms: {homeassistant: {enabled: true}, slack: {extra: null}}\n")},
        same,
    ),
    # P102 platform_use.py:44-87,100-128,252-255 (from v0.23.6).
    (
        "weixin-token-before-trim",
        R3,
        {
            **d("weixin"),
            **C(b'platforms: {weixin: {enabled: true, token: " ", extra: {account_id: a, token: x}}}\n'),
        },
        same,
    ),
    (
        "weixin-colon",
        R3,
        {
            **d("weixin"),
            **C(b'weixin: {enabled: true, account_id: "a:b"}\n'),
            "weixin/accounts/a:b.json": b'{"token":"x"}',
        },
        installed("weixin"),
    ),
    (
        "feishu-env-beside-unresolved",
        R3,
        {
            **C(b'platforms: {feishu: {app_id: "${MISSING}"}}\n'),
            ".env": b"FEISHU_APP_ID=x\nFEISHU_APP_SECRET=y\n",
        },
        has(SCOPED, ["feishu"]),
    ),
    (
        "wecom-callback-independent",
        R3,
        {
            **d("wecom"),
            **C(
                b'platforms: {wecom: {bot_id: "${MISSING}"}, wecom_callback: {enabled: true}}\n'
                b"_config_version: 54\n"
            ),
        },
        installed("wecom"),
    ),
    ("feishu-empty-key", R3, {**C(b'platforms: {feishu: {extra: {"": x}}}\n')}, has(SCOPED, ["feishu"])),
]
# On Windows the release refuses a colon in the account name (`a:b.json` would open an NTFS stream of
# `a`, not the login file): nothing is installed there.
WINDOWS_OUTCOME = {"weixin-colon": same}


@pytest.mark.parametrize(
    "case,target,files,check",
    [pytest.param(c, t, f, k, id=f"{c}-{t}") for c, targets, f, k in CASES for t in targets],
)
def test_tagged_outcome(tmp_path, case, target, files, check):
    import os

    if os.name == "nt":
        check = WINDOWS_OUTCOME.get(case, check)
    root = build(tmp_path, files)
    owed = migrate(root, target)[1]
    path = root / "config.yaml"
    data = path.read_bytes() if path.exists() else None
    cfg = yaml.safe_load(data) if data else None
    assert check(data, cfg, owed, files), (cfg, [o.message for o in owed])
    # Idempotent: a second run changes nothing (and skips, unless the home is reported again).
    again, reported = migrate(root, target)
    assert again == [not reported]
    assert (path.read_bytes() if path.exists() else None) == data


@pytest.mark.parametrize("target", TO_1_0_0)
def test_unrepaired_reading_is_reported(tmp_path, target):
    root = build(tmp_path, {**d("singularity"), ".env": b"TERMINAL_ENV=singula\x00rity\n"})
    owed = migrate(root, target)[1]
    assert [(o.home, o.kind) for o in owed] == [("root", "damaged")]
    assert "NUL bytes or a UTF-16 encoding" in owed[0].message
    assert not (root / "config.yaml").exists()


@pytest.mark.parametrize("target", LATER)
def test_sweep_stop_is_reported(tmp_path, target):
    root = build(
        tmp_path,
        {
            **d("singularity"),
            **C(
                b"_config_version: .inf\nbrowser: {cloud_provider: camofox}\n"
                b"terminal: {backend: singularity}\n"
            ),
        },
    )
    owed = migrate(root, target)[1]
    assert [(o.home, o.kind) for o in owed] == [("root", "damaged")]
    assert "camofox: _config_version is not a finite number" in owed[0].message
