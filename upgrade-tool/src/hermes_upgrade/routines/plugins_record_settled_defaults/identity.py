"""Read the loader's names without importing or executing a plugin."""

from pathlib import PurePosixPath

from ruamel.yaml import YAMLError

from hermes_upgrade.lib import jsonio
from hermes_upgrade.lib.writers import config
from hermes_upgrade.passes.plugin_defaults_memory import State

# v1.0.0, v1.0.1, v1.0.2: git grep -l '^' <tag> -- 'plugins/*/plugin.y*ml' 'plugins/*/plugin.json';
# take parent relative to plugins, depth <=2, excluding BUNDLED_OWN_DISCOVERY (plugin_identity.py:166-170).
# Both flat manifests declare their directory name; nested registry keys are category/directory.
BUNDLED = frozenset(
    {
        "browser/browser_use",
        "browser/browserbase",
        "browser/firecrawl",
        "dashboard_auth/basic",
        "dashboard_auth/drain",
        "dashboard_auth/nous",
        "dashboard_auth/self_hosted",
        "dashboard_auth/session_token",
        "delegation/default",
        "disk-cleanup",
        "image_gen/deepinfra",
        "image_gen/fal",
        "image_gen/krea",
        "image_gen/meta-ai",
        "image_gen/openai",
        "image_gen/openai-codex",
        "image_gen/openrouter",
        "image_gen/xai",
        "platforms/a2a",
        "platforms/bluebubbles",
        "platforms/buzz",
        "platforms/discord",
        "platforms/email",
        "platforms/google_chat",
        "platforms/irc",
        "platforms/line",
        "platforms/matrix",
        "platforms/mattermost",
        "platforms/ntfy",
        "platforms/photon",
        "platforms/raft",
        "platforms/signal",
        "platforms/simplex",
        "platforms/slack",
        "platforms/sms",
        "platforms/teams",
        "platforms/telegram",
        "platforms/whatsapp",
        "platforms/whatsapp_cloud",
        "security-guidance",
        "video_gen/deepinfra",
        "video_gen/fal",
        "video_gen/openrouter",
        "video_gen/xai",
        "web/brave_free",
        "web/ddgs",
        "web/exa",
        "web/firecrawl",
        "web/keenable",
        "web/openai_native",
        "web/parallel",
        "web/perplexity",
        "web/searxng",
        "web/tavily",
        "web/xai",
    }
)

# v1.0.0-2 hermes_cli/left_core_migration/rows.py:157-312: plugin_key and plugin_names by plugin.
ALIASES = {
    "google": {"model-providers/google"},
    "langfuse": {"observability/langfuse"},
    "google-meet": {"google_meet"},
    "teams-pipeline": {"teams_pipeline"},
    **{
        p: {f"platforms/{p}", f"{p}-platform"}
        for p in ("yuanbao", "dingtalk", "wecom", "weixin", "qqbot", "feishu")
    },
}


# Copied from hermes-agent v1.0.2 hermes_cli/plugin_identity.py:53-56; changes: inline hints.py:168-170.
def identity(key: str) -> set[str]:
    return ({key} if key.strip() else set()) | ALIASES.get(key, set())


# pm/plugin_declarations.py:11-20,50-61 (native YAML precedence).
# Copied from hermes-agent v1.0.2 hermes_cli/plugin_identity.py:87-128; changes: no cache; shared readers.
def manifest(state: State, tree: str) -> str | None:
    for suffix in ("yaml", "yml", "json"):
        path = f"{tree}/plugin.{suffix}"
        if not state.home.exists(path):
            continue
        if suffix == "json":
            doc = jsonio.loads(state.home.read_text(path))
            name = doc.get("name") if isinstance(doc, dict) else None
            return name if isinstance(name, str) and name else None
        data = config.load(state.target, state.home.read_bytes(path))
        return str(data.get("name", PurePosixPath(tree).name))
    return ""


# Also plugin_identity.py:32-50 (skips and keys).
# Copied from hermes-agent v1.0.2 hermes_cli/plugin_identity.py:131-163; changes: sorted HomeView paths.
def walk(state: State, directory="plugins", prefix=""):
    try:
        children = list(state.home.iterdir(directory))
    except OSError:
        return
    for tree in children:
        child = PurePosixPath(tree).name
        if (child.startswith("__") and child.endswith("__")) or child.startswith((".install-", ".update-")):
            continue
        if child in {".claude-plugin", ".codex-plugin", ".cursor-plugin", ".devin-plugin", ".kimi-plugin"}:
            continue
        try:
            if not state.home.is_dir(tree):
                continue
            name = manifest(state, tree)
        except OSError, ValueError, YAMLError:
            continue
        if name:
            yield tree, f"{prefix}/{child}" if prefix else name, name
        elif name == "" and not prefix:
            yield from walk(state, tree, child)


# v1.0.0 plugin_identity.py:220-224 lacks v1.0.1's exact-key veto.
# Copied from hermes-agent v1.0.2 hermes_cli/plugin_identity.py:212-236; changes: tagged bundled keys.
def installed(state: State) -> dict[str, set[str]]:
    winners = {}
    for tree, key, name in walk(state):
        if "/" not in key and key in BUNDLED and key != PurePosixPath(tree).name:
            continue
        winners[key] = (tree, name)
    keys = set(winners) | BUNDLED
    result = {}
    for key, (tree, name) in winners.items():
        names = identity(key)
        if name.strip() and (state.target == "1.0.0" or name not in keys):
            names.add(name)
        result[tree] = names
    return result


# Copied from hermes-agent v1.0.2 hermes_cli/plugins_provenance.py:45-56; changes: overlay read.
def sidecar(state: State) -> dict:
    path = "plugins/.install-metadata.json"
    try:
        data = jsonio.loads(state.home.read_text(path)) if state.home.is_file(path) else {}
    except ValueError, OSError:
        return {}
    return data if isinstance(data, dict) else {}


# Copied from hermes-agent v1.0.2 hermes_cli/default_plugins.py:166-184; changes: reject out-of-tree rows.
def directory(state: State, rows: dict, name: str) -> str | None:
    for key, row in rows.items():
        if not isinstance(row, dict):
            continue
        block = row.get("catalog")
        named = block.get("name") if isinstance(block, dict) else row.get("catalog_name")
        if named != name:
            continue
        path = PurePosixPath(key)
        if path.is_absolute() or ".." in path.parts or not path.parts or any(c in key for c in "\\:\0"):
            raise ValueError("unresolvable installation directory")
        if state.home.is_dir(f"plugins/{path}"):
            return f"plugins/{path}"
    return f"plugins/{name}" if state.home.is_dir(f"plugins/{name}") else None
