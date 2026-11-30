# Native Agent Plugins — Layout and Loading

A native (agent) plugin is a Python package under `~/.hermes/plugins/` that adds tools,
hooks, slash commands, and CLI commands to Hermes. This reference answers the cold
questions — where plugins live, which ones actually load, and how to manage them.
Writing a plugin is covered by the developer guide
(`website/docs/developer-guide/plugins/index.md`); the user-facing feature page is
`website/docs/user-guide/features/plugins.md`.

Do not confuse this with **desktop app UI plugins** (`~/.hermes/desktop-plugins/`,
plain JavaScript — see `references/desktop-plugins.md`). A unified package ships both
halves in one folder (`~/.hermes/plugins/<id>/` with `plugin.yaml` plus
`desktop/plugin.js`); the desktop half has its own in-app enable toggle.

## When to Use

- "Why isn't my plugin's tool / slash command / CLI command showing up?"
- "Which plugins does this profile actually load?" / "Which profile has a plugin that does X?"
- Installing, enabling, disabling, updating, or removing a plugin.

## Where plugins live

Plugins are per-profile and resolve through the active home — use `$HERMES_HOME`,
never hardcode `~/.hermes`:

```
$HERMES_HOME/plugins/<name>/          # user plugins (the one root the gateway loads from)
  ├── plugin.yaml                     # manifest (name, version, provides_tools, provides_hooks, …)
  └── __init__.py                     # register(ctx) — wires tools, hooks, commands
$HERMES_HOME/plugins/<cat>/<name>/    # sub-category dirs, see below
```

- Default profile: `~/.hermes/plugins/`. Named profile:
  `~/.hermes/profiles/<name>/plugins/` — same layout, different home.
- Other sources, in discovery order (later wins on name collision, so a same-named
  user copy overrides the bundled plugin): bundled `<repo>/plugins/`, user
  `~/.hermes/plugins/`, pip `hermes_agent.plugins` entry points. A manifest that
  claims a bundled plugin's name from a differently named directory is skipped as an
  impostor, not an override.
- A plugin folder existing is only the first half — loading is gated below.

## The plugins.enabled gate — folder present ≠ loaded

User plugins are **opt-in**. Discovery finds every plugin (so it shows up in
`hermes plugins list` and in-session `/plugins`), but nothing with hooks or tools
loads until the plugin's name is in `plugins.enabled` in the active profile's
`config.yaml`. `plugins.disabled` is a deny-list that always wins if a name appears
in both lists.

The three states `hermes plugins list` reports:

| State | Meaning |
|---|---|
| `enabled` | in `plugins.enabled` — loads (in a new session) |
| `disabled` | in `plugins.disabled` — explicitly off; wins even if also in `enabled` |
| `not enabled` | discovered but never opted in — the default for anything newly dropped in |

Flip state:

```bash
hermes plugins                        # interactive toggle
hermes plugins enable <name>          # add to allow-list
hermes plugins disable <name>         # remove from allow-list + add to disabled
```

Kinds the gate does NOT cover (they load by their own rules):

| Kind | Activated instead by |
|---|---|
| Bundled platforms (`plugins/platforms/`) | Auto-loaded; the channel turns on via `gateway.platforms.<name>.enabled` |
| Bundled backends (e.g. `plugins/image_gen/`) | Auto-loaded; chosen via `<category>.provider` (e.g. `image_gen.provider`) |
| Memory providers (`plugins/memory/`) | All discovered; exactly one active via `memory.provider` |
| Context engines (`plugins/context_engine/`) | All discovered; one active via `context.engine` |
| Model providers (`plugins/model-providers/`) | Lazily discovered; picked via `--provider` or `config.yaml` |

User-installed platforms (`~/.hermes/plugins/platforms/`) and user-installed backends
ARE opt-in via `plugins.enabled` — only the bundled copies auto-load.

## Sub-category directories

Inside `plugins/` (any source), category directories route plugins to dedicated
discovery systems:

| Sub-directory | Holds | Collision rule |
|---|---|---|
| `plugins/<name>/` (root) | General plugins: tools, hooks, slash commands, CLI commands, bundled skills | later source wins (user overrides bundled) |
| `platforms/<name>/adapter.py` | Gateway channel adapters | later source wins |
| `image_gen/<name>/` | Image-generation backends | later source wins |
| `delegation/<name>/` | `delegate_task` routing strategies (`default` is today's routing) | later source wins |
| `memory/<name>/` | Memory providers (`MemoryProvider` subclass) | **bundled wins** — give a user provider a unique name |
| `context_engine/<name>/` | Context-compression engines | one active via `context.engine` |
| `model-providers/<name>/` | LLM provider profiles | **last-writer-wins** — a user copy of a bundled name replaces it |

## Project-local `./.hermes/plugins/` — not loaded by the gateway

The gateway runs every session (CLI, TUI, Desktop, messaging, cron) and discovers
plugins once for the whole process — never from the folder a session started in.
Project-local plugin directories are not loaded; setting
`HERMES_ENABLE_PROJECT_PLUGINS=true` in such a folder only makes Hermes warn at
session start (and in `gateway.log`). To use a plugin, install it as a user plugin
(`~/.hermes/plugins/` or `hermes plugins install`) and enable it.

## Common commands

```bash
hermes plugins list                          # every plugin with its state
hermes plugins search <term>                 # search the plugin catalog
hermes plugins install <name>                # catalog entry (repo @ reviewed pinned SHA)
hermes plugins install user/repo             # from Git; prompts Enable? [y/N]
hermes plugins update [name]                 # pull latest (local edits are autostashed and re-applied)
hermes plugins remove <name>                 # uninstall; also drops its enabled/disabled entries
hermes plugins enable <name>                 # add to allow-list
hermes plugins disable <name>                # remove from allow-list + add to disabled
hermes plugins capabilities [name]           # declared vs granted capabilities
```

## Pitfalls

- **"The plugin folder is there, so it's loaded"** — it isn't. A folder not in
  `plugins.enabled` (and not one of the ungated kinds) never runs. Check
  `hermes plugins list` before chasing anything else.
- **Wrong profile home.** Plugins are per-profile: `~/.hermes/plugins/` does not
  load for `hermes -p work`, whose home is `~/.hermes/profiles/work/`. "Which
  profile has plugin X?" = search `plugins/` across the profile homes, then read
  each candidate's `config.yaml` `plugins.enabled`.
- **Enabling is per-profile** — `config.yaml` is per-profile, so enabling a plugin
  in one profile does not enable it in another.
- **Memory providers activate via `memory.provider`, not `plugins.enabled`** — a
  dropped-in `plugins/memory/<name>/` loads only if `memory.provider` names it
  (and a bundled provider wins a name collision).
- **A newly enabled plugin's tools load in a new session** (its MCP servers and
  skills reach open chats immediately) — don't chase "the model can't see the new
  tool" inside a running session.
- **The desktop half is off by default** — the `desktop/plugin.js` half of a
  unified package only appears after the user toggles it on (Capabilities →
  Plugins), matching the Python half's `plugins.enabled` gate.

## Verification

- `hermes plugins list` shows the plugin as `enabled` (or, for an ungated kind,
  with its selection set — e.g. `memory.provider`).
- In-session, `/plugins` shows it as loaded.
- The plugin's tools are in the session's toolset; its `/command` and
  `hermes <plugin>` subcommands work.
