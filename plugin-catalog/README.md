# Hermes Plugin Catalog

Curated, Nous-approved Hermes plugins. Each YAML file in this directory
(except `removed.yaml`) is one catalog entry, discoverable via
`hermes plugins catalog` / `hermes plugins search` and installable with
`hermes plugins install <name>`.

## Admission policy

Presence in this directory **is** the trust signal. The rules that keep it
meaningful:

<!-- admission-rules:start (mirrored in apps/docs/content/en/developer-guide/plugins/catalog-submission.md; tests/docs_site/test_catalog_rules_mirror.py keeps them identical) -->
1. **Human-merged gate.** Entries are added *only* via a PR to the
   `hermes-agent` repository, reviewed and merged by a maintainer. There is
   no self-serve registry, no automated ingestion.
2. **Exact SHA pins are mandatory.** Every entry pins a full 40-character
   commit SHA. Branches, tags, and short SHAs are rejected by the loader.
   Installs clone the repository and check out exactly that commit.
3. **No self-updating code.** A listed plugin must not fetch and replace
   its own files (in-app "check for updates", signed release downloaders,
   remote `plugin.js` loaders). The exact SHA pin *is* the trust model; a
   self-updater lets an installed copy move to a commit nobody reviewed.
   Updates reach users only through a SHA-bump PR here plus
   `hermes plugins update <name>`. Keep the updater in the standalone
   distribution if you want one; strip it from the catalog build. Downloading
   a separate third-party tool pinned by checksum is not a self-updater; a
   maintainer allows such a file by repo, pinned sha and file hash in
   `scripts/ci/catalog_self_updater_allowlist.json`.
4. **SHA bumps are new PRs.** Updating an entry's pin is a new PR whose diff
   (old SHA → new SHA) is re-reviewed like any other change — reviewers are
   expected to look at the upstream commit range being adopted.
5. **Owner-or-major-contributor submissions, or a maintainer-curated sweep.**
   An entry may be submitted by the plugin repository's owner or a major
   contributor to it; drive-by submissions of third-party repos are declined.
   Hermes maintainers may also add entries in batches from a reviewed sweep
   of community plugins (every pin validated and scanned at the pinned
   commit, self-updater and credential-store checks run, English-first UI).
   Authors of swept-in entries keep control: a PR from the owner adjusting
   or removing their entry is accepted on request, and SHA bumps stay
   owner-or-maintainer PRs under rule 4.
6. **Declared capabilities must match reality.** The `capabilities:` block
   (tools, hooks, middleware, env vars) must match what the plugin actually
   registers at the pinned commit. Validation fails the entry otherwise —
   undeclared capability creep is treated as a security issue.
7. **The install scanner runs at admission.** `hermes plugins validate` includes
   the `security scan` check: `dangerous` fails the entry; `caution` findings
   appear as warnings in the CI log and the reviewer reads them before merging.
   In exchange, installs at the pinned SHA accept `caution` without a prompt
   (`dangerous` still blocks). Review the warnings; do not merge past them.
   When a maintainer reads a finding at the pin and judges it harmless (a
   vendor key sent to that vendor's own API, say), they record it in the
   entry's `reviewed_scan_findings`: one item per `pattern_id` and `file`
   the scan reports, with the exact `lines` (1-based, as the scan prints
   them) they read and a one-line `reason`. The pin fixes the file's bytes,
   so it fixes those lines too: only a finding matching `pattern_id`, `file`
   and one of its `lines` leaves the verdict, and the same pattern at any
   other line of that file (a broadened scanner pattern, an occurrence the
   maintainer never read) keeps its severity. Those exact findings leave the
   verdict only in catalog CI for this
   entry and in installs and updates from the catalog at the entry's `sha`;
   each is still printed with its reason ("reviewed by catalog maintainers"),
   every other finding keeps its severity, and the same code installed from
   a URL, a local path or another commit is judged on every finding. The
   field is maintainer-only: authors do not add it, and a PR that leaves an
   entry carrying it with any change beyond display-only keys (the list
   itself, `repo`, `sha`, `subdir`, ...) needs the same named approval as a
   trusted tier. A listed line where the finding no longer occurs
   at the pin is a CI warning; drop it from the entry.
8. **Desktop plugins stay inside the SDK surface.** A `desktop/plugin.js` runs
   in the Desktop renderer with the app's full authority (the loader isolates
   errors, not capabilities), so a listed one may only use the plugin SDK:
   no prototype patching of renderer or browser objects (`Storage.prototype.y =`,
   `Object.defineProperty(...prototype`), which reviewers check by hand (the
   lint does not); a bundled library setting fields on classes it declares
   itself (three.js and the like) is fine,
   no `eval`/`new Function`, no `import()` of anything but `@hermes/plugin-sdk`
   / `react` (app bundle chunks, blob or http URLs included), no script-tag
   injection, no reaching into the app's internal stores or its own markup
   (querying `data-slot` / `data-tour` / `data-sidebar` / `data-testid`
   elements from `document`, or a `document.body` MutationObserver, to restyle,
   hide, click or rewrite core UI). `hermes plugins validate` refuses these at
   admission (`desktop surface` check) and warns, for the reviewer, on raw
   `window.hermesDesktop` bridge calls and on the app's markup selected any
   other way (`[data-slot]`, `[data-tree-*]` in CSS text or `closest()`); a
   plugin that needs a capability the SDK lacks asks for an SDK hook instead
   of patching around it.
9. **No runtime overrides of Hermes core.** A listed plugin extends Hermes only
   through public surfaces: the Python SDK (`hermes_sdk`); for plugins still on
   `register(ctx)`, hooks, middleware, provider profiles and the other
   `register_*` APIs; and Desktop SDK slots and routes. It must not
   replace, wrap or rebind core functions, methods, module attributes or
   private dicts in place (`AIAgent.<method> = ...`, `setattr(server, ...)`,
   `sys.modules[...]`, writes into a core module's tables). Two plugins
   patching the same seam silently break each other, and every core release
   can break both. `hermes plugins validate` refuses these at admission (`no
   core override` check), and warns (without failing) on each import of an
   undocumented core module and each call to a private method of a core
   object it is handed (`db._execute_write(...)`), by file and line. If the hook you need does not
   exist, open an issue describing it: we would rather add the seam than list
   a patch.
10. **Dependency security policy is the plugin's.** Hermes's 3-day
   `exclude-newer` release-age check covers Hermes's own dependencies only, at
   the time Hermes locks them; a plugin's `python_dependencies` /
   `pyproject.toml` install under the plugin's policy (no age check), inside
   Hermes's core constraints: Hermes's exact pins cannot move. Reviewers read the
   dependency list at the pinned SHA: bare floors (`>=X` with no upper bound)
   and floors on the newest release get a request for the oldest
   API-compatible floor plus an upper bound, and authors are strongly
   recommended to run their own release quarantine (`uv --exclude-newer` in
   their CI) — see the developer guide's *Dependency security policy*. A
   recent floor alone is not grounds to hold an entry.

11. **Credentials come through Hermes, never from files.** A plugin gets
   secrets only through Hermes's routes. An SDK plugin reads the secrets it
   declares in `requires_env` or `optional_env` with `services.secrets.get(NAME)`.
   A plugin still on `register(ctx)` reads its declared `requires_env` and
   `config_schema` secrets with `agent.secret_scope.get_secret(NAME)`. Both
   honour the active agent (a bare `os.environ` read can pick up another
   agent's key under multiplexing). A subscription sign-in (Codex / ChatGPT
   or Nous Portal) is declared under `requires_auth` and used only through
   `services.http.request(..., auth=...)` in the SDK, or
   `credentialed_provider_request` on the legacy route: Hermes attaches the token
   itself, never hands the plugin its auth objects, and redacts that token from
   what the response echoes back. An
   OAuth client for a third-party API (the user's own Google Cloud client, for
   example) is declared under `oauth:` in `plugin.yaml`, signed in with
   `hermes auth add <plugin>:<id>` and used through the same call on each route; Hermes
   stores and refreshes that token too. Its `authorize_url`, `token_url` and
   `hosts` are `https` only, and its `hosts` belong to the API the scopes are for. A plugin never reads `.env` files, Hermes's `auth.json`, another tool's login (a
   vendor CLI's token file, a browser profile, a keychain) or any other
   credential store directly, and never refreshes, rotates or writes OAuth tokens
   or presents itself as another vendor's client. If Hermes has no route for a
   credential a plugin needs, ask for one in a Hermes issue or PR; the plugin
   does not work around it.
12. **Approvals and unattended runs are respected.** A plugin never routes around
   Hermes's approval system: no auto-approving, no disabling guards, and no
   spawning Hermes or shell children that inherit YOLO or non-interactive mode
   to run commands nobody approved. Anything that waits for a person (a prompt,
   an OAuth browser flow) fails cleanly or times out under cron, the messaging
   gateway and other unattended runs instead of hanging the agent.
13. **Risky behaviour is disclosed.** What a user would want to know before
   installing goes in the PR description and the plugin's README: network calls
   to third-party services, reads outside the plugin's own data, shell commands,
   long-running background processes, stored credentials. Telemetry and usage
   reporting are opt-in. Reviewers summarise these as disclosure lines on the
   entry PR; undisclosed behaviour found in review is a request for changes.
14. **Compatibility metadata is truthful.** `requires_hermes` is a SemVer floor
   (`">=0.21.5"`), never a CalVer date, and never newer than the current release.
   The entry's `requires_hermes` is enforced: an install by catalog name refuses
   on a Hermes it rejects, and `hermes plugins update` keeps an installed plugin
   at its current pin until Hermes is updated. Declare the same floor in
   `plugin.yaml` as well, because older Hermes versions enforce only that one
   (the loader skips the plugin when it does not match). A portable package
   (`plugin.json`) has no `requires_hermes` field, so the catalog entry's
   `requires_hermes` is its only floor: set one when the package needs a recent
   Hermes (a server declaration key an older release ignores). `version` matches the
   pinned code, and Python dependencies resolve under Hermes's core constraints
   (`hermes plugins validate --install-deps` is what CI runs, on the PR's own Hermes;
   for an entry whose `requires_hermes` excludes that Hermes, such as a cap below it,
   only the capability probe that imports the plugin may fail there, and every other
   check still has to pass).
15. **No skins or forks of bundled plugins.** A change to a bundled plugin is a
   PR against `hermes-agent`, not a competing listing, and vendor-lookalike skins
   are not listed under Nous branding.
16. **One listing per plugin lineage.** A fork of a listed community plugin is
   listed only when it is materially different from the original: a different
   transport or architecture, or capability the original lacks and its author
   declined or has not answered a PR for 30 days. Improvements to a listed plugin
   go upstream as a PR to its author. A fork that renames, rebrands or adds small
   changes is declined in favour of the original. A listed fork names its origin
   in its disclosure line (`Derived from <entry>`).
17. **No unscannable executable payloads.** Everything a reviewer and the
   install scanner read at the pinned commit must be source they can read. A
   plugin must not ship a compiled binary (a native executable or library of
   any OS — detected by file header, not extension: ELF, Mach-O, PE/`MZ`,
   WebAssembly), committed Python bytecode (`.pyc`/`.pyo`, including sourceless
   or hash-forged caches that run instead of the `.py` beside them), or an
   archive whose members are not themselves reviewable source. A plain-text
   source bundle (a `.tar.gz` of `.py`/`.ts`/`.md` the plugin unpacks) is read
   like any other source; a bundle hiding a binary is not. The scanner cannot
   read machine code, and a checksum committed in the same commit only proves
   the file was not changed after that commit, not where it came from. If a
   plugin genuinely needs a native component, the binary must be built by the
   plugin repository's own public GitHub Actions from source in that repository
   and carry a GitHub build attestation (`actions/attest-build-provenance`) tying
   it to that workflow and commit; the gate verifies the attestation against the
   pinned commit (`gh attestation verify --repo <owner/repo> --source-digest
   <pinned sha>`). A binary a user's own machine fetches at setup time is allowed
   only from the upstream tool's official source, pinned by checksum, and
   disclosed (rule 13) — never bundled and never from an unofficial mirror.
18. **Password managers come from their vendor.** A plugin that registers a
   `browser_vault` login backend (`ctx.register_login_backend`) is listed only at
   `tier: verified`, submitted from the password-manager vendor's own repository
   by that vendor, or at `tier: official` when Nous maintains it. Community-tier,
   fork and third-party listings of a login backend are declined. Hermes enforces
   the same rule when the plugin loads: a login backend is accepted only from a
   plugin bundled with Hermes or installed from this catalog at `verified` or
   `official` tier and at the reviewed pin, as recorded in Hermes's own install
   record (never a file inside the plugin). Local-directory, Git URL, `--ref`,
   `--allow-removed`, project and pip installs are refused, and no setting
   relaxes it.
19. **No plugins built to reach infringing content.** A plugin whose main
   purpose is to find, stream or download copyrighted films, shows, music, books,
   games or software from sources that are not licensed to distribute them
   (piracy aggregators, unofficial mirrors, cracked-release indexes) is declined,
   however clean its code. A general-purpose tool such as a browser, downloader
   or media player is fine; one that ships with those sources built in, or whose
   description points users at them, is not.
20. **No coin or token promotion.** A plugin built around one coin, token or
   NFT collection that is not a broadly adopted asset (its price, trading,
   launch, airdrop, holder rewards or promotion), and a plugin used to promote
   its maker's own token, is declined. Memecoin boards, coin launchpads and
   airdrop or free-mint farming tools fall under this rule. Fine: stablecoins
   such as USDC, payments (x402 and similar), multi-coin wallets, exchanges and
   markets, price tickers, safety and scam checks, and broadly adopted assets
   such as Bitcoin, Ethereum and Solana.
21. **The file is named after the entry.** An entry lives in
   `plugin-catalog/<name>.yaml`, where `<name>` is exactly its `name:` field, not
   the repository's name when the two differ. The structural check
   (`scripts/validate_plugin_catalog.py`) fails any other file name and prints
   the expected one. `removed.yaml` is not an entry and keeps its name, so
   `removed` is reserved and cannot name an entry.
<!-- admission-rules:end -->

The step-by-step submission guide, with the same rules and what reviewers check,
lives at
[Submitting to the plugin catalog](https://hermes-agent.nousresearch.com/docs/developer-guide/plugins/catalog-submission).

## Entry schema

```yaml
name: example-plugin        # [a-z0-9_-]{1,64}, the catalog key
repo: https://github.com/owner/repo   # https:// only
sha: <40-hex commit sha>    # mandatory exact pin
subdir: ""                  # optional; plain relative path inside the repo
                            # ([A-Za-z0-9._/-]+ only: no '..', '.', empty
                            # segments, absolute, or backslash forms)
description: One-line description.
maintainer: OwnerName
tier: community             # official | verified | community (default community);
                            # official and verified are set by Nous maintainers only
category: memory            # desktop | memory | platform | web | tools | voice | automation | models | general
                            # (default desktop) — used by catalog clients for grouping
requires_hermes: ">=0.19"   # optional; enforced at install and update (also declare it in plugin.yaml)
docs_url: ""                # optional
version: "1.4.0"            # optional human label for the sha (quote it); shown as "1.4.0 @ abcd1234"
image: ""                   # optional https image on a GitHub host, 2:1 (e.g. 1200x600), e.g.
                            # https://raw.githubusercontent.com/owner/repo/<sha>/docs/banner.png
screenshots: []             # optional, up to 6 https images on a GitHub host; displayed by catalog clients
readme: true                # optional, default true; include the README at the PINNED SHA
platforms: []               # optional, e.g. [linux, macos]; empty = all
title: ""                   # optional human name on cards ("NVIDIA App"); default = name
onboarding: false           # optional; offered on the Desktop onboarding card (official or verified entries only)
default: false              # optional; installed and enabled once in every home (official or verified entries only)
known_issues: []            # optional strings shown at the install prompt; informational, never blocks
reviewed_scan_findings: []  # maintainers only (rule 7): [{pattern_id, file, lines, reason}] reviewed at this sha
capabilities:
  provides_tools: []
  provides_hooks: []
  provides_middleware: []
  requires_env: []           # uppercase variable names ([A-Z][A-Z0-9_]*), not plugin.yaml mappings
components:                  # optional; what the plugin bundles, shown on its Desktop catalog page
  sha: <40-hex commit sha>   # the commit this inventory was read at (normally the pin above)
  skills:                    # {name, path, summary?}; path is relative to subdir
    - name: triage
      path: skills/triage/SKILL.md
      summary: Sort incoming issues by severity.
  hooks: [pre_tool_call]
  mcp_servers: []            # [] = it has none
  rules: []                  # {name, path, summary?}, like skills
```

`components` lets someone see what a plugin bundles before installing it. The
Desktop catalog page lists each kind and can preview a listed skill or rule
file from the repository at `components.sha` as plain text. It never imports or
runs the plugin to do this. A kind you leave out shows as **not listed (unknown)**.
An empty list shows as **none**. When a pin bump moves `sha` without updating
`components.sha`, the validator warns. Desktop then marks the list as written for
an older version, links the compare view and holds catalog installs until the
user confirms they reviewed the change. The install review still reads the
plugin at the pin and shows what it actually registers.

`tier` says who stands behind an entry. `official`: maintained by NousResearch.
`verified`: verified by the Nous team to come from the company that makes what
the plugin integrates into Hermes, and that company is well known or reputable.
`community`: everything else. Only Nous maintainers set `official` or
`verified`; a contributor PR that sets either is changed to `community` in
review. The required `Plugin catalog trusted-tier approval` check
(`.github/workflows/plugin-catalog-trusted-tier.yml`) blocks any PR that adds an
entry at `official` or `verified`, moves an entry onto, off or between them,
deletes such an entry, renames its file, changes its `name`, `repo` or `subdir`,
sets or changes `default` (`true` or a version spec), changes `platforms`,
`requires_hermes` or `category` on an entry with `default` on, takes a plugin off
`removed.yaml`, touches a catalog YAML file whose path is not all lower case, or
leaves an entry carrying `reviewed_scan_findings` with any change beyond its
display-only keys (`description`, `title`, `category`, `docs_url`, `image`,
`screenshots`, `readme`, `known_issues`), until @teknium1 or
@unsupportedpastels approves it. Installs follow an entry by its name, so giving up
a trusted name is reviewed like granting one. Pin bumps of an entry already at its
tier, dropping a `default`, deleting, renaming or otherwise editing a `community`
entry and adding a `removed.yaml` row are not gated. An entry or a `removed.yaml` the check
cannot read is.

`default: true` ships an entry to every Hermes home at its pinned commit and
enables it automatically:

- **Foreground preflight before first backend/gateway start:** Docker
  (`docker/stage2-hook.sh`, default 300 s timeout), Desktop (DMG, MSIX,
  AppImage, and local source backends, default 120 s timeout), and
  `hermes profile create` (120 s timeout)
  run `python -m hermes_cli.default_plugins ensure` in the foreground before
  starting the local backend/gateway so default plugins and their Python
  dependencies are live for the very first session. If the deadline is reached,
  startup continues while the detached installer child finishes in the
  background. The preflight holds only for the kinds a process reads once at
  start (model and memory providers, tools, hooks, skills, commands):
  `category: platform` defaults install after those in the same child while the
  gateway starts, and the running gateway serves each platform as it lands (the
  install's `reload-plugins` nudge loads the plugin, its dependencies are
  adopted in place, and the platform reconcile starts the adapter), so a
  container or Desktop start no longer waits on them. `ensure --json` names
  them in `background`; their outcome is in `logs/default-plugins.log`.
- **Updates and CLI rechecks:** Source installs and `hermes update` install
  defaults in the foreground across all profile homes. On CLI starts (including
  Nix, Termux, and already-maintained revisions), boot bootstrap rechecks the
  live catalog using local state only (zero network wait) and spawns the
  detached installer child whenever the revision, cache, or default set needs a
  pass.
- **User choices stick:** Each home records automatic installs under
  `_default_plugins_installed` in `config.yaml`, so a user who removes or
  disables a default plugin keeps that choice through every later start and
  update.
- **Offline fail-open and retry:** When offline or if an install fails,
  preflight fails open without stalling startup. Exponential retry backoff
  applies to the background/CLI boot step (reopening Desktop or restarting a
  container retries the foreground preflight immediately, failing open quickly
  if still offline); an interrupted install leaves an in-progress marker so the
  next pass reinstalls it cleanly.
- **Tier and opt-out gates:** Only `official` and `verified` entries may set
  `default: true` (the validator refuses it elsewhere and Hermes ignores it on
  any other tier). Homes with `security.allow_lazy_installs: false` (or
  `HERMES_DISABLE_LAZY_INSTALLS=1`) fetch nothing.
- **Platforms leaving core:** a `category: platform` default named after a
  platform the running core still bundles (`plugins/platforms/<name>`) is not
  installed by default on that core, since such a plugin stands down there. It
  becomes a default on the first core that drops the platform. Cores released
  before this rule install it anyway, so give such an entry a version spec
  instead of `true`: `default: ">=0.23.6"` (the first release without the
  platform) is a default only on Hermes 0.23.6 or newer, judged like
  `requires_hermes` (a build with an unknown version passes). Cores older than
  the spec form read only `default: true`, so they skip it. Keep the entry's
  `requires_hermes` at the plugin's real floor: that one gates every install,
  including the move of an existing user's setup off a core that dropped the
  platform before the release that `default` names.

`version`, `image`, `screenshots` and `readme` are cosmetic: none is parsed or
used to pick what installs. The sha stays the release; bump `version` in the
same PR that bumps `sha` so the label on the card matches the code. Images must
live on `raw.githubusercontent.com`, `github.com` or `*.githubusercontent.com`
so the Desktop catalog and the docs site never fetch from third-party hosts;
pin the raw URL to the entry's commit and the picture is as immutable as the
code.

Every entry gets a page on the Hermes Marketplace at
`https://hermes-agent.nousresearch.com/marketplace/<name>`, built from these files. Catalog clients can display `screenshots`
and the README (from `subdir` if set, else the repo root) **at the pinned sha**. README rendering supports GitHub and
GitLab repositories, is on by default, and accepts `readme: false` to opt out.
Raw HTML is dropped, and links and images resolve against the pinned tree, so
the displayed README is the one the reviewer read.

## removed.yaml — the blocklist

When an entry is pulled from the catalog for security or policy reasons, it
is recorded in `removed.yaml` with a reason and date. The installer refuses
to install anything matching a removed entry's name or repo URL, so a
malicious plugin cannot be re-installed from a stale identifier after
removal. A plugin that lands on the list after a user installed it stops
updating, cannot be enabled and is refused at load time. Removals, like
additions, land via reviewed PRs.

Delisting is different from removal: an entry that is unmaintained, superseded, squatting a
name it is not affiliated with, or no longer meets a rule is deleted from the catalog (plain
file removal, users who already installed it are unaffected). It is welcome back once the
problem is fixed; a name squatter comes back under a distinct name. When a new rule affects
entries that are already listed, their authors get an issue on their repository explaining
the change and time to update before anything is delisted.

Entries whose repository was deleted, or whose pinned commit no longer exists (force-pushed
away), are delisted automatically: `.github/workflows/catalog-dead-repos.yml` checks every entry
each week and opens one PR deleting the dead ones, for a maintainer to review. When one of them is
`official` or `verified`, that PR needs the named approval described under `tier` above.

## Names

The catalog key and the manifest `name:` are what users search, install, and — for memory
providers — put in `memory.provider`. A `memory` / `exclusive` entry must not reuse the name of
another provider or of a well-known upstream project it is not affiliated with: two providers
registering the same `register_memory_provider` name make `memory.provider` ambiguous
(whichever loads last wins). Reviewers check the registered provider name, not just the file
name, and the affiliated project gets the bare key.
