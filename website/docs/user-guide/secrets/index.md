# Secrets

Hermes can pull API keys from external secret managers at process startup instead of storing them in `~/.hermes/.env`. The bootstrap token for the secret manager lives in `.env`; every other provider key (OpenAI, Anthropic, OpenRouter, etc.) can stay in the manager and rotate centrally.

Supported:

- [Bitwarden Secrets Manager](./bitwarden) — `bws` CLI, lazy-installed, free tier works.
- [1Password](./onepassword) — `op://` references via the official `op` CLI; service-account or desktop session auth.
- [Command helper](./command) — any CLI vault (`keepassxc-cli`, `secret-tool`, `pass`, custom scripts) via a user-configured helper that prints `KEY=VALUE` lines.

## Multiple sources at once

You can enable more than one secret source at the same time — for example a team Bitwarden project alongside a personal vault plugin. Sources compose per env var with a deterministic precedence ladder:

1. **Your `.env` / shell wins by default.** A source only replaces a pre-existing value when its own `override_existing: true` is set (Bitwarden defaults to true so central rotation works).
2. **Mapped sources beat bulk sources.** A source where you explicitly bind env vars to references (an `env:` map) outranks a source that injects a whole project of secrets implicitly, regardless of ordering.
3. **First source wins.** Within the same shape, the order of the optional `secrets.sources` list (or registration order) decides. Later claims on an already-claimed var are skipped — with a startup warning, never silently.

`override_existing` never lets one source overwrite a var another source already claimed, and no source can ever overwrite another source's bootstrap token (e.g. `BWS_ACCESS_TOKEN`).

```yaml
secrets:
  sources: [bitwarden]     # optional explicit ordering
  bitwarden:
    enabled: true
    project_id: "..."
```

Every credential injected by a source is labelled with its origin — setup flows and `hermes model` show `(from Bitwarden)` next to detected keys so you always know where a value came from.

## Profiles and shared vaults

Two orchestrator-level knobs make one shared vault safe across [profiles](../profiles):

- **`secrets.preserve_existing`** — a list of env var names whose existing `.env` / shell value always wins, even against a source with `override_existing: true`. Use it for per-profile platform secrets (e.g. `FEISHU_APP_SECRET`) that intentionally differ across profiles while everything else rotates centrally:

  ```yaml
  secrets:
    preserve_existing: [FEISHU_APP_SECRET, TELEGRAM_BOT_TOKEN]
  ```

- **Profile aliasing** (on by default, `secrets.profile_alias: false` to disable) — when Hermes runs under a named profile, a vault secret named `FOO_<PROFILE>` (credential-shaped suffixes only: `*_API_KEY`, `*_TOKEN`, `*_SECRET`, `*_KEY`, `*_PASSWORD`) also hydrates the canonical `FOO`. Store `TELEGRAM_BOT_TOKEN_MILLA` in the shared project and the `milla` profile's adapters — which read the fixed name `TELEGRAM_BOT_TOKEN` — get the right value automatically. A var the vault supplies directly under its canonical name always beats an alias.

Both apply to every source — bundled and plugin — because they live in the orchestrator, not the backends.

One more shared-vault caveat: when several profiles share a single Bitwarden **machine account**, their gateways can start together and Bitwarden rate-limits the burst with `429 Too Many Requests`. Hermes treats that as transient: it retries after the delay the server suggests (up to two retries) and, if they are exhausted, falls back to the last successful fetch when one is cached — the plaintext disk cache by default (when `cache_ttl_seconds` is above 0), or, with `encrypted_cache.enabled: true`, the encrypted cache when it is younger than a positive `encrypted_cache.max_stale_seconds` (see the [Bitwarden page](bitwarden.md)). With no usable cached copy the fetch still fails and the profile starts without those secrets. If bursts are frequent, stagger the gateway restarts (`hermes -p <profile> gateway restart`) or give each profile its own machine account.

## Secrets in child processes

Terminal commands, `execute_code` sandboxes and [`no_agent` cron scripts](../features/cron.md#giving-a-script-a-credential) run with a sanitized environment: Hermes-managed credentials are stripped, and by default only variables you declare in `terminal.env_passthrough` (or a loaded skill's `required_environment_variables`) are forwarded. A secret source can additionally opt in to publishing its own supplied values (see below). A declared variable is forwarded with the **owning profile's** value — from that profile's `.env` or its secret sources — even when the profile is served by a multi-profile gateway or the Desktop/dashboard backend and its secrets never entered the process environment. A profile's declared value never reaches another profile's children, and the launch profile's `.env` credentials are dropped from children that run for a served profile. Provider credentials cannot be declared; see [Security → Credential scoping](../security.md).

## Automatic passthrough from a secret source

A secret source can opt in to forwarding the credentials it resolves to the profile's `terminal` and `execute_code` children, without listing every name in `terminal.env_passthrough`:

```yaml
secrets:
  bitwarden:
    enabled: true
    auto_passthrough: true   # default: false
```

The option is source-generic; the example uses the bundled Bitwarden source. It is per source and per profile. A source's names are bound to the profile whose child is running, so a multi-profile gateway never forwards one profile's vault values into another profile's shell. Values already owned by `.env` or another source are still not overwritten by default; the source publishes names it applied, or names where its value is identical to the already-present value. If the source has `override_existing: true` and wins, its applied value is published; otherwise a differing `.env` value stays `.env`-owned and is not published.

Guardrails are intentionally conservative:

- Provider credentials, adapter tokens, bootstrap tokens, config-plane names, process-control names (loader, shell, TLS overrides) and credentials Hermes consumes for itself are refused, even if the vault contains them.
- Multi-line values (kubeconfigs, certificates, private keys) and PEM-armored blocks are not forwarded.
- Names are refreshed on the next reset or first hydration of that profile. If the source is disabled, fails, or is removed, its names are cleared when that profile is re-evaluated.
- This is still an explicit opt-in: a compromised or misconfigured vault can expose the names it returns, so scope the source's project/folder accordingly.

For a single name or stricter control, keep using `terminal.env_passthrough`; see [Security → Environment Variable Passthrough](../security.md#environment-variable-passthrough).

## Adding your own backend

Third-party secret managers ship as standalone plugins, not core PRs. A backend subclasses `agent.secret_sources.base.SecretSource` (one required method: `fetch(cfg, home_path) -> FetchResult`) and registers via `ctx.register_secret_source(MySource())` in the plugin's `register(ctx)`. The orchestrator owns precedence, conflict handling, timeouts, and provenance — your source only fetches. Full guide with the contract rules, subprocess-safety helper, and conformance kit: [Building a Secret Source Plugin](../../developer-guide/secret-source-plugin.md).

The bundled set is deliberately closed (same policy as memory providers): Bitwarden and 1Password ship in-tree. Everything else — Infisical, Proton Pass, HashiCorp Vault, AWS Secrets Manager, OS keystores — belongs in plugin repos; share them in the Nous Research Discord (`#plugins-skills-and-skins`).
