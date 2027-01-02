# 1Password

Load API keys and service tokens from [1Password](https://1password.com/) at startup. You can combine Vault item fields and 1Password Environment variables in the same profile.

## How it works

1. You install the official [1Password CLI](https://developer.1password.com/docs/cli/get-started/) (`op`) and authenticate it — either with a **service-account token** (headless servers) or an **interactive/desktop session** (your laptop).
2. Map each Hermes variable to a Vault field or an Environment variable in `secrets.onepassword.env` in your profile's `config.yaml`.
3. After loading `.env`, Hermes checks the profile cache. On a cache miss, it runs `op read` for each Vault reference and `op environment secret get` once per distinct Environment `(ID, VARIABLE)` pair.
4. By default, mapped values override existing shell and `.env` values. Set `override_existing: false` to keep existing values. Protected startup variables and the authentication token cannot be overwritten.

Hermes never authenticates on your behalf and never downloads `op`: it shells out to your already-installed, already-trusted CLI. If `op` is missing, your session is locked, or a reference is wrong, Hermes prints a one-line warning and continues with whatever credentials `.env` already had — it never blocks startup.

## Authentication

`op` supports two non-interactive-friendly modes; Hermes works with either:

- **Service accounts** (recommended for servers/CI): create a service account in 1Password, grant it read access to the relevant Vault or Environment, and export its token as `OP_SERVICE_ACCOUNT_TOKEN` in `~/.hermes/.env`. The token is the credential — treat it like any other bearer token.
- **Desktop / interactive sessions** (laptops): run `op signin` (or enable CLI integration in the 1Password app). Hermes passes your `OP_SESSION_*` variables through to the `op` child process; commands the model runs (terminal, `execute_code`, MCP servers) do not inherit them. The 1Password cache key includes those session variables, so signing into a different account never serves a value cached under the previous identity.

## Bootstrap token

When you authenticate with a **service-account token**, that token is itself the bootstrap credential Hermes needs *before* it can resolve any 1Password reference. It must be present in `os.environ` of every process that resolves secrets — including cron jobs (`kanban.dispatch_in_gateway: false`), subprocess invocations, CLI runs, macOS launchd agents, and Docker containers — not just the interactive gateway. There are three ways to make it available, in order of precedence:

1. **In `~/.hermes/.env` (recommended).** `hermes secrets onepassword setup --token <token>` writes the token to `~/.hermes/.env`, exactly like Bitwarden's `BWS_ACCESS_TOKEN`. Because `load_hermes_dotenv()` always loads `.env`, the token is available everywhere with zero extra setup. This is the simplest reliable option.

2. **In `~/.hermes/.op.env` (gitignored).** If you'd rather keep the service-account token out of `.env` — for example so `.env` can be checked into a private dotfiles repo while the token stays out of version control — place it in `~/.hermes/.op.env`:

   ```bash
   echo 'OP_SERVICE_ACCOUNT_TOKEN=ops_...' > ~/.hermes/.op.env
   chmod 600 ~/.hermes/.op.env
   ```

   Hermes auto-loads `.op.env` at startup, **after** `.env`, and **never** overrides a token already present in the environment. `.op.env` is gitignored so the token never enters a committed file.

3. **Via systemd `EnvironmentFile` (Linux gateway).** If you run the gateway under systemd, you can inject the token directly into the service environment:

   ```ini
   [Service]
   EnvironmentFile=-/home/youruser/.hermes/.op.env
   ```

   A token injected this way takes precedence — Hermes detects that `OP_SERVICE_ACCOUNT_TOKEN` is already set and skips loading `.op.env` entirely.

If the token is reachable only through an interactive shell (`op signin`, `OP_SESSION_*` exports in `.bashrc`, etc.), it will **not** be inherited by cron jobs or freshly spawned subprocesses, and those contexts will log a warning and fall back to whatever credentials `.env` already held. Use one of the three options above for any non-interactive workload.

## Setup

### 1. Install and sign in to `op`

Follow the [1Password CLI getting-started guide](https://developer.1password.com/docs/cli/get-started/). Verify it works:

```bash
op whoami
```

### 2. Enable the integration

```bash
hermes secrets onepassword setup
```

This verifies `op` is on `PATH` (or use `--binary-path`), records your account/token settings, checks for an active session, and flips `secrets.onepassword.enabled: true`. Non-interactive flags:

```bash
hermes secrets onepassword setup \
  --account my.1password.com \
  --token-env OP_SERVICE_ACCOUNT_TOKEN \
  --token "$OP_SERVICE_ACCOUNT_TOKEN"
```

### 3. Map your credentials

Use `op://vault/item/field` for a Vault field. For **1Password Environments**, the minimum supported 1Password CLI version is **2.43.0**. Hermes uses its own reference format, `environment:///ID/VARIABLE`, with three slashes. Replace `ID` with the Environment ID and `VARIABLE` with the exact source variable name. Pass this reference to Hermes. The 1Password CLI does not use it as an `op read` reference.

```bash
hermes secrets onepassword set OPENAI_API_KEY    "op://Private/OpenAI/api key"
hermes secrets onepassword set MCP_TOKEN "environment:///abc123/SERVICE_TOKEN"
```

Here is the equivalent mapping in `config.yaml` with an MCP server. Replace `abc123` and the example URL. The key on the left is the Hermes variable name, so `SERVICE_TOKEN` becomes `MCP_TOKEN`. The MCP header refers to that local name.

```yaml
secrets:
  onepassword:
    enabled: true
    env:
      OPENAI_API_KEY: "op://Private/OpenAI/api key"
      MCP_TOKEN: "environment:///abc123/SERVICE_TOKEN"

mcp_servers:
  example:
    url: https://mcp.example.com/mcp
    headers:
      Authorization: "Bearer ${MCP_TOKEN}"
```

**Access boundary.** Hermes runs `op environment secret get VARIABLE --environment ID --reveal --format=json` on a cache miss. The CLI returns only the requested variable to Hermes. Multiple aliases for the same variable share one call, but each distinct variable adds a CLI invocation and may increase latency and API usage. The mapping does not restrict account permissions: grant access only to Environments the account may read in full.

### 4. Preview and confirm

```bash
hermes secrets onepassword sync     # dry-run: resolve now, show what would apply
hermes secrets onepassword status   # config + binary + references + auth
```

From now on, every `hermes` invocation resolves the references at startup. You'll see a one-line summary in stderr the first time secrets are applied in a process.

## CLI

| Command | What it does |
|---|---|
| `hermes secrets onepassword setup` | Verify `op`, set account / token env var, enable |
| `hermes secrets onepassword status` | Show config, binary, auth, and configured references |
| `hermes secrets onepassword token` | Rotate the service-account token: validate with `op whoami`, then store it in `.env` |
| `hermes secrets onepassword set ENV_VAR REFERENCE` | Validate and save a Vault or Environment mapping |
| `hermes secrets onepassword remove ENV_VAR` | Drop a mapping |
| `hermes secrets onepassword sync` | Dry-run: resolve references now and show what would apply |
| `hermes secrets onepassword sync --apply` | Resolve and export into the current shell's environment |
| `hermes secrets onepassword disable` | Flip `enabled: false`; leaves mappings in place |

`op` and `1password` are accepted as aliases for `onepassword`.

## Configuration

Example Vault configuration with default settings in your profile’s `config.yaml`:

```yaml
secrets:
  onepassword:
    enabled: false
    env:
      OPENAI_API_KEY: "op://Private/OpenAI/api key"
      ANTHROPIC_API_KEY: "op://Private/Anthropic/credential"
    account: ""
    service_account_token_env: OP_SERVICE_ACCOUNT_TOKEN
    binary_path: ""
    cache_ttl_seconds: 300
    override_existing: true
```

| Key | Default | What it does |
|---|---|---|
| `enabled` | `false` | Master switch. When false, `op` is never invoked. |
| `env` | `{}` | Map each local variable to `op://vault/item/field` or `environment:///ID/VARIABLE`. Invalid mappings are skipped with a warning. |
| `account` | `""` | Account shorthand / sign-in address passed to both commands with `--account`. Empty uses `op`'s default account. |
| `service_account_token_env` | `OP_SERVICE_ACCOUNT_TOKEN` | Env var Hermes reads the service-account token from. Its value is exported to the `op` child as `OP_SERVICE_ACCOUNT_TOKEN` (the name `op` expects). Leave the var unset to use a desktop/interactive session. |
| `binary_path` | `""` | Absolute path to `op`. When set, it is used verbatim and `PATH` is **not** consulted — pin this to avoid trusting whatever `op` appears first on `PATH`. |
| `cache_ttl_seconds` | `300` | Reuse resolved values for this many seconds. Set to `0` to fetch fresh values and skip disk caching. |
| `override_existing` | `true` | Set to `false` to keep existing shell and `.env` values. |

## Failure modes

1Password never blocks Hermes startup. If anything goes wrong you'll see a one-line warning in stderr and Hermes continues:

| Symptom | Cause | Fix |
|---|---|---|
| `the op CLI was not found on PATH` | `op` not installed / not on PATH | Install the CLI, or set `secrets.onepassword.binary_path` |
| `op read failed for 'op://…': …` | Locked session, expired token, or no vault access | `op signin`, run `hermes secrets onepassword token` to rotate the service-account token, or grant the service account access |
| `op read returned an empty value for 'op://…'` | The referenced field exists but is empty | Fix the item/field in 1Password (an empty value is never applied — your existing env var is left intact) |
| `expected op://vault/item/field or environment:///ID/VARIABLE` | Invalid reference | Check the scheme, slash count and variable name |
| `op environment secret get exited …` | Unsupported CLI (needs `op` 2.43.0+), missing variable, or inaccessible Environment | Check the CLI version (2.43.0+), account, Environment ID, variable name and read access |
| `Invalid response from op environment secret get` | Malformed JSON, mismatched name/schema, or unusable value (empty/NUL/surrogate) | Check the CLI version (2.43.0+), exact source name and that the value is nonempty |
| `op read timed out` | Network blocked or 1Password slow | Check connectivity / the desktop app integration |

Startup warnings now include a `→` remediation line telling you exactly which command fixes the failure.

## Caching

By default, Hermes reuses a successful, complete fetch for **300 seconds** in memory and on disk. The profile's `op_cache.json` contains plaintext values for mapped variables and is written atomically with mode `0600` on POSIX systems. A change in 1Password can take up to the cache lifetime to appear on a new startup.

- The cache key fingerprints authentication material. The bootstrap token itself is never stored as part of the key.
- Changing the token, account, `OP_SESSION_*` variables or a mapping invalidates the cache.
- If a selected value fails to resolve, Hermes can still use successful results but skips caching that fetch.

To fetch fresh values without reading or writing the disk cache, set `cache_ttl_seconds: 0` alongside your existing `env` map. This does not delete a cache file created earlier.

```yaml
secrets:
  onepassword:
    enabled: true
    cache_ttl_seconds: 0
    env:
      MCP_TOKEN: "environment:///abc123/SERVICE_TOKEN"
```

## Security notes

- A 1Password service-account token can read every secret the account has access to. Store it in `~/.hermes/.env` (not `config.yaml`), and revoke + regenerate from 1Password if it leaks.
- Hermes refuses to let a resolved value overwrite the token env var itself, even with `override_existing: true`.
- `OP_SERVICE_ACCOUNT_TOKEN` is stripped from the processes the agent and its tools spawn (terminal, `execute_code`, background processes, cron scripts, CLI helpers). `terminal.env_passthrough` and skill `required_environment_variables` cannot re-allow it, so `op` run by the agent never sees the token. Hermes's own processes for the same agent still get it: its `op` child, a gateway it starts or restarts, and `key_cmd` helpers such as `op read`. To run `op` with the service account yourself, use your own shell; for `op` in the agent's terminal, use the desktop app integration or a Connect server.
- The `op` child process gets a minimal allowlisted environment (auth/session vars + `PATH`/`HOME` and the `op` config-location vars `OP_CONFIG_DIR`/`XDG_CONFIG_HOME`), not a copy of the full `os.environ`, so post-dotenv provider credentials aren't all inherited by the child. Set `OP_CONFIG_DIR` when `~/.config` is not writable by the Hermes user (common in containers).
- Hermes passes Vault references after the `--` option terminator. For Environments, it passes validated variable names and Environment IDs (via `--environment`) to `op environment secret get` and verifies the returned name matches exactly.

## When NOT to use this

- **Single-machine personal setups** where `~/.hermes/.env` is fine.
- **Air-gapped environments** that can't reach 1Password.
- **CI/CD** where an existing secrets-injection mechanism is already wired up — pick one path, not two.

The good case for this is multi-machine fleets, shared dev boxes, gateway VPSes, or anywhere you want centralized rotation and revocation across multiple Hermes installations.
