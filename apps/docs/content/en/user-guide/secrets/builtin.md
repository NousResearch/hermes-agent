# Built-in Secret Store

Hermes ships an encrypted, profile-scoped secret store for credentials an agent should be able to **use** without ever seeing. There is no external service, plugin, or daemon: secrets live in `~/.hermes/secrets/` and are resolved inside Hermes at the moment a command or script runs.

## Quick start

```bash
hermes secrets set GITHUB_TOKEN          # masked prompt; the value is never echoed
hermes secrets set STRIPE_KEY --stdin    # read the value from stdin (scripts/CI)
hermes secrets list                      # names only, never values
hermes secrets rm GITHUB_TOKEN
```

Values are never accepted as command-line arguments, so they stay out of shell history and process listings. `hermes secrets list` prints names only.

## Using a secret from the agent

Reference the secret by name through the `HERMES_SECRET_<NAME>` environment variable. Hermes injects the value into that child process only when the command or script mentions the reference.

**Terminal**

```bash
curl -H "Authorization: Bearer $HERMES_SECRET_GITHUB_TOKEN" https://api.github.com/user
```

**`execute_code`**

```python
import os
token = os.environ["HERMES_SECRET_GITHUB_TOKEN"]
```

The agent sees only the name. The value never enters tool arguments, tool results, logs, or the session database. If a command echoes the value, Hermes' exact-value redactor replaces it with `«redacted:secret-source»` in the tool result.

A command that does not mention a reference receives none of the stored secrets, so `env` alone does not expose them. Referencing a name that is not stored returns a clear error listing the available names.

## Security model

- **Encrypted at rest.** The store is a Fernet-encrypted file, `~/.hermes/secrets/store.json.enc`. Its key is `~/.hermes/secrets/store.key` (0600, in a 0700 directory) by default, or an OS keychain entry when `secret_store.key_storage: keychain` is set in `config.yaml` (falls back to the key file when no OS keychain is reachable).
- **Profile-scoped.** Each profile has its own store and key under its own `HERMES_HOME`. The store directory is read-denied to the file tools, protected from generic writes, hidden from the web file browser and media delivery, and excluded from profile exports.
- **Injected, not exposed.** Values are passed to the child process through its environment, never through argv or the command text. `execute_code` sets the referenced variables for the duration of one cell and restores the kernel environment afterwards.
- **Redacted.** Resolved values are registered with the exact-value redactor for the active profile, so tool output, streaming output, and logs scrub them.
- **Not a containment boundary.** As with any local credential store, code running as the same OS user (including the terminal tool itself) can read the key file or call the store API. Use OS-level isolation (a container, remote sandbox, or whole-process wrapper) when the model is adversarial; see [SECURITY.md](https://github.com/NousResearch/hermes-agent/blob/main/SECURITY.md).

## Supported backends

| Surface | Support |
|---|---|
| `terminal` (local) | Yes |
| `terminal` (Docker) | Yes — values travel through the Docker client environment, not argv |
| `terminal` (SSH, Modal, Daytona, Vercel, device, plugin backends) | Refused with a clear error |
| `execute_code` (local kernel) | Yes — per-cell environment, restored after the cell |
| `execute_code` (remote kernel / per-call) | Yes — values ship in the owner-only sandbox env file or cell request |

## Configuration

```yaml
secret_store:
  key_storage: file   # file (0600 store.key) | keychain (OS keychain; file if none)
```
