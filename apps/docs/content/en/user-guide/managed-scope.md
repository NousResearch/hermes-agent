---
sidebar_position: 3
title: "Managed Scope"
description: "Administrator-pinned, user-immutable config and secrets via a system-level managed directory"
---

# Managed Scope

**Managed scope** lets an administrator push a baseline of configuration and
secrets that a standard (non-root) user **cannot override**. It is intended for
fleet/org deployments where IT needs to pin, for example, the model provider, a
shared API base URL, or `security.redact_secrets: true` across every user on a
machine.

When a managed scope is present, the values it specifies win over the user's
`~/.hermes/config.yaml`, `~/.hermes/.env`, and even the shell environment — for
exactly the keys it pins. Everything else stays fully user-controlled.

:::note[Different from a package-manager–locked install]
A package-manager–managed install (declarative-distro / formula) blocks *all*
config mutation and tells you to use your package manager. Managed scope is a
separate mechanism: it injects *specific immutable values* on a per-key basis
rather than locking the whole config. The two are independent and can coexist.
:::

## Where it lives

Managed scope is read from a system-level directory, default `/etc/hermes` on
Linux and macOS (native Windows has no default; see below):

```text
/etc/hermes/
├── config.yaml     # managed config layer (wins over ~/.hermes/config.yaml)
└── .env            # managed env layer (wins over ~/.hermes/.env + shell)
```

The directory and files are owned by `root` (directory mode `0755`, files
`0644`): readable by everyone, writable only by an administrator. **That
filesystem permission is the enforcement mechanism** — a standard user can read
the managed files but cannot edit them.

Either file is optional. A missing managed directory or missing file simply
means "no managed scope," and configuration resolves exactly as it does without
the feature.

### Relocating the directory

The location can be relocated with the `HERMES_MANAGED_DIR` environment variable
(for containers or non-`/etc` deployments). This is a deployment/bootstrap path
knob — like `HERMES_HOME` — set by the same administrator who owns the managed
files. Hermes ignores the variable (in any letter case) in every `.env`, secret
source and top-level `config.yaml` key, and logs a warning when it skips one: set
it in the launch environment (service unit `Environment=`, container image), not
in `~/.hermes/.env`. On NixOS, `services.hermes-agent.environment` is written to
`$HERMES_HOME/.env`, so it can't carry this variable: use
`systemd.services.hermes-agent.environment` (and
`systemd.services.hermes-backend.environment` when the backend runs),
`environment.variables` for interactive shells, or, in container mode, an `--env`
entry in `services.hermes-agent.container.extraOptions` with the directory mounted
through `container.extraVolumes`. The Home Manager module writes
`services.hermes-agent.environment` to the same `.env`: set the variable on the
user units instead, with `systemd.user.services.hermes-agent.Service.Environment`
(and `hermes-backend`) on Linux, or
`launchd.agents.hermes-agent.config.EnvironmentVariables` (and `hermes-backend`)
on macOS.

```bash
# Point managed scope at a custom directory (set by IT / the deployment, not the user)
export HERMES_MANAGED_DIR=/opt/org/hermes-policy
```

### Native Windows: machine policy

On native Windows, Hermes does not probe a default folder (`/etc/hermes` would
resolve to `\etc\hermes` on the current drive, which a standard account can
ordinarily create). An administrator names the managed folder with a machine
policy instead:

| Key | Value | Type |
|---|---|---|
| `HKLM\SOFTWARE\Policies\NousResearch\Hermes` | `ManagedDir` | `REG_SZ` |

Set it with Group Policy (registry preference or a custom ADMX), an MDM/RMM
registry policy, or from an elevated prompt:

```powershell
reg add "HKLM\SOFTWARE\Policies\NousResearch\Hermes" /v ManagedDir /t REG_SZ /d "C:\Program Files\Hermes\managed" /f
```

Hermes uses the folder only when all of these hold; otherwise it applies **no**
managed scope, logs why, and `hermes doctor` shows the reason:

- The value is `REG_SZ` (not `REG_EXPAND_SZ`, whose `%VARIABLES%` a user could
  change) and an absolute path on a local drive (no relative, UNC or `\\?\` paths).
- The registry key, the folder, every file and subfolder in it are owned by
  SYSTEM, Administrators or TrustedInstaller, and grant no other account the
  right to write, add entries, delete, or change permissions or owner.
- Every parent folder is owned by one of those accounts and grants no other
  account the right to delete or rename it or its children, or to change its
  permissions (being allowed to create *new* folders, as on `C:\`, is fine).
- None of them is a junction, symlink or other reparse point.

Hermes guesses no trusted folder: pick one whose permissions you set. Files
created by an elevated administrator are usually owned by Administrators; if a
file is owned by your own account, run
`icacls <path> /setowner *S-1-5-32-544 /T`. Folders created under
`C:\ProgramData` inherit an entry that lets standard users add files, so remove
it (`icacls <folder> /inheritance:r` and re-grant) or use a folder under
`C:\Program Files`. Permission changes are picked up within a few seconds.

While the policy value is set, `HERMES_MANAGED_DIR` is ignored on that machine,
so a per-user environment variable cannot repoint the managed scope. If the
named folder does not exist and its existing parents pass the same checks,
there is no managed scope, as with a missing `/etc/hermes`. Mapped network and
removable drives are refused. Checks that read the managed config strictly (security gates that
fail closed) report an error while the policy is set but refused. To check a machine
without changing it, run `python scripts/probe_windows_managed_policy.py` from
the Hermes checkout.

In remote mode the managed `.env` still applies; the remote gateway supplies
configuration and locks instead of the local managed `config.yaml`.

Without the policy, `HERMES_MANAGED_DIR` still works as described above, set in
the environment of an administrator-controlled launcher or service. A
machine-wide environment variable alone does not pin the value for interactive
sessions, because a per-user variable of the same name takes precedence when
Windows builds that user's environment.

:::warning
A user who can set `HERMES_MANAGED_DIR` can repoint managed scope at a directory
they control, defeating it. In a real deployment this variable should be fixed
by the administrator (e.g. baked into the service unit / container image), not
left user-settable. `hermes doctor` reports the *resolved* managed directory so
a redirect is visible.
:::

## Precedence

For the keys a managed layer specifies, the order is (highest wins):

| Tier | config.yaml | .env |
|---|---|---|
| 1 | `<managed directory>/config.yaml` (managed) | `<managed directory>/.env` (managed) |
| 2 | `~/.hermes/config.yaml` (user) | `~/.hermes/.env` (user) |
| 3 | built-in defaults | pre-existing shell environment |

Merging is **leaf-level**: pinning `model.default` does not freeze the rest of
`model.*`. A managed `config.yaml` of:

```yaml
model:
  default: org/standard-model
```

forces `model.default` for every user while leaving `model.fallback` (and every
other key) under user control.

:::note[Precedence note]
For the keys it pins, managed scope deliberately wins over the shell environment
too — otherwise it would not be "managed." This is the one place that inverts the
usual "an environment variable overrides config.yaml" rule, and it applies only
to the specific keys the managed layer specifies.
:::

When the managed `config.yaml` pins a non-empty `terminal.backend`, an agent
`.env` or `.op.env` that exists but cannot be read (a sandbox launcher withholds
them and passes the keys as environment) loads as absent with a warning; without
that pin the read error still stops Hermes.

## Seeing what's managed

```bash
hermes config        # shows a header naming the managed source + the pinned keys
hermes doctor        # reports the resolved managed dir + pinned key counts
```

If you try to change a managed value, Hermes refuses and names the source:

```bash
$ hermes config set model.default my/model
Cannot set 'model.default': it is managed by your administrator
(/etc/hermes/config.yaml) and cannot be changed.
```

The same applies to managed secrets — `hermes config set` / setup will not write
a user value for an env key pinned by the managed `.env`.

## Setting up a managed scope (administrators)

```bash
sudo mkdir -p /etc/hermes

# Pin some config values for every user on this machine
sudo tee /etc/hermes/config.yaml >/dev/null <<'YAML'
model:
  provider: nous
security:
  redact_secrets: true
YAML

# Optionally pin a shared, non-sensitive env value
sudo tee /etc/hermes/.env >/dev/null <<'ENV'
OPENAI_API_BASE=https://inference.example.com/v1
ENV

sudo chmod 0755 /etc/hermes
sudo chmod 0644 /etc/hermes/config.yaml /etc/hermes/.env
```

Changes take effect on the next Hermes start (a malformed managed file is logged
loudly and ignored — it never blocks startup, but the admin should check
`hermes doctor` to confirm the policy is being applied).

## Security model and limitations (v1)

- **Enforcement is filesystem permissions only.** If a user has write access to
  the managed directory (or runs Hermes as `root`), managed scope is advisory.
- **The managed `.env` is world-readable** (`0644`), so any local user can read
  secrets pushed through it. Use it for shared, non-sensitive values (an org API
  base URL, feature defaults) rather than high-sensitivity secrets.
- **The agent's own tools are not hard-blocked from a managed *env* value.** A
  managed environment variable is applied at startup, but nothing stops the
  agent from setting a different value inside its own subprocess shell. v1 is a
  management-convenience boundary against a normal user, not an un-escapable
  sandbox.

The following are intentionally **out of scope for v1** and may come later:

- A hard boundary that the agent itself cannot escape.
- A native managed location on macOS (configuration profiles).
- Drop-in fragment directories (`managed.d/`) for layered policy.
- Signed / integrity-checked managed files.
- Remote / device-management (MDM) delivery.
- Tighter (group-scoped) permissions for managed secrets.
