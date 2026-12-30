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

On native Windows, Hermes does not probe a default directory. There `/etc/hermes`
is rooted but has no drive, so it would resolve to `\etc\hermes` on the current
drive (for example `C:\etc\hermes`), a folder that a standard account can
ordinarily create under the usual root-folder permissions. Set
`HERMES_MANAGED_DIR` to an absolute path in the environment of the
administrator-controlled launcher or service that starts Hermes, pointing at a
folder where only administrators can create, change or replace the folder, its
files and its parent folders. Check that folder's permissions instead of relying
on inherited defaults: on a typical install, folders created under
`C:\ProgramData` inherit an entry that lets standard users add files.
A deployment that relied on `C:\etc\hermes` being read implicitly should move its
files to such a folder, or restrict the existing folder's permissions first, and
then set the variable; an explicit `HERMES_MANAGED_DIR` is read as before,
whichever folder it names. A machine-wide environment variable alone does not
pin the value for interactive sessions, because a per-user variable of the same
name takes precedence when Windows builds that user's environment.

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

## Restricting MCP servers

An administrator can name the MCP servers that may run. Unlike the other managed
keys, `mcp.allowed_servers` is read from the managed `config.yaml` only: the same
key in a user's own `config.yaml` neither restricts nor widens anything.

```yaml
# /etc/hermes/config.yaml
mcp:
  allowed_servers: [github, internal-docs]
```

With the list set, Hermes does not start, test or sign in to a server whose name is
not on it. That covers servers in a user's `mcp_servers` and servers an enabled
plugin provides. `hermes mcp add`, the Webapp and the TUI refuse to add one and name
the managed file. An entry a user wrote earlier stays in their `config.yaml` and is
skipped, with one line in the log.

Servers an editor attaches to its own session (ACP) run under a generated
per-session name (`editor_<name>_<tag>`), not the name the editor shows. Listing
the editor's name does not match them, so with a list set they are left out and
the session runs without them. A session that already had such servers drops them
at the first turn that would have to start them again.

An empty list (`[]`) allows no server, and so does a value that is neither a list
nor empty, such as a single name. Without the key, or with the key left without a
value, nothing changes. A running Hermes keeps the list it last read if the managed
file later disappears, is emptied or stops parsing; like every managed change, a
new list fully applies on the next start. Until then a server that is already
connected and no longer listed stays connected, but Hermes does not start it again
once that connection ends.

The list checks **names only**. A user can still define a server under an allowed
name, so pin the definition next to the list when what the name runs matters:

```yaml
mcp:
  allowed_servers: [github]
mcp_servers:
  github:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-github"]
```

Merging is leaf-level here too: keys you do not pin (`env`, `headers`, `tools`)
stay the user's.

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
- **A remote config backend does not read the managed `config.yaml`.** A user's
  own `~/.hermes/.env` can select it (`HERMES_CONFIG_BACKEND=remote`, see
  [Remote config](./remote-config.md)). To keep a file deployment on the managed
  `config.yaml`, pin `HERMES_CONFIG_BACKEND=file` in the managed `.env`, which
  wins over the user's, also when `/reload`, `hermes send` or a running gateway
  reads the user's file again.
- **The agent's own tools are not hard-blocked from a managed *env* value.** A
  managed environment variable is applied at startup, but nothing stops the
  agent from setting a different value inside its own subprocess shell. v1 is a
  management-convenience boundary against a normal user, not an un-escapable
  sandbox.
- **Variables the managed config names as credentials stay out of the agent's
  commands.** A variable that the managed `config.yaml` uses as a credential
  (`key_env`, a field such as `api_key: ${VAR}`, a remote MCP server header) is
  not inherited by terminal commands or stdio MCP servers in any profile, the
  same as one named by a profile's own `config.yaml`. A stdio MCP server still
  gets a variable its own `env:` block names.

The following are intentionally **out of scope for v1** and may come later:

- A hard boundary that the agent itself cannot escape.
- Native managed locations on macOS and Windows (v1 is Linux/POSIX-first).
- Drop-in fragment directories (`managed.d/`) for layered policy.
- Signed / integrity-checked managed files.
- Remote / device-management (MDM) delivery.
- Tighter (group-scoped) permissions for managed secrets.
