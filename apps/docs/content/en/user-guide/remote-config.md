---
sidebar_position: 4
title: "Remote Config"
description: "Serve each agent's config from the config plane instead of config.yaml"
---

# Remote Config

**Remote config mode** replaces `config.yaml` with the config plane: each
agent's config is the document the plane resolves for this Hermes instance
and that agent. The plane layers it from global, tenant, group, owner, and
instance settings, with the agent's own settings last. Administrators can lock
keys at an upper level, and the agent cannot change a locked key.

Remote config is for fleet deployments, for example Hermes Cloud. A single
machine with one user should keep `config.yaml`.

## Turning it on

Set the following in the environment, in `~/.hermes/.env`, or in the managed
`/etc/hermes/.env` (which wins over the other two). A value in `config.yaml`
cannot select the backend, because the backend is what serves config.

| Variable | Meaning |
|---|---|
| `HERMES_CONFIG_BACKEND=remote` | Use the config plane instead of `config.yaml` (default `file`). |
| `HERMES_CONFIG_INSTANCE_ID` | This agent's id in the plane. Hermes Cloud sets it; on-prem the operator sets it when registering the agent. Required. |
| `HERMES_CONFIG_REMOTE_URL` | The plane's base URL (default `https://config-config.nousresearch.com`). |

The agent authenticates as itself:

- **Hermes Cloud**: the Nous access token in the agent's `auth.json`.
- **On-prem**: an OAuth2 client-credentials token from your identity provider,
  configured in `.env` with `GATEWAY_RELAY_IDP_TOKEN_URL`,
  `GATEWAY_RELAY_IDP_CLIENT_ID`, `GATEWAY_RELAY_IDP_CLIENT_SECRET`, and
  optionally `GATEWAY_RELAY_IDP_SCOPE`.

These values, and the `HERMES_CONFIG_*` variables above, must come from
`auth.json`, a `.env` file (the agent's, the project `.env` a Hermes command
loads, or the managed one), or the process environment. If a `secrets:` source
(1Password, Bitwarden, a command) supplies any of them, Hermes refuses to
start. The same holds for `HERMES_PORTAL_BASE_URL`, `NOUS_PORTAL_BASE_URL` and
`HERMES_SHARED_AUTH_DIR` (they decide where the Cloud token is read and sent).
A multi-agent process (gateway, dashboard) that serves an agent whose
`secrets:` source supplies one of these names refuses to serve that agent. A
top-level line with one of these names in the served config is ignored.

A Hermes process started for another agent (a `hermes -p <name>` worker, a
agent's cron job or chat child) keeps the `HERMES_CONFIG_*` deployment of the
process that started it, so it reads that agent's config from the plane too.
It does not inherit the plane credential: on-prem, put the
`GATEWAY_RELAY_IDP_*` values where every agent reads them (the managed
`/etc/hermes/.env`) or in each agent's `.env`. Without one, the process
exits with an error rather than read a local file.

## What changes

- **Startup fetches config and fails closed.** Every Hermes process (gateway,
  dashboard, CLI, terminal children) fetches its agent's config when it
  loads `.env`. If the plane cannot be reached after about 30 seconds of
  retries, or refuses the agent, the process exits with an error. It never
  falls back to a local file or to defaults.
- **No local config file.** `config.yaml` is neither read nor written, and
  there is no local cache. A running process keeps the config it last fetched
  in memory. If the plane becomes unreachable while Hermes runs, the process
  keeps its in-memory config and retries on the next poll.
- **Changes arrive by polling.** Each process checks for changes every 5
  minutes. A change made in the plane reaches a running agent within one
  interval.
- **Writes go to the agent's own level.** `hermes config set`, `/model`,
  the dashboard, and every other config writer send only the keys that changed,
  guarded against concurrent edits. If another process changed the agent's config
  meanwhile, Hermes re-reads it and applies only its own change on top, never
  undoing the other one. Removing a key removes it from the agent level only:
  if an upper level also sets it, that value still applies, and Hermes warns
  you.
- **Locked keys are refused.** `hermes config set` (and any setting changed
  in the TUI or desktop app, including the prompt, reasoning display and
  details-mode settings) on a locked key reports which level locks it and
  changes nothing. When a whole document is saved, locked keys are left
  out, and Hermes prints a note listing them.
- **Secrets stay out of the plane.** A secret-shaped key such as `api_key`
  accepts only a `${VAR}` reference, never the secret itself. Put the value in
  `.env` or a secret source and set the reference:

  ```bash
  hermes config set model.api_key '${OPENROUTER_API_KEY}'
  ```

- **`secrets:` comes from the plane** like any other key, so administrators can
  manage and lock secret-source settings centrally.
- **Schema migrations run in memory.** A document written by an older Hermes is
  migrated when it is read, and the result is not written back. A later write
  from a newer Hermes keeps the agent's stored schema version unless that
  data is already current, so every later reader still migrates it. These
  in-memory migrations change only the config document: steps that also
  tidy local files (removing a retired section from `SOUL.md`, clearing old
  values from `.env`) do not run in remote mode. For the
  same reason, setting a value that one of those migrations rewrites (for
  example `compression.threshold_tokens: 256000`, an old default, on an agent
  stored at an older schema) is refused with a message naming the key: it would
  be saved and then never read back.
- **Unknown keys** in the fetched document are ignored with a warning, for
  example a key added by a newer Hermes.

## Managed scope

`/etc/hermes/config.yaml` (see [Managed Scope](./managed-scope.md)) is
**ignored** in remote mode: config and locks come only from the plane. Hermes
warns at startup, and `hermes doctor` flags the file. The managed
`/etc/hermes/.env` still applies.

## Commands that work on the config file

These commands copy or edit `config.yaml` and are refused in remote mode:

- `hermes config edit` (use `hermes config set` instead)
- agent clone, agent rename (the plane keeps an agent's settings under its
  name), and agent distribution install
- `hermes backup`, `hermes import`, and snapshot restore
- starting the gateway module directly with a config file
  (`python -m gateway.run --config <file>`)
- `hermes migrate xai --apply`

`hermes doctor` reports the backend instead of the file: the plane URL, the
agent, the agent level's version, the number of locks, and when the config
was last fetched.
