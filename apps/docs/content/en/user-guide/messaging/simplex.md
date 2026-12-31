---
description: "SimpleX Chat moved out of Hermes core into the simplex Hermes Labs plugin"
---

# SimpleX Chat

:::warning[Hermes Labs plugin]
SimpleX Chat is now a Hermes Labs plugin: built by Nous Research, not supported, and likely not maintained going forward. Fixes from the community are welcome.
:::

[SimpleX Chat](https://simplex.chat/) is a private, decentralised messenger with no user IDs. Hermes talks to it through your own local `simplex-chat` daemon. It is no longer part of Hermes core. It ships as the `simplex` plugin in [NousResearch/hermes-labs-plugins](https://github.com/NousResearch/hermes-labs-plugins/tree/main/simplex), which carries the full setup guide.

## Install

```bash
hermes plugins install simplex
```

Answer yes when it asks to enable the plugin (or add `--enable`). Plugins are installed per agent; use `hermes -p <profile> plugins install simplex` for another agent.

Every name stays the same: the `SIMPLEX_*` environment variables (`SIMPLEX_WS_URL`, `SIMPLEX_ALLOWED_USERS`, `SIMPLEX_HOME_CHANNEL`, ...), the `platforms.simplex` block in `config.yaml`, the `simplex` platform name for cron and `hermes send`, and the `hermes-simplex` toolset.

:::info[Upgrading from a release that bundled SimpleX Chat]
Nothing to do for an agent whose `config.yaml` is from before the move. Every such agent that was already using SimpleX Chat (`SIMPLEX_WS_URL` in its `.env`, or `platforms.simplex` enabled in `config.yaml`) gets the plugin installed automatically from the catalog by `hermes update`, or the first time the agent runs (CLI or gateway start; this honours `security.allow_lazy_installs`). A failed attempt is retried with a backoff; `hermes update` always retries. This happens once per agent: if you later remove the plugin (`hermes plugins remove simplex`), it stays removed.

An agent that sets SimpleX Chat up after upgrading gets nothing installed: Hermes Labs code is installed only when you ask, so the agent and gateway print one line naming `hermes plugins install simplex`. The dashboard and Desktop Channels pages do not offer Hermes Labs platforms in their list of platforms to add, but once the plugin is enabled and loaded SimpleX Chat appears there and is configured like any other channel.

"From before the move" means the agent's `config.yaml` carries a schema stamp below 66 (`_config_version`), or recorded SimpleX Chat use when it reached 66. An agent with SimpleX Chat settings only in `.env` and no stamped `config.yaml` looks like a new setup. It gets the plugin when its gateway ran SimpleX Chat before the upgrade, which the gateway's own record shows; without that record it is told the command instead, and `hermes plugins install simplex` does it.

One exception: an agent that sets `plugins.isolation: host` loads catalog plugins in the plugin host, where platform adapters cannot run. The plugin installs, but SimpleX Chat stays off there until that agent loads plugins in-process; the upgrade notice names the setting to change.
:::
