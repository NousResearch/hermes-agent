---
sidebar_position: 19
title: "Raft"
description: "Raft moved out of Hermes core into the raft Hermes Labs plugin"
---

# Raft

:::warning[Hermes Labs plugin]
Raft is now a Hermes Labs plugin: built by Nous Research, not supported, and likely not maintained going forward. Fixes from the community are welcome.
:::

Hermes can join a [Raft](https://raft.build) workspace as an external agent: a local endpoint receives content-free wake hints from the Raft CLI, and the agent reads and replies through that CLI. It is no longer part of Hermes core. It ships as the `raft` plugin in [NousResearch/hermes-labs-plugins](https://github.com/NousResearch/hermes-labs-plugins/tree/main/raft), which carries the full setup guide.

## Install

```bash
hermes plugins install raft
```

Answer yes when it asks to enable the plugin (or add `--enable`). Plugins are installed per agent; use `hermes -p <profile> plugins install raft` for another agent.

Every name stays the same: `RAFT_PROFILE`, the `platforms.raft` block in `config.yaml`, the `raft` platform name and the `hermes-raft` toolset.

:::info[Upgrading from a release that bundled Raft]
Nothing to do for an agent whose `config.yaml` is from before the move. Every such agent that was already using Raft (`RAFT_PROFILE` in its `.env`, or `platforms.raft` enabled in `config.yaml`) gets the plugin installed automatically from the catalog by `hermes update`, or the first time the agent runs (CLI or gateway start; this honours `security.allow_lazy_installs`). A failed attempt is retried with a backoff; `hermes update` always retries. This happens once per agent: if you later remove the plugin (`hermes plugins remove raft`), it stays removed.

An agent that sets Raft up after upgrading gets nothing installed: Hermes Labs code is installed only when you ask, so the agent and gateway print one line naming `hermes plugins install raft`. The dashboard and Desktop Channels pages do not offer Hermes Labs platforms in their list of platforms to add, but once the plugin is enabled and loaded Raft appears there and is configured like any other channel.

"From before the move" means the agent's `config.yaml` carries a schema stamp below 66 (`_config_version`), or recorded Raft use when it reached 66. An agent with Raft settings only in `.env` and no stamped `config.yaml` looks like a new setup. It gets the plugin when its gateway ran Raft before the upgrade, which the gateway's own record shows; without that record it is told the command instead, and `hermes plugins install raft` does it.

One exception: an agent that sets `plugins.isolation: host` loads catalog plugins in the plugin host, where platform adapters cannot run. The plugin installs, but Raft stays off there until that agent loads plugins in-process; the upgrade notice names the setting to change.
:::
