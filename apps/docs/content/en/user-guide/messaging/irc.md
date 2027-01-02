---
description: "IRC moved out of Hermes core into the irc Hermes Labs plugin"
---

# IRC

:::warning[Hermes Labs plugin]
IRC is now a Hermes Labs plugin: built by Nous Research, not supported, and likely not maintained going forward. Fixes from the community are welcome.
:::

Hermes connects to an IRC server and relays messages between channels (or private messages) and the agent. It is no longer part of Hermes core. It ships as the `irc` plugin in [NousResearch/hermes-labs-plugins](https://github.com/NousResearch/hermes-labs-plugins/tree/main/irc), which carries the full setup guide. Use your own IRC server or a network that permits AI clients; [Libera.Chat does not](https://libera.chat/news/bot-policy-update).

## Install

```bash
hermes plugins install irc
```

Answer yes when it asks to enable the plugin (or add `--enable`). Plugins are installed per agent; use `hermes -p <profile> plugins install irc` for another agent.

Every name stays the same: the `IRC_*` environment variables (`IRC_SERVER`, `IRC_CHANNEL`, `IRC_ALLOWED_USERS`, `IRC_HOME_CHANNEL`, ...), the `platforms.irc` block in `config.yaml`, the `irc` platform name for cron and `hermes send`, and the `hermes-irc` toolset.

:::info[Upgrading from a release that bundled IRC]
Nothing to do for an agent whose `config.yaml` is from before the move. Every such agent that was already using IRC (`IRC_SERVER` and `IRC_CHANNEL` in its `.env`, or `platforms.irc` enabled in `config.yaml`) gets the plugin installed automatically from the catalog by `hermes update`, or the first time the agent runs (CLI or gateway start; this honours `security.allow_lazy_installs`). A failed attempt is retried with a backoff; `hermes update` always retries. This happens once per agent: if you later remove the plugin (`hermes plugins remove irc`), it stays removed.

An agent that sets IRC up after upgrading gets nothing installed: Hermes Labs code is installed only when you ask, so the agent and gateway print one line naming `hermes plugins install irc`. The dashboard and Desktop Channels pages do not offer Hermes Labs platforms in their list of platforms to add, but once the plugin is enabled and loaded IRC appears there and is configured like any other channel.

"From before the move" means the agent's `config.yaml` carries a schema stamp below 68 (`_config_version`), or recorded IRC use when it reached 68. An agent with IRC settings only in `.env` and no stamped `config.yaml` looks like a new setup. It gets the plugin when its gateway ran IRC before the upgrade, which the gateway's own record shows; without that record it is told the command instead, and `hermes plugins install irc` does it.

One exception: an agent that sets `plugins.isolation: host` loads catalog plugins in the plugin host, where platform adapters cannot run. The plugin installs, but IRC stays off there until that agent loads plugins in-process; the upgrade notice names the setting to change.
:::

## Access control

By default, only nicks listed in `allowed_users` (or `IRC_ALLOWED_USERS`) may talk to the bot. Leave the list empty **and** set `IRC_ALLOW_ALL_USERS=true` to let anyone in the channel chat with Hermes — useful for testing, but not recommended on public networks since IRC nicks are not authenticated unless the network enforces NickServ.

The same applies to the lists. `allowed_users` and [`approvals.approvers`](../security.md#who-can-answer-an-approval-in-a-shared-chat-approvalsapprovers) compare the sender's nick and nothing else: not the user, the host or a services account. A listed nick identifies a person only on a network that enforces nick registration. On a network that does not, anyone can use a listed nick while its owner is offline, and Hermes treats them as that person. There, limit who can connect to the server, for example with a server password; an invite-only channel is not enough, because the bot also answers private messages.

The admin lists `allow_admin_from` (private messages) and `group_allow_admin_from` (channels) have the same limit, and more depends on them: a sender with a listed admin nick can run every [slash command](../../reference/slash-commands.md#permissions-and-adminuser-split) and answer approvals, even when `approvals.approvers` is narrowed. Write nicks in the admin lists and in `approvals.approvers` with the exact capitalization the person uses; unlike `allowed_users`, these lists are case-sensitive.
