---
sidebar_position: 8
sidebar_label: "SMS (Twilio)"
title: "SMS (Twilio)"
description: "SMS (Twilio) moved out of Hermes core into the sms Hermes Labs plugin"
---

# SMS (Twilio)

:::warning[Hermes Labs plugin]
SMS (Twilio) is now a Hermes Labs plugin: built by Nous Research, not supported, and likely not maintained going forward. Fixes from the community are welcome.
:::

Hermes can answer text messages through your own [Twilio](https://www.twilio.com/) number: a signed inbound webhook, and replies through the Twilio REST API. It is no longer part of Hermes core. It ships as the `sms` plugin in [NousResearch/hermes-labs-plugins](https://github.com/NousResearch/hermes-labs-plugins/tree/main/sms), which carries the full setup guide.

## Install

```bash
hermes plugins install sms
```

Answer yes when it asks to enable the plugin (or add `--enable`). Plugins are installed per agent; use `hermes -p <profile> plugins install sms` for another agent.

Every name stays the same: the `TWILIO_*` and `SMS_*` environment variables (`TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_PHONE_NUMBER`, `SMS_WEBHOOK_URL`, `SMS_ALLOWED_USERS`, `SMS_HOME_CHANNEL`, ...), the `platforms.sms` block in `config.yaml`, the `sms` platform name for cron and `hermes send`, and the `hermes-sms` toolset. The optional [telephony skill](../../reference/skills-catalog.md) still shares the same `TWILIO_*` credentials and does not need the plugin.

:::info[Upgrading from a release that bundled SMS (Twilio)]
Nothing to do for an agent whose `config.yaml` is from before the move. Every such agent that was already using SMS (Twilio) (`TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN` and `TWILIO_PHONE_NUMBER` in its `.env`, or `platforms.sms` enabled in `config.yaml`) gets the plugin installed automatically from the catalog by `hermes update`, or the first time the agent runs (CLI or gateway start; this honours `security.allow_lazy_installs`). A failed attempt is retried with a backoff; `hermes update` always retries. This happens once per agent: if you later remove the plugin (`hermes plugins remove sms`), it stays removed.

An agent that sets SMS (Twilio) up after upgrading gets nothing installed: Hermes Labs code is installed only when you ask, so the agent and gateway print one line naming `hermes plugins install sms`. The dashboard and Desktop Channels pages do not offer Hermes Labs platforms in their list of platforms to add, but once the plugin is enabled and loaded SMS (Twilio) appears there and is configured like any other channel.

"From before the move" means the agent's `config.yaml` carries a schema stamp below 66 (`_config_version`), or recorded SMS (Twilio) use when it reached 66. An agent with SMS (Twilio) settings only in `.env` and no stamped `config.yaml` looks like a new setup. It gets the plugin when its gateway ran SMS (Twilio) before the upgrade, which the gateway's own record shows; without that record it is told the command instead, and `hermes plugins install sms` does it.

One exception: an agent that sets `plugins.isolation: host` loads catalog plugins in the plugin host, where platform adapters cannot run. The plugin installs, but SMS (Twilio) stays off there until that agent loads plugins in-process; the upgrade notice names the setting to change.
:::
