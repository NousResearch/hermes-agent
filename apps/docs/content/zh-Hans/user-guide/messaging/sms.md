---
sidebar_position: 8
sidebar_label: "SMS (Twilio)"
title: "SMS (Twilio)"
description: "SMS (Twilio) 已从 Hermes 核心移出，改为 sms Hermes Labs 插件"
---

# SMS (Twilio)

:::warning[Hermes Labs 插件]
SMS (Twilio) is now a Hermes Labs plugin: built by Nous Research, not supported, and likely not maintained going forward. Fixes from the community are welcome.

SMS (Twilio) 现在是 Hermes Labs 插件：由 Nous Research 构建，不提供支持，今后很可能不再维护。欢迎社区提交修复。
:::

Hermes 可以通过你自己的 [Twilio](https://www.twilio.com/) 号码收发短信：入站使用带签名验证的 webhook，回复通过 Twilio REST API 发送。它已不再是 Hermes 核心的一部分，现由 [NousResearch/hermes-labs-plugins](https://github.com/NousResearch/hermes-labs-plugins/tree/main/sms) 中的 `sms` 插件提供，完整的配置指南也在该插件中。

## 安装

```bash
hermes plugins install sms
```

询问是否启用插件时请回答是（或加上 `--enable`）。插件按智能体安装；为其他智能体安装请使用 `hermes -p <profile> plugins install sms`。

所有名称保持不变：`TWILIO_*` 和 `SMS_*` 环境变量（`TWILIO_ACCOUNT_SID`、`TWILIO_AUTH_TOKEN`、`TWILIO_PHONE_NUMBER`、`SMS_WEBHOOK_URL`、`SMS_ALLOWED_USERS`、`SMS_HOME_CHANNEL` 等）、`config.yaml` 中的 `platforms.sms` 配置块、用于 cron 和 `hermes send` 的平台名称 `sms`，以及 `hermes-sms` 工具集。

:::info[从内置 SMS (Twilio) 的版本升级]
`config.yaml` 来自迁移前的智能体无需任何操作。这类已在使用 SMS (Twilio) 的智能体（`.env` 中有 `TWILIO_ACCOUNT_SID`、`TWILIO_AUTH_TOKEN` 和 `TWILIO_PHONE_NUMBER`，或 `config.yaml` 中启用了 `platforms.sms`）会在 `hermes update` 时，或该智能体首次启动时（遵循 `security.allow_lazy_installs`），自动从插件目录安装该插件。每个智能体只执行一次：安装失败会按退避策略重试；`hermes update` 总会重试。如果之后移除了插件（`hermes plugins remove sms`），它将保持移除状态。

升级之后才配置 SMS (Twilio) 的智能体不会自动安装任何内容：Hermes Labs 代码只在你要求时安装，agent 和网关会输出一行提示 `hermes plugins install sms`。dashboard 和 Desktop 的频道页面不会在“可添加的平台”列表中提供 Hermes Labs 平台，但插件启用并加载后 SMS (Twilio) 会出现在频道页面中。

“来自迁移前”指该智能体的 `config.yaml` 带有低于 66 的版本标记（`_config_version`），或升级到 66 时记录了 SMS (Twilio) 的使用。只在 `.env` 中配置、没有带版本标记的 `config.yaml` 的智能体与新配置无法区分，因此只会收到安装命令的提示。
:::
