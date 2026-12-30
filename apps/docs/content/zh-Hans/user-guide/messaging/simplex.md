---
description: "SimpleX Chat 已从 Hermes 核心移出，改为 simplex Hermes Labs 插件"
---

# SimpleX Chat

:::warning[Hermes Labs 插件]
SimpleX Chat is now a Hermes Labs plugin: built by Nous Research, not supported, and likely not maintained going forward. Fixes from the community are welcome.

SimpleX Chat 现在是 Hermes Labs 插件：由 Nous Research 构建，不提供支持，今后很可能不再维护。欢迎社区提交修复。
:::

[SimpleX Chat](https://simplex.chat/) 是一款没有用户 ID 的私密去中心化通讯软件，Hermes 通过你自己的本地 `simplex-chat` 守护进程与其通信。它已不再是 Hermes 核心的一部分，现由 [NousResearch/hermes-labs-plugins](https://github.com/NousResearch/hermes-labs-plugins/tree/main/simplex) 中的 `simplex` 插件提供，完整的配置指南也在该插件中。

## 安装

```bash
hermes plugins install simplex
```

询问是否启用插件时请回答是（或加上 `--enable`）。插件按智能体安装；为其他智能体安装请使用 `hermes -p <profile> plugins install simplex`。

所有名称保持不变：`SIMPLEX_*` 环境变量（`SIMPLEX_WS_URL`、`SIMPLEX_ALLOWED_USERS`、`SIMPLEX_HOME_CHANNEL` 等）、`config.yaml` 中的 `platforms.simplex` 配置块、用于 cron 和 `hermes send` 的平台名称 `simplex`，以及 `hermes-simplex` 工具集。

:::info[从内置 SimpleX Chat 的版本升级]
`config.yaml` 来自迁移前的智能体无需任何操作。这类已在使用 SimpleX Chat 的智能体（`.env` 中有 `SIMPLEX_WS_URL`，或 `config.yaml` 中启用了 `platforms.simplex`）会在 `hermes update` 时，或该智能体首次启动时（遵循 `security.allow_lazy_installs`），自动从插件目录安装该插件。每个智能体只执行一次：安装失败会按退避策略重试；`hermes update` 总会重试。如果之后移除了插件（`hermes plugins remove simplex`），它将保持移除状态。

升级之后才配置 SimpleX Chat 的智能体不会自动安装任何内容：Hermes Labs 代码只在你要求时安装，agent 和网关会输出一行提示 `hermes plugins install simplex`。dashboard 和 Desktop 的频道页面不会在“可添加的平台”列表中提供 Hermes Labs 平台，但插件启用并加载后 SimpleX Chat 会出现在频道页面中。

“来自迁移前”指该智能体的 `config.yaml` 带有低于 66 的版本标记（`_config_version`），或升级到 66 时记录了 SimpleX Chat 的使用。只在 `.env` 中配置、没有带版本标记的 `config.yaml` 的智能体与新配置无法区分，因此只会收到安装命令的提示。
:::
