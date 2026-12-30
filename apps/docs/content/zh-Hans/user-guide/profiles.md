---
sidebar_position: 2
---

# 智能体：运行多个 Agent [#profiles运行多个-agent]

在同一台机器上运行多个独立的 Hermes agent——每个 agent 拥有各自的配置、API 密钥、记忆、会话、技能和 gateway 状态。

## 什么是智能体？ [#什么是-profile]

智能体是一个独立的 Hermes 主目录。每个智能体拥有自己的目录，其中包含各自的 `config.yaml`、`.env`、`SOUL.md`、记忆、会话、技能、cron 任务和状态数据库。智能体让你可以为不同用途运行独立的助手——编程助手、个人机器人、研究 agent——而不会混淆 Hermes 状态。

创建智能体后，它会自动成为独立的命令。创建名为 `coder` 的智能体，你立即就拥有了 `coder chat`、`coder setup`、`coder gateway start` 等命令。

### 智能体、运行中的 agent 与 bot [#profileagent-与-bot]

这几个术语描述的是 Hermes 的不同部分：

- **智能体** 是一个助手的配置和数据的持久化主目录。它在多次对话和重启之间保持同一份状态。智能体以前称为 profile，因此 CLI 仍用 **hermes profile** 管理它们。

- **运行中的 agent** 是使用该配置和状态运行中的 Hermes 助手进程。"Hermes Agent" 同时也是产品的名称。

- **花名册中的智能体** 是以具名条目出现在桌面应用和 Webapp [“智能体”面板](./bot-mode)花名册中的智能体，带有头像和一个持久的智能体对话。同一个智能体仍然可以从 CLI 访问。当“智能体”面板把它的花名册展示信息（标题、头像、分区、隐藏状态）写入该智能体的元数据并固定其规范智能体对话时，这个智能体就加入了花名册。一个只在 CLI、Docker 或 gateway 中使用、从未加入花名册的智能体不会出现在花名册中。

- **消息平台 bot** 是 Telegram、Discord、Slack 等平台上的一个账号，通过 gateway 连接到 Hermes。它的 [bot token](#不同的-bot-token) 标识的是那个平台账号。

- **子 agent（subagent）** 是由 [`delegate_task`](./features/delegation.md) 为某个任务派生出的子助手，拥有全新的对话。独立的对话不等于独立的智能体。

## 快速开始

```bash
hermes profile create coder       # 创建 profile + "coder" 命令别名
coder setup                       # 配置 API 密钥和模型
coder chat                        # 开始对话
```

就这些。`coder` 现在是拥有独立配置、记忆和状态的 Hermes 智能体。

## 创建智能体 [#创建-profile]

### 空白智能体 [#空白-profile]

```bash
hermes profile create mybot
```

创建一个预置了内置技能的全新智能体。运行 `mybot setup` 配置 API 密钥、模型和 gateway token。

如果你计划将此智能体用作 kanban（看板）工作节点（或希望 kanban 编排器将任务路由到它），在创建时传入 `--description "<角色>"` 以便编排器了解其能力：

```bash
hermes profile create researcher --description "Reads source code and external docs, writes findings."
```

你也可以稍后通过 `hermes profile describe` 设置或自动生成描述——完整路由模型请参阅 [Kanban 指南](./features/kanban#auto-vs-manual-orchestration)。

### 仅克隆配置（`--clone`）

```bash
hermes profile create work --clone
```

将当前智能体的 `config.yaml`、`.env`、`SOUL.md`、skills 以及精选记忆文件 `memories/MEMORY.md` 和 `memories/USER.md` 复制到新智能体——记忆与 `SOUL.md` 一样被视为 agent 身份的一部分。会话、`state.db`、cron 任务及其他内容均从空白开始。若也想要空白记忆，请不加 `--clone` 创建智能体，或在创建后删除这两个文件；文件不存在时 agent 不会回退读取其他智能体的记忆。编辑 `~/.hermes/profiles/work/.env` 可使用不同的 API 密钥，编辑 `~/.hermes/profiles/work/SOUL.md` 可设置不同的人格。

### 克隆全部内容（`--clone-all`）

```bash
hermes profile create backup --clone-all
```

复制**所有内容**——配置、API 密钥、人格、记忆、技能、插件。会排除每个智能体自己的历史数据（会话历史、`state.db`、`backups/`、`state-snapshots/`、`checkpoints/`），这些数据属于源智能体且可能达到数十 GB。**cron 任务也不会被克隆**：它们绑定在源智能体及其投递渠道上，继承了它们的克隆会让每个任务运行两次。新智能体从空的 `cron/` 开始。若要包含历史和 cron 任务的完整备份，请使用 `hermes profile export` 或 `hermes backup`。

:::note[OAuth 登录是共享的，而不是复制的]
Anthropic（Claude Pro/Max）、OpenAI Codex 和 xAI 的 OAuth 登录使用**一次性刷新令牌**——复制一份并不会得到第二个凭证，而是同一个凭证有了两个持有者，第一个刷新它的智能体会让其他所有副本失效。因此 `--clone-all`（以及仪表盘的凭证镜像）不会把这些 OAuth 条目复制到克隆中。新智能体继续从根目录的 `~/.hermes/auth.json` 读取登录，任何智能体中执行的令牌刷新都会写回根目录，所有智能体都保持登录状态。静态 API 密钥照常复制。若要让某个智能体拥有自己独立的 OAuth 登录，请在其中运行 `hermes -p <name> auth add <provider>`。该登录保存在这个智能体自己的 `auth.json` 中（即使根目录还没有该提供商的登录也是如此），此后该智能体使用它而不是根目录的登录；根目录的 `auth.json` 不会被修改。如果登录无法保存，命令会报错，而不会打印 `Added`。
:::

### 从指定智能体克隆 [#从指定-profile-克隆]

```bash
hermes profile create work --clone-from coder
```

`--clone-from <source>` 会直接选择源智能体，并隐含执行 config/skills/SOUL 克隆。若要完整复制该源智能体，请与 `--clone-all` 组合使用：

```bash
hermes profile create work-backup --clone-from coder --clone-all
```

:::tip[Honcho 记忆 + 智能体]
启用 Honcho 后，克隆操作会自动为新智能体创建专属 AI 对等体，同时共享同一用户工作区。每个智能体构建各自的观察记录和身份标识。详见 [Honcho——多智能体](./features/memory-providers.md#honcho)。
:::

## 使用智能体 [#使用-profile]

### 命令别名

每个智能体在 `~/.local/bin/<name>` 自动获得一个命令别名：

```bash
coder chat                    # 与 coder agent 对话
coder setup                   # 配置 coder 的设置
coder gateway start           # 启动 coder 的 gateway
coder doctor                  # 检查 coder 的健康状态
coder skills list             # 列出 coder 的技能
coder config set model.default anthropic/claude-sonnet-4
```

别名支持所有 hermes 子命令——底层实际上是 `hermes -p <name>`。

### `-p` 标志

你也可以通过任意命令显式指定智能体：

```bash
hermes -p coder chat
hermes --profile=coder doctor
hermes chat -p coder -q "hello"    # 可在任意位置使用
```

### 粘性默认值（`hermes profile use`）

```bash
hermes profile use coder
hermes chat                   # 现在指向 coder
hermes tools                  # 配置 coder 的工具
hermes profile use default    # 切换回默认
```

设置默认值后，普通 `hermes` 命令将指向该智能体。类似于 `kubectl config use-context`。

### 了解当前所在智能体 [#了解当前所在-profile]

CLI 始终显示当前活跃的智能体：

- **提示符**：显示 `coder ❯` 而非 `❯`
- **启动横幅**：启动时显示 `Profile: coder`
- **`hermes profile`**：显示当前智能体名称、路径、模型、gateway 状态

## 智能体 vs 工作区 vs 沙箱 [#profile-vs-工作区-vs-沙箱]

智能体常与工作区或沙箱混淆，但它们是不同的概念：

- **智能体** 为 Hermes 提供独立的状态目录：`config.yaml`、`.env`、`SOUL.md`、会话、记忆、日志、cron 任务和 gateway 状态。
- **工作区**或**工作目录**是终端命令的起始位置，由 `terminal.cwd` 单独控制。
- **沙箱**用于限制文件系统访问。智能体 **不**对 agent 进行沙箱隔离。

在默认的 `local` 终端后端，agent 仍拥有与你的用户账户相同的文件系统访问权限。智能体不会阻止其访问智能体目录之外的文件夹。

如果你希望智能体默认在特定项目文件夹中启动，请在该智能体的 `config.yaml` 中设置绝对路径的 `terminal.cwd`：

```yaml
terminal:
  backend: local
  cwd: /absolute/path/to/project
```

在 local 后端使用 `cwd: "."` 表示"Hermes 启动时所在的目录"，而非"智能体目录"。

另请注意：

- `SOUL.md` 可以引导模型，但不能强制限定工作区边界。
- `SOUL.md` 的更改在新会话中会生效。现有会话可能仍在使用旧的 prompt（提示词）状态。
- 询问模型"你在哪个目录？"并不是可靠的隔离测试。如果你需要工具有可预测的起始目录，请显式设置 `terminal.cwd`。

### 让文件工具不进入其他智能体的目录 [#file-tools-allow-cross-profile]

默认情况下，文件工具（`read_file`、`search_files`、`write_file`、`patch`）可以打开任何智能体的主目录：记忆、`SOUL.md`、`config.yaml`、会话数据库。只有凭据文件会被拒绝。如需对某个智能体（profile）关闭这一点，请在该智能体的 `config.yaml` 中设置：

```yaml
file_tools:
  allow_cross_profile: false   # 默认：true
```

该设置双向生效：该智能体的文件工具会拒绝其他智能体主目录内的所有路径；其他任何智能体的文件工具（包括 default 智能体，以及你自己的 Desktop、TUI、CLI 和 ACP 会话）也会拒绝该智能体主目录内的路径。链接和 `..` 写法会先被解析；在更大范围内搜索时，`search_files` 会略去另一个主目录中的结果。智能体自己的主目录以及所有 Hermes 主目录之外的文件夹不受影响。如果在 default 智能体上设置，所有命名智能体将无法访问 `~/.hermes`，default 智能体也无法访问它们的主目录。如果任一智能体的 `config.yaml` 无法读取，或该值不是 `true`（为空、是列表、或是不表示 true 的文本），访问会被拒绝。管理员托管配置中设置的值优先于两个智能体的设置。

命名智能体位于 default 智能体的主目录内（`~/.hermes/profiles/<name>`），因此 `~/.hermes` 下的其他所有内容都算作 default 智能体的。关闭该设置之前，请把多个智能体共用的文件（cron 任务写入的笔记文件夹、位于 `~/.hermes` 下的工作区）移到该目录之外。在 Docker 镜像中，默认工作区位于该主目录内。有些功能也会把位于另一个智能体主目录中的文件或文件夹交给某个智能体，文件工具同样会拒绝它们：

- Kanban 把看板、任务工作区和附件保存在 default 智能体的主目录中。请为 gateway 和所有 `hermes` 命令把 `HERMES_KANBAN_HOME` 设置为 `~/.hermes` 之外的文件夹。它会选用保存在该处的看板；现有看板不会被移动。
- 在 Desktop 中粘贴的大段内容可能以文件形式留在启动 Desktop 时所用的主目录中。
- 以另一个智能体身份运行的子智能体会从其父智能体的文件夹开始。请为父智能体设置一个位于所有 Hermes 主目录之外的工作文件夹。

`file_tools.allow_cross_profile` 仅限制这四个工具，并不隔离智能体：拥有终端或代码执行工具的 agent 仍可读取和修改其他智能体的文件，`@file:` 引用遵循其自身的规则。该设置也只涵盖本机的文件：在容器、SSH 或其他远程终端后端上，文件工具操作的是那台机器上的文件，该设置不适用，因此不要在那里挂载其他智能体的主目录。如需真正隔离，请使用单独的操作系统用户或容器（见 `SECURITY.md` §2.2）。

## 运行 gateway

每台机器只运行一个 gateway，由它服务所有智能体。请从默认智能体运行它；它会连接每个智能体各自的 bot token，并保持各智能体的会话、记忆和配置相互独立：

```bash
hermes gateway start          # 主机 gateway：同时服务 default、coder、assistant……
hermes gateway status
```

具名智能体不会拥有独立的 gateway：`coder gateway start` 或 `coder gateway install` 会被拒绝，并提示你改用主机 gateway。如果旧安装仍为每个智能体各运行一个 gateway，可用 `hermes gateway migrate --multiplex` 将它们合并为一个。详情及仍存在的例外见 [同时运行多个 gateway](./multi-profile-gateways.md#no-new-per-profile-gateways)。

### 不同的 bot token

每个智能体有各自的 `.env` 文件。在各文件中配置不同的 Telegram/Discord/Slack bot token：

```bash
# 编辑 coder 的 token
nano ~/.hermes/profiles/coder/.env

# 编辑 assistant 的 token
nano ~/.hermes/profiles/assistant/.env
```

### 安全性：token 锁

如果两个智能体意外使用了相同的 bot token，第二个 gateway 将被阻止并显示明确的错误信息，指出冲突的智能体。支持 Telegram、Discord、Slack、WhatsApp 和 Signal。

### 持久化服务

```bash
hermes gateway install        # 创建 hermes-gateway systemd/launchd 服务（Windows 上为计划任务）
```

这一个服务即服务所有智能体。单独的每智能体服务（`hermes-gateway-<name>`）仅适用于跨多个 UNIX 用户拆分的部署，或位于 `profiles/` 之外的 `HERMES_HOME`，并且需要 `--force`：`hermes -p coder gateway install --force`。

:::note[在官方 Docker 镜像中]
各智能体的 gateway 由 [s6-overlay](https://github.com/just-containers/s6-overlay)（容器中的 PID 1）监管，因此 `hermes profile create <name>` 会自动在 `/run/hermes-service/gateway-<name>/` 注册 s6 服务槽。`hermes -p <name> gateway start/stop/restart` 会调度到 `s6-svc` 而非直接启动裸进程——崩溃后自动重启，`docker restart` 会保留之前运行的 gateway 集合。详见 [各智能体 gateway 监管](./docker.md#per-profile-gateway-supervision)。
:::

## 配置智能体 [#配置-profile]

每个智能体拥有各自的：

- **`config.yaml`** — 模型、提供商、工具集及所有设置
- **`.env`** — API 密钥、bot token
- **`SOUL.md`** — 人格与指令

```bash
coder config set model.default anthropic/claude-sonnet-4
echo "You are a focused coding assistant." > ~/.hermes/profiles/coder/SOUL.md
```

如果你希望此智能体默认在特定项目中工作，还需设置其 `terminal.cwd`：

```bash
coder config set terminal.cwd /absolute/path/to/project
```

## 更新

`hermes update` 拉取一次代码（共享），并自动将新的内置技能同步到**所有** 智能体：

```bash
hermes update
# → Code updated (12 commits)
# → Skills synced: default (up to date), coder (+2 new), assistant (+2 new)
```

用户修改过的技能不会被覆盖。

## 管理智能体 [#管理-profile]

```bash
hermes profile list           # 显示所有 profile 及其状态
hermes profile show coder     # 显示某个 profile 的详细信息
hermes profile rename coder dev-bot   # 重命名（更新别名；移除旧名称的网关服务）
hermes profile export coder   # 导出到 ~/.hermes/profile-exports/coder-<timestamp>.tar.gz
hermes profile import coder.tar.gz   # 从归档文件导入
```

## 删除智能体 [#删除-profile]

```bash
hermes profile delete coder
```

此操作将停止 gateway、移除 systemd/launchd 服务、移除命令别名并删除所有智能体数据。系统会要求你输入智能体名称以确认。

使用 `--yes` 跳过确认：`hermes profile delete coder --yes`

:::note
你无法删除默认智能体（`~/.hermes`）。如需删除所有内容，请使用 `hermes uninstall`。
:::

## Tab 补全

```bash
# Bash
eval "$(hermes completion bash)"

# Zsh
eval "$(hermes completion zsh)"
```

将该行添加到 `~/.bashrc` 或 `~/.zshrc` 以启用持久补全。支持补全 `-p` 后的智能体名称、智能体子命令及顶级命令。

## 工作原理

智能体使用 `HERMES_HOME` 环境变量。运行 `coder chat` 时，包装脚本在启动 hermes 前将 `HERMES_HOME` 设置为 `~/.hermes/profiles/coder`。由于代码库中 119+ 个文件通过 `get_hermes_home()` 解析路径，Hermes 状态会自动限定在智能体目录范围内——包括配置、会话、记忆、技能、状态数据库、gateway PID、日志和 cron 任务。

这与终端工作目录是分开的。工具执行从 `terminal.cwd` 开始（或在 local 后端使用 `cwd: "."` 时从启动目录开始），而非自动从 `HERMES_HOME` 开始。

默认智能体就是 `~/.hermes` 本身。无需迁移——现有安装的工作方式完全不变。

## 将智能体作为发行版共享 [#将-profile-作为发行版共享]

你在一台机器上构建的智能体可以打包为 **git 仓库**，并通过一条命令安装到另一台机器——你自己的工作站、团队成员的笔记本，或社区用户的环境。共享包包含 SOUL、配置、技能、cron 任务和 MCP 连接。凭据、记忆和会话保持各机器独立。

```bash
# 从 git 仓库安装完整 agent
hermes profile install github.com/you/research-bot --alias

# 当作者发布新版本时更新（保留你的记忆和 .env）
hermes profile update research-bot
```

完整指南请参阅 **[智能体发行版：共享完整 Agent](./profile-distributions.md)**——包括编写、发布、更新语义、安全模型和使用场景。