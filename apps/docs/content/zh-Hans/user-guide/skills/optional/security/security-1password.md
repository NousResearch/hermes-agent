---
title: "1Password — 设置并使用 1Password CLI (op)"
sidebar_label: "1Password"
description: "设置并使用 1Password CLI (op)"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# 1Password

设置并使用 1Password CLI (op)。适用于安装 CLI、启用桌面应用集成、登录，以及为命令读取/注入密钥的场景。

## Skill 元数据

| | |
|---|---|
| 来源 | 可选 — 通过 `hermes skills install official/security/1password` 安装 |
| 路径 | `optional-skills/security/1password` |
| 版本 | `1.2.0` |
| 作者 | arceus77-7，由 Hermes Agent 增强 |
| 许可证 | MIT |
| 平台 | linux, macos, windows |
| 标签 | `security`, `secrets`, `1password`, `op`, `cli` |

## 参考：完整 SKILL.md

:::info
以下是 Hermes 在触发此 skill 时加载的完整 skill 定义。这是 skill 激活时 agent 所看到的指令内容。
:::

# 1Password CLI

当用户希望通过 1Password 管理密钥，而非使用明文环境变量或文件时，使用此 skill。

## 前置要求

- 1Password 账户
- 已安装 1Password CLI（`op`）
- 在 Hermes 终端中使用 `op`：桌面应用集成（在应用中授权访问）
- `tmux` 可用，用于在 Hermes 终端调用期间保持稳定的已认证会话

模型运行的命令（终端、`execute_code`、MCP 服务器）不会继承 1Password 凭据：不继承
`OP_SERVICE_ACCOUNT_TOKEN`，不继承 Connect 设置（`OP_CONNECT_HOST`、`OP_CONNECT_TOKEN`），也不继承
`op signin` 的会话变量（`OP_SESSION`、`OP_SESSION_<account>`），即使它们位于 `.env`、Hermes 启动时的环境
或 `terminal.env_passthrough` 中。令牌或会话可读取其账户被授予的全部内容。Hermes 自身的 1Password 查询（为其提供商密钥解析
`op://` 引用，`hermes secrets onepassword setup`）仍会使用它们；如需自己用它们运行 `op`，请在你自己的 shell 中进行。

## 使用场景

- 安装或配置 1Password CLI
- 使用 `op signin` 登录
- 读取形如 `op://Vault/Item/field` 的密钥引用
- 使用 `op inject` 将密钥注入配置/模板
- 通过 `op run` 以密钥环境变量运行命令

## 认证方式

### 桌面应用集成（Hermes 终端）

1. 在 1Password 桌面应用中启用：设置 → 开发者 → 与 1Password CLI 集成
2. 确保应用已解锁
3. 运行 `op signin` 并在应用中批准提示；授权过期后会再次询问

### 服务账户（Hermes 自身的密钥解析，或你自己的 shell）

`${HERMES_HOME:-~/.hermes}/.env` 中的服务账户令牌让 Hermes 在启动时为其提供商密钥解析 `op://` 引用
（`hermes secrets onepassword setup`）。它会从 agent 启动的进程中移除，因此通过 Hermes 终端运行的 `op`
看不到它。如需直接用该令牌运行 `op`，请在 Hermes 之外你自己的 shell 中执行：

```bash
export OP_SERVICE_ACCOUNT_TOKEN="your-token-here"
op whoami  # verify — should show Type: SERVICE_ACCOUNT
```

### Connect 服务器（自托管；你自己的 shell）

与服务账户令牌一样，Connect 设置不会传给 Hermes 终端。请在 Hermes 之外你自己的 shell 中设置：

```bash
export OP_CONNECT_HOST="http://localhost:8080"
export OP_CONNECT_TOKEN="your-connect-token"
```

## 设置步骤

1. 安装 CLI：

```bash
# macOS
brew install 1password-cli

# Linux (official package/install docs)
# See references/get-started.md for distro-specific links.

# Windows (winget)
winget install AgileBits.1Password.CLI
```

2. 验证：

```bash
op --version
```

3. 选择上述认证方式之一并进行配置。

## Hermes 执行模式（桌面应用流程）

Hermes 终端命令默认为非交互式，且在多次调用之间可能丢失认证上下文。
若要在桌面应用集成下可靠使用 `op`，请在专用 tmux 会话中执行登录和密钥操作。

注意：Hermes 启动前 `op signin` 产生的会话变量、服务账户令牌和 Connect 设置在这里都不可用（见前置要求）。请在 tmux 会话中登录。

```bash
SOCKET_DIR="${TMPDIR:-/tmp}/hermes-tmux-sockets"
mkdir -p "$SOCKET_DIR"
SOCKET="$SOCKET_DIR/hermes-op.sock"
SESSION="op-auth-$(date +%Y%m%d-%H%M%S)"

tmux -S "$SOCKET" new -d -s "$SESSION" -n shell

# Sign in (approve in desktop app when prompted)
tmux -S "$SOCKET" send-keys -t "$SESSION":0.0 -- "eval \"\$(op signin --account my.1password.com)\"" Enter

# Verify auth
tmux -S "$SOCKET" send-keys -t "$SESSION":0.0 -- "op whoami" Enter

# Example read
tmux -S "$SOCKET" send-keys -t "$SESSION":0.0 -- "op read 'op://Private/Npmjs/one-time password?attribute=otp'" Enter

# Capture output when needed
tmux -S "$SOCKET" capture-pane -p -J -t "$SESSION":0.0 -S -200

# Cleanup
tmux -S "$SOCKET" kill-session -t "$SESSION"
```

## 常用操作

### 读取密钥

```bash
op read "op://app-prod/db/password"
```

### 获取 OTP

```bash
op read "op://app-prod/npm/one-time password?attribute=otp"
```

### 注入模板

```bash
echo "db_password: {{ op://app-prod/db/password }}" | op inject
```

### 以密钥环境变量运行命令

```bash
export DB_PASSWORD="op://app-prod/db/password"
op run -- sh -c '[ -n "$DB_PASSWORD" ] && echo "DB_PASSWORD is set" || echo "DB_PASSWORD missing"'
```

## 使用限制

- 除非用户明确请求该值，否则不得将原始密钥打印给用户。
- 优先使用 `op run` / `op inject`，而非将密钥写入文件。
- 若命令报错"account is not signed in"，请在同一 tmux 会话中重新运行 `op signin`。
- 若桌面应用集成不可用（无头环境/CI），则无法在 Hermes 终端中运行 `op`：请在用户自己的 shell 中运行（服务账户或 Connect），或让 Hermes 自行解析 `op://` 引用。

## CI / 无头环境说明

在 Hermes 之外非交互式使用时，请通过 `OP_SERVICE_ACCOUNT_TOKEN` 或 Connect 服务器进行认证，避免使用交互式 `op signin`。
服务账户需要 CLI v2.18.0+。两者都不会传到 Hermes 终端。

## 参考资料

- `references/get-started.md`
- `references/cli-examples.md`
- https://developer.1password.com/docs/cli/
- https://developer.1password.com/docs/service-accounts/