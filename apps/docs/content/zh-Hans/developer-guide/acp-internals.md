---
sidebar_position: 2
title: "ACP 内部机制"
description: "ACP 适配器的工作原理：生命周期、会话、事件桥接、审批流程与工具渲染"
---

# ACP 内部机制

`hermes acp` 是一个异步 JSON-RPC stdio 服务器，向编辑器展示当前 profile 的 gateway 守护进程中的会话。agent、工具和 MCP 服务器都在守护进程中运行；ACP 进程从不创建 `AIAgent`。

关键实现文件：

- `acp_adapter/entry.py`
- `acp_adapter/gateway_server.py`
- `acp_adapter/gateway_reply.py`
- `acp_adapter/gateway_commands.py`
- `acp_adapter/gateway_session_meta.py`
- `acp_adapter/catalog.py`
- `acp_adapter/history.py`
- `acp_adapter/permissions.py`
- `acp_adapter/tools.py`
- `acp_adapter/auth.py`

## 启动流程

```text
hermes acp / hermes-acp / python -m acp_adapter
  -> acp_adapter.entry.main()
  -> parse --version / --check / --setup before server startup
  -> load ~/.hermes/.env
  -> configure stderr logging
  -> construct GatewayACPAgent
  -> acp.run_agent(agent, use_unstable_protocol=True)
```

stdout 保留用于 ACP JSON-RPC 传输。人类可读的日志输出至 stderr。

## 主要组件

### `GatewayACPAgent`

`acp_adapter/gateway_server.py` 以 gateway 客户端的形式实现 ACP agent 协议。

职责：

- 初始化 / 认证
- 新建/加载/恢复/fork/列出/取消/关闭会话方法
- 提交 prompt（提示词）并等待其结果
- 切换会话的模型、模式和配置选项
- gateway 重启后重新连接，并重新附加编辑器的会话

### 会话列表与回放

`acp_adapter/catalog.py` 以只读方式列出已存储的 ACP 会话。执行 `session/load` 和 `session/resume` 时，`acp_adapter/history.py` 会先将已存储的对话转换为 `session/update` 通知，再响应请求。

### 事件投影

`GatewayACPAgent` 将 gateway 的会话事件转换为 ACP `session/update` 通知；`acp_adapter/gateway_reply.py` 按 `messageId` 对回复文本分组，每部分只显示一次。

每个 ACP 工具调用都会到达终止状态。调用按工具调用 ID 匹配，因此同一工具的并行调用可以按任意顺序完成。

### 权限桥接

`acp_adapter/permissions.py` 为 gateway 的审批提示构建 ACP 权限请求。

映射关系：

- `allow_once` -> Hermes `once`
- `allow_session` -> Hermes `session`
- `allow_always` -> Hermes `always`
- 拒绝选项 -> Hermes `deny`

关闭审批卡片或编辑器断开连接不算作答复：提示在 gateway 中保持打开，其他客户端仍可答复。

### 工具渲染辅助

`acp_adapter/tools.py` 将 Hermes 工具映射到 ACP 工具类型，并构建面向编辑器的内容。

示例：

- `patch` / `write_file` -> 文件 diff
- `terminal` -> shell 命令文本
- `read_file` / `search_files` -> 文本预览
- 大型结果 -> 截断文本块（保障 UI 安全）

## 会话生命周期

```text
new_session(cwd)
  -> gateway creates the session (source acp, editor cwd, editor MCP servers)

prompt(..., session_id)
  -> slash command? answer it through its gateway verb
  -> otherwise convert the ACP content blocks and stage images
  -> submit the prompt to the gateway
  -> project the turn's events to the editor
  -> return the admission's terminal outcome as stopReason
```

### 取消

`cancel(session_id)` 取消此编辑器提交的 prompt，其响应返回 `stop_reason="cancelled"`。其他客户端启动的轮次继续运行。

### Fork

`fork_session()` 请求 gateway 创建会话分支：fork 保留历史，并获得独立的 session ID 和 cwd。

## Provider/认证行为

ACP 不实现自己的认证存储。

而是复用 Hermes 的运行时解析器：

- `acp_adapter/auth.py`
- `hermes_cli/runtime_provider.py`

因此 ACP 通告并使用当前配置的 Hermes provider/凭据。它还始终通告一个终端 setup 认证方法（`hermes-setup`，参数 `--setup`），以便首次运行的 ACP 客户端在启动正常 ACP 会话前可以打开 Hermes 的交互式模型/provider 配置。

## 工作目录绑定

ACP 会话携带编辑器 cwd。

gateway 将该 cwd 保存在会话上，使文件和终端工具相对于编辑器工作区运行。

## 当前限制

- ACP 会话保存在 profile 的 `state.db` 中，重启后仍然存在，并会出现在 `session_search` 中
- 编辑器特定的 UX 因 ACP 客户端实现而异

## 相关文件

- `tests/acp_adapter/` — ACP 测试套件
- `tools/toolsets.py` — `hermes-acp` toolset 定义
- `hermes_cli/main.py` — `hermes acp` CLI 子命令
- `pyproject.toml` — `[acp]` 可选依赖 + `hermes-acp` 脚本