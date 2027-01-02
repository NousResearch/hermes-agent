---
sidebar_position: 9
title: "工具运行时"
description: "工具注册表、toolset、调度及终端环境的运行时行为"
---

# 工具运行时

Hermes 工具是自注册函数，按 toolset（工具集）分组，并通过中央注册表/调度系统执行。

主要文件：

- `tools/registry.py`
- `tools/schemas.py`
- `tools/calls.py`
- `tools/toolsets.py`
- `agent/tool_executor.py`
- `approval/gate.py`
- `tools/terminal_tool.py`
- `terminal_backends/*`

## 工具注册模型

每个工具模块在导入时调用 `registry.register(...)`。

`tools/schemas.py` 负责导入/发现工具模块，并构建供模型使用的 schema 列表。

### `registry.register()` 的工作原理

自注册的工具模块通常在模块级别调用 `registry.register()`。以下示例展示部分参数。

```python
registry.register(
    name="terminal",               # 唯一工具名称（用于 API schema）
    toolset="terminal",            # 该工具所属的 toolset
    schema={...},                  # 面向模型的 schema（描述、参数）
    handler=handle_terminal,       # 工具被调用时执行的函数
    check_fn=check_terminal,       # 可选：返回 True/False 表示是否可用
    requires_env=["SOME_VAR"],     # 可选：所需的环境变量（用于 UI 显示）
    is_async=False,                # handler 是否为异步协程
    description="Run commands",    # 可选的 ToolEntry 注册表元数据
    emoji="💻",                    # 用于 spinner/进度显示的 emoji
    max_result_size_chars=None,    # 可选的单工具结果长度预算
    dynamic_schema_overrides=None, # 返回运行时 schema 字段的可调用对象
    override=False,                # 需要显式覆盖时设为 True
)
```

注册成功后，注册表按名称将 `ToolEntry` 写入全局表或指定作用域的覆盖层。在同一注册表作用域内，同一 toolset 再次注册同名工具会替换原条目，例如 MCP 重连时的刷新。

**不同** toolset 间的同名注册默认会被拒绝并记录错误，原条目保留。显式覆盖需传入 `override=True`，插件跨工具集覆盖（包括覆盖内置工具）还需管理员在 `config.yaml` 中设置 `plugins.entries.<plugin_id>.allow_tool_override: true`。两个不同的 MCP toolset 也遵守这条规则。

注册表在比较 toolset 前会先检查作用域内的插件是否要遮蔽全局同名工具。如果全局已有同名工具而该作用域尚无此条目，即使 toolset 相同，也必须同时具备 `override=True` 和管理员授权。缺少标志时记录错误并保留原条目，插件显式请求覆盖却未获授权时会抛出 `PermissionError`。

`schema["description"]` 是面向模型的权威描述。独立的 `description=` 参数用于填充 `ToolEntry.description`；省略该参数时，注册表元数据会回退到 schema 中的描述。`get_definitions()` 根据 `entry.schema` 构建 OpenAI function definition，并不会在 schema 缺少 `description` 时把 `entry.description` 复制进去。因此，只提供 `description=` 不会向模型描述该工具；如果两个值不同，模型看到的是 schema 中的值。除非某个注册表消费者确实需要不同的元数据，否则应只在 schema 中定义一次描述。

### 发现机制：`discover_builtin_tools()`

当 `tools/schemas.py` 被导入时，会调用 `tools/registry.py` 中的 `discover_builtin_tools()`。该函数按顺序导入 `_TOOL_MODULES`（内置工具模块列表）中的每个模块：

```python
# tools/registry.py（简化版）
_TOOL_MODULES = ("tools.browser_cdp_tool", "tools.clarify_tool", ...)

def discover_builtin_tools():
    for name in _TOOL_MODULES:
        importlib.import_module(name)
```

启动时不做任何扫描。`scripts/check_tool_discovery.py`（`just check` 的一部分）会解析 `tools/` 下每个受版本控制的文件：如果某个模块在顶层调用了 `registry.register()` 却不在列表中，或者列表中的模块没有注册任何工具，检查就会失败。`tools/` 中的辅助模块不在列表中，也不会被导入。

每次导入都会触发模块的 `registry.register()` 调用。默认发现流程会记录导入失败并继续加载其他模块。

MCP 工具和插件工具的发现时机不同。

1. **MCP 工具** — 应用入口在启动时调用 `tools.mcp.manager.discover_mcp_tools()`，从已配置的服务器注册工具。导入 `tools/schemas.py` 不会启动 MCP 发现。
2. **插件工具** — 导入 `tools/schemas.py` 时会调用 `hermes_cli.plugins.discover_plugins()` 加载用户/项目/pip 插件，这些插件可能注册额外的工具。

## 工具可用性检查（`check_fn`）

每个工具可以选择性地提供一个 `check_fn`——一个可调用对象，在工具可用时返回 `True`，否则返回 `False`。典型的检查包括：

- **API 密钥是否存在** — 例如，`lambda: bool(os.environ.get("SERP_API_KEY"))` 用于网络搜索
- **服务是否运行** — 例如，检查 Honcho 服务器是否已配置
- **依赖是否已安装** — 例如，验证 `browser_exec` 所需的 `browser-harness` 是否可导入

`registry.get_definitions()` 会纳入没有检查函数的工具。同一轮构建中，共用同一个 `check_fn` 的工具会复用检查结果。

- **跨调用缓存** — `_check_fn_cached()` 通常按检查函数和缓存作用域缓存结果 30 秒。`invalidate_check_fn_cache()` 会同时清除缓存结果和最近成功记录。标记为 `no_cache_check_fn` 或无法确定配置作用域时，检查跳过跨调用缓存和宽限期。
- **成功后的宽限期** — 距上次成功不足 60 秒时，复查返回 `False`、抛出异常或超时，仍按 `True` 处理。此次结果不写入检查缓存，也不延长宽限期。下次直接检查会重新探测。由此生成的 schema 列表最多可复用 5 秒，且不能超过宽限期。没有近期成功记录时，常规检查会缓存失败结果 `False`，该工具会被过滤。
- **混合工具集** — 只要至少一个成员可用，`is_toolset_available()` 就返回 `True`。

## Toolset 解析

Toolset 是工具的命名集合。Hermes 通过以下方式解析它们：

- 显式启用/禁用的 toolset 列表
- 平台预设（`hermes-cli`、`hermes-telegram` 等）
- 动态 MCP toolset
- 精选的特殊用途集合，如 `hermes-acp`

### `get_tool_definitions()` 如何过滤工具

主入口点为 `tools.schemas.get_tool_definitions(enabled_toolsets, disabled_toolsets, quiet_mode)`：

1. **显式选择** — 传入 `enabled_toolsets` 时，展开指定的工具集。空列表从空集开始。调度器直接管理的 Kanban 工作进程还可能获得 `kanban`。

2. **默认选择** — `enabled_toolsets` 为 `None` 时，遍历 `get_all_toolsets()`，跳过 `TOOLSET_SESSION_PLATFORMS` 中仅适用于特定会话平台的工具集，再展开其余名称。

3. **排除工具** — 两种情况下都最后扣除 `disabled_toolsets`。禁用 `hermes-` 组合工具集或带有 `posture` 标记的工具集时，只扣除其中的非核心工具。

4. **注册表过滤** — 解析后的工具名称集合传递给 `registry.get_definitions()`，后者应用 `check_fn` 过滤并返回 OpenAI 格式的 schema。

5. **动态 schema** — 注册表构建定义时，先应用可用条目的 `dynamic_schema_overrides`。随后 `tools.schemas._apply_dynamic_schemas()` 根据过滤后的工具和运行时能力调整 `execute_code`、`browser_cdp`、`delegate_task` 等工具的 schema。

### 旧版 toolset 名称

带有 `_tools` 后缀的旧版 toolset 名称（例如 `web_tools`、`terminal_tools`）通过 `_LEGACY_TOOLSET_MAP` 映射到其现代工具名称，以保持向后兼容性。

## 调度

`run_agent.py` 的 `AIAgent` 通过 `agent/conversation_loop.py` 中的循环将工具执行交给 `agent/tool_executor.py`。

### 调度流程：模型 tool_call → handler 执行

Agent 管理的调用先经过请求中间件。原生执行中间件包裹 `_dispatch_authorized_once()`，后者检查作用域、运行 `pre_tool_call`，并在调用所选处理函数前执行策略检查和防护检查。SDK 执行包装器在授权检查通过后运行。

下表以正常完成的顺序调用为例。各钩子均为可选。单独调用 `registry.dispatch()` 会绕过 `tools.calls` 的中间件和钩子。

| 调用路径 | 执行过程 | 结果钩子的先后顺序 |
| --- | --- | --- |
| Agent 管理的注册表工具 | 执行器在调用 `tools.calls.handle_function_call()` 时抑制内层后置钩子。该调用跳过请求中间件、`pre_tool_call` 和内层执行中间件（`skip_tool_execution_middleware=True`），再调用 `registry.dispatch()`。 | `handle_function_call()` 内先运行 `transform_tool_result`，再由执行器触发一次最终的 `post_tool_call`。执行器不会重复转换。 |
| Agent 内联工具或提供方工具 | Agent 直接调用所选执行器。 | 执行器先触发 `post_tool_call`，再应用 `transform_tool_result`。 |
| 默认参数直接调用 `handle_function_call()` | 先运行请求中间件和包含 `pre_tool_call` 的调度前检查，再由执行中间件包裹注册表调度。 | `handle_function_call()` 先触发 `post_tool_call`，再应用 `transform_tool_result`。 |

### 错误包装

`registry.dispatch()` 接受字符串（包括纯文本），也接受 `_multimodal=True` 且 `content` 为列表的多模态字典。其他返回类型会产生 `tool_result_contract` 错误。注册表会清理处理函数的异常信息并返回 JSON 错误。`handle_function_call()` 也会将调度过程中的异常包装为 JSON 错误。

### Agent 循环工具

`agent/inline_tool_executors.py` 负责路由依赖 Agent 状态或回调的工具，以下是部分示例。

- `todo_list` — 规划/任务跟踪
- `memory` — 持久化 memory 写入
- `session_search` — 跨会话召回
- `delegate_task` — 生成子 agent 会话

`tool_route()` 先检查内联工具（还包括 `clarify` 和 `read_terminal`），再检查上下文引擎的工具和记忆提供方声明的工具，最后回退到注册表。

### 异步桥接

当工具 handler 为异步时，`run_async()` 将其桥接到同步调度路径：

- **CLI 路径（无运行中的事件循环）** — 使用持久化事件循环以保持缓存的异步客户端存活
- **Gateway 路径（有运行中的事件循环）** — 在工作线程中新建事件循环来运行协程
- **工作线程（并行工具）** — 使用存储在线程本地存储中的每线程持久化循环

## DANGEROUS_PATTERNS 审批流程

终端工具集成了定义在 `approval/gate.py` 中的危险命令审批系统：

1. **模式检测** — `approval/detection/patterns.py` 中的 `DANGEROUS_PATTERNS` 是一个 `(regex, description)` 元组列表，涵盖破坏性操作：
   - 递归删除（`rm -rf`）
   - 文件系统格式化（`mkfs`、`dd`）
   - SQL 破坏性操作（`DROP TABLE`、不带 `WHERE` 的 `DELETE FROM`）
   - 系统配置覆写（`> /etc/`）
   - 服务操控（`systemctl stop`）
   - 远程代码执行（`curl | sh`）
   - Fork bomb、进程终止等

2. **命令检查** — `check_all_command_guards()` 在审批豁免生效前执行硬性拦截和用户拒绝规则。隔离后端在此环节只执行用户拒绝规则。绑定挂载宿主机路径的 Docker 仍执行完整检查。

3. **风险项** — 在交互式审批路径中，`_command_findings()` 汇总 `detect_dangerous_command()` 的首个匹配项和 `detect_content_rule_keys()` 命中的其他所有内置内容规则，例如上传凭据或使用不可见 Unicode 字符。扫描未完成时需要人工单次审批。所有待审批项会合并为一次决策。
   - **CLI 模式** — 用户可单次批准或拒绝，策略允许时还可选择会话授权或永久授权
   - **Gateway 模式** — 网关可将审批请求转发到消息平台
   - **智能审批** — 辅助模型可以评估符合条件的请求

4. **已保存的决定** — 会话授权和永久授权按风险项的键分别匹配。例如，已批准将远程内容通过管道传给 shell，同一命令中的凭据上传仍需单独获得授权。

## 终端/运行时环境

终端系统支持多种后端：

- local
- docker
- ssh
- singularity
- modal
- daytona
- vercel_sandbox

还支持：

- 按任务的 cwd 覆盖
- 后台进程管理
- PTY 模式
- 危险命令的审批回调

## 并发

工具调用可以顺序执行，也可以并发执行，具体取决于工具组合和交互需求。

## 相关文档

- [Toolsets 参考](../reference/toolsets-reference.md)
- [内置工具参考](../reference/tools-reference.md)
- [Agent 循环内部机制](./agent-loop.md)
- [ACP 内部机制](./acp-internals.md)