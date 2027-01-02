---
sidebar_position: 3
title: "内置工具参考"
description: "Hermes 内置工具权威参考，按工具集分组"
---

# 内置工具参考

本页记录 Hermes 的内置工具，按工具集分组。可用性因平台、凭据和已启用的工具集而异。

**注册表概览：** 工具的确切数量取决于平台、你的配置和已安装的插件，因此本页按工具集分组，而不给出单一总数。内置分组包括 4 个浏览器工具（`browser_exec`、`browser_cdp`、`browser_dialog`、`browser_vault`）、4 个文件工具、2 个终端工具（`terminal`、`process_manage`）、2 个 Web 工具、kanban 工具（在 kanban 调度器生成 agent 或启用 `kanban` 工具集时注册）、连接与目录工具（`manage_connections`、`manage_catalog`）、2 个 Discord 工具，以及若干独立工具（`memory`、`clarify`、`delegate_task`、`execute_code`、`cronjob_manage`、`session_search`、`skill_view`/`skill_manage`/`skills_list`、`text_to_speech`、`image_generate`、`video_generate`、`vision_analyze`、`video_analyze`、`todo_list`、`computer_use`）。默认安装的 Hermes Mobile 插件额外提供 16 个 [`mobile_device` 工具](#mobile_device-toolset-hermes-mobile-plugin)。

:::tip[MCP 工具]
除内置工具外，Hermes 还可从 MCP 服务器动态加载工具。MCP 工具以 `mcp_<server>_` 为前缀（例如，`github` MCP 服务器的 `mcp_github_create_issue`）。配置方法见 [MCP 集成](../user-guide/features/mcp.md)。
:::

## 智能体间通信工具

`a2a_discover` 读取对端的智能体名片，`a2a_list` 列出已知对端及会话，`a2a_history` 根据上下文 ID 读取已保存的会话。`a2a_call` 向单个对端发送消息，`a2a_orchestrate` 根据声明的能力分发请求。只发送愿意与接收方共享的内容。

## `browser` 工具集

`browser_exec` 和 `browser_vault` 驱动浏览器会话——Hermes 启动的 Chromium、云端浏览器，或通过 `/browser connect` 连接的浏览器。`browser_cdp` 和 `browser_dialog` 仅在配置了 CDP 端点（`/browser connect`、`BROWSER_CDP_URL` 或 `browser.cdp_url`）时提供，并作用于该浏览器；Hermes 启动的会话和云端会话中没有这两个工具。参见[浏览器自动化](../user-guide/features/browser.md)。

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `browser_exec` | 通过运行预导入辅助函数（`new_tab`、`goto_url`、`wait_for_load`、`page_info`、`js`、`fill_input`、`click_at_xy`、`capture_screenshot`、`cdp`、`ensure_real_tab`）的 Python 驱动真实浏览器。浏览器状态在调用之间保持，Python 变量不保留。`session` 用于隔离并发任务；`timeout_s` 默认 300（最大 1800）。 | `terminal` 工具集 |
| `browser_cdp` | 发送原始 Chrome DevTools Protocol 命令。用于 `browser_exec` 辅助函数未覆盖的浏览器操作的逃生舱口。参见 https://chromedevtools.github.io/devtools-protocol/ | CDP 端点 |
| `browser_dialog` | 响应阻塞页面的原生 JavaScript 对话框（alert / confirm / prompt / beforeunload）：`browser_dialog(action='accept'\|'dismiss')`，`prompt()` 使用 `prompt_text`，多个对话框排队时使用 `dialog_id`。 | CDP 端点 |
| `browser_vault` | 在当前页面使用已保存的登录信息、密码、银行卡、地址和一次性验证码，机密信息不会进入对话。操作：`list`、`fill`、`save_login`、`enter_code`、`unlock`。 | — |

## `clarify` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `clarify` | 在需要澄清、反馈或决策时向用户提问。支持两种模式：1. **多选** —— 提供最多 4 个选项，用户从中选择或通过第 5 个"其他"选项自行输入。2.… | — |

## `code_execution` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `execute_code` | 运行可以编程方式调用 Hermes 工具的 Python 脚本。当需要 3 次以上工具调用且调用之间有处理逻辑、需要在大型工具输出进入上下文前过滤/压缩、需要条件分支（…）时使用。 | — |

## `cronjob` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `cronjob` | 统一的定时任务管理器。使用 `action="create"`、`"list"`、`"update"`、`"pause"`、`"resume"`、`"run"` 或 `"remove"` 管理任务。支持带一个或多个附加 skill 的 skill 驱动任务，`update` 时 `skills=[]` 可清除已附加的 skill。Cron 任务在无当前聊天上下文的全新会话中运行。 | — |

## `delegation` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `delegate_task` | 生成一个或多个子 agent，在隔离上下文中处理任务。每个子 agent 拥有独立的对话、终端会话和工具集。仅返回最终摘要——中间工具结果不会进入你的上下文窗口。两种… | — |

## `file` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `patch` | 对文件进行精准的查找替换编辑。用于替代终端中的 `sed`/`awk`。使用模糊匹配（9 种策略），轻微的空白/缩进差异不会导致失败。返回统一差异格式。编辑后自动运行语法检查… | — |
| `read_file` | 读取带行号的文本，或列出目录内容。`offset` 从 1 开始；负数从末尾倒数。用 `limit` 限制行数，结果截断时用 `next_offset` 继续。 | — |
| `search_files` | 搜索文件内容或按名称查找文件。用于替代终端中的 `grep`/`rg`/`find`/`ls`。基于 Ripgrep，比 shell 等效命令更快。内容搜索（`target='content'`）：在文件内进行正则搜索。输出模式：带行号的完整匹配… | — |
| `write_file` | 将内容写入文件，完全替换现有内容。用于替代终端中的 `echo`/`cat heredoc`。自动创建父目录。**覆盖整个文件** —— 精准编辑请使用 `patch`。 | — |

## `computer_use` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `computer_use` | 通过 cua-driver 在后台控制 macOS 桌面——截图（SOM / vision / AX）、点击 / 拖拽 / 滚动 / 输入 / 按键 / 等待、`list_apps`、`focus_app`。**不会**抢占用户的光标或键盘焦点。适用于任何支持工具的模型。仅限 macOS。 | `cua-driver` 在 `$PATH` 中（通过 `hermes tools` 安装）。 |

:::note
**Honcho 工具**（`honcho_profile`、`honcho_search`、`honcho_context`、`honcho_reasoning`、`honcho_conclude`）不再是内置工具。它们由插件目录中的 Honcho 记忆提供者插件提供（`hermes plugins install honcho`）。安装和使用方法见 [Memory Providers](../user-guide/features/memory-providers.md)。

**Home Assistant 工具**（`ha_list_entities`、`ha_get_state`、`ha_list_services`、`ha_call_service`，工具集 `homeassistant`）不再是内置工具。它们由插件目录中的 `homeassistant` 插件提供（`hermes plugins install homeassistant`）。详见 [Home Assistant](../user-guide/messaging/homeassistant.md)。

**Spotify 工具**（`spotify_playback`、`spotify_devices`、`spotify_queue`、`spotify_search`、`spotify_playlists`、`spotify_albums`、`spotify_library`，工具集 `spotify`）不再是内置工具。它们由插件目录中的 `spotify` 插件提供（`hermes plugins install spotify`，然后运行 `hermes spotify login`）。详见 [Spotify](../user-guide/features/spotify.md)。
:::

## `image_gen` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `image_generate` | 使用 FAL.ai 从文本 prompt（提示词）生成高质量图片。底层模型由用户配置（默认：FLUX 2 Klein 9B，生成时间低于 1 秒），agent 不可选择。返回单个图片 URL。使用… 显示。 | FAL_KEY |

## `kanban` 工具集

在以下情况下注册：(a) agent 由 kanban 调度器生成（设置了 `HERMES_KANBAN_TASK` 环境变量），或 (b) 在显式启用 `kanban` 工具集的智能体中运行。任务范围的 worker 使用生命周期工具处理其分配的任务；编排器智能体还额外获得 `kanban_list` 和 `kanban_unblock` 等看板路由工具。完整工作流见 [Kanban 多 Agent](../user-guide/features/kanban.md)。

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `kanban_show` | 显示分配给当前 worker 的活跃 kanban 任务（标题、描述、评论、依赖项）。 | `HERMES_KANBAN_TASK` 或 `kanban` 工具集 |
| `kanban_list` | 带过滤器列出看板任务。仅限编排器；对调度器生成的任务 worker 隐藏。 | 含 `kanban` 工具集的智能体 |
| `kanban_complete` | 用结构化交接载荷（结果、产物、后续事项）将当前任务标记为完成。 | `HERMES_KANBAN_TASK` 或 `kanban` 工具集 |
| `kanban_block` | 因需向用户提问而阻塞当前任务——调度器暂停、呈现问题，并在人工回复后恢复。 | `HERMES_KANBAN_TASK` 或 `kanban` 工具集 |
| `kanban_schedule` | 将当前任务停放为 `scheduled`，等待某个时间或外部事件，并结束本次运行。带 `until` 截止时间（或在 `reason` 中写入 `SCHEDULED_UNTIL=<ISO 8601>` 标记）时，调度器会在截止时间过后自动唤醒任务；没有截止时间时需由编排器解除阻塞。无法解析的截止时间会被拒绝。 | `HERMES_KANBAN_TASK` 或 `kanban` 工具集 |
| `kanban_heartbeat` | 在长时间运行的操作期间发送进度心跳，让调度器知道 worker 仍在运行。 | `HERMES_KANBAN_TASK` 或 `kanban` 工具集 |
| `kanban_comment` | 在不改变任务状态的情况下向任务线程添加评论——适用于呈现中间发现。 | `HERMES_KANBAN_TASK` 或 `kanban` 工具集 |
| `kanban_create` | 从当前任务派生子任务。由编排器和生成后续任务的 worker 使用。 | `HERMES_KANBAN_TASK` 或 `kanban` 工具集 |
| `kanban_link` | 用父 → 子依赖边链接任务。 | `HERMES_KANBAN_TASK` 或 `kanban` 工具集 |
| `kanban_unblock` | 将被阻塞的任务恢复为 `ready` 状态。仅限编排器；对调度器生成的任务 worker 隐藏。 | 含 `kanban` 工具集的智能体 |

## `connections` 工具集

一个工具管理两类外部应用。目标可以是托管连接器账户（`"gmail"` 或 `{"name": "gmail"}`，通过 Nous gateway 授权），也可以是普通 MCP 服务器（`{"name": "linear", "mcp": true}`，即 `mcp_servers` 中的条目）。由已安装插件提供的 MCP 服务器不属于普通服务器，请通过插件管理。

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `manage_connections` | 托管连接器操作：`display`（仅桌面应用：显示所有托管连接器的卡片）、`status`、`connect`、`reconnect`、`rename`。普通 MCP 操作（`mcp: true` 目标）：`install` 添加或更新服务器（远程 HTTP/OAuth 服务器用 `url`，本地 stdio 服务器用 `command` 及 `args`/`cwd`，另可带 `headers`、`env`、`env_keys` 和 `auth`；密钥在 `env_keys` 中声明并以 `${VAR}` 引用，绝不传入原始值）、`enable`、`disable`、`remove`（同时清除其已存储的 OAuth 令牌）和 `authorize`（OAuth）。`status` 同时列出托管连接器和普通 MCP 服务器，每个服务器带有 `transport`、`state`（`connected`、`disabled`、`needs_auth`、`error`、`not_connected`）、`tool_count` 和建议的 `next_action`。每次更改都会先征求用户同意；cron 任务和无人可审批的运行只能调用 `status`，需要 API 密钥的服务器也无法在没有卡片收集密钥的界面上安装，因为密钥绝不会在聊天中输入。它无法断开或撤销托管连接器账户，需由用户在桌面应用或 Nous Portal 中操作。 | — |

普通 MCP 服务器操作在所有安装中都可用。托管连接器操作需要启用了连接器的 Nous Portal 账户（其令牌上的 `managed_tools` 声明）；否则 `status` 会将托管连接器报告为不可用。

## `mobile_device` 工具集（Hermes Mobile 插件） [#mobile_device-toolset-hermes-mobile-plugin]

这些工具来自官方 **Hermes Mobile** 插件（`hermes-mobile-app-connector`），在 Hermes 0.23.6 及更新版本中默认安装，用于访问与 Hermes Agent 移动应用配对的手机。无论是否配对手机，这些工具都会注册，但只有当已配对的手机至少共享一项能力时 agent 才会看到它们，且每个 agent 初始都没有设备访问权限：用户在手机上按 agent 授予每项能力，并可随时缩小或撤销。配对与隐私说明见[通过 Hermes Mobile 访问手机](../user-guide/features/tools.md#phone-access-through-hermes-mobile)。

:::note[当前移动应用中没有设备访问（Device Access）]
公开发布的 Hermes Mobile 应用（iOS 和 Android 1.0）不包含**设备访问（Device Access）**界面，因此手机目前还无法向 agent 共享日历、提醒事项、健康、通讯录、位置或闹钟。推送通知配对照常可用。只有当已配对的手机至少共享一项能力时，agent 才会看到下列工具，因此在这些应用版本上它们保持隐藏，不会出错。
:::

| 工具 | 所需授权 | 结果 |
|------|----------|------|
| `mobile_devices` | — | 当前 profile 的已配对设备、授权、所选日历和共享的健康类别 |
| `mobile_request_result` | — | 之前某个设备请求的状态和结果 |
| `mobile_calendar_events` | 日历读取 | 共享日历中最多 31 天内的最多 50 个事件 |
| `mobile_calendar_create` | 日历写入 | 一个新事件 |
| `mobile_reminders_list` | 提醒事项读取 | 一页提醒事项及用户的列表 |
| `mobile_reminder_create` | 提醒事项写入 | 一条提醒事项 |
| `mobile_reminder_complete` | 提醒事项写入 | 完成一条提醒事项 |
| `mobile_reminder_update` | 提醒事项写入 | 修改一条提醒事项（已配对设备支持时提供） |
| `mobile_health_summary` | 健康读取 | 最长两年内的共享类别 |
| `mobile_health_log` | 健康写入 | 在共享用于记录的类别中写入 1 到 20 条新样本 |
| `mobile_location` | 位置读取 | 当前位置、时间戳和精度（仅前台） |
| `mobile_contacts_search` | 通讯录读取 | 最多 10 个匹配查询的联系人 |
| `mobile_alarms_list` | 闹钟 | 此 agent 设置的闹钟和计时器 |
| `mobile_alarm_create` | 闹钟 | 一个单次或每周闹钟 |
| `mobile_timer_start` | 闹钟 | 一个倒计时器 |
| `mobile_alarm_cancel` | 闹钟 | 取消一个闹钟或计时器 |

设备请求是异步的。工具最多等待手机 20 秒（`wait_seconds`），然后返回待处理状态；agent 之后可用 `mobile_request_result` 查询。请求在五分钟后过期。启用 `notify_when_ready`（默认开启）时，仍在等待的请求会在结果到达或过期时，在同一 profile 中安排一次后续回复。提醒事项仅支持 iOS；在 Android 上这些工具返回 `unavailable`。

## `onboarding` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `setup_beat` | 显示首次运行设置卡片。仅出现在桌面应用的引导聊天中，无法在其他地方启用。 | — |

## `memory` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `memory` | 将重要信息保存到跨会话持久化的记忆中。你的记忆会在会话启动时出现在系统 prompt 中——这是你在对话之间记住用户信息和环境信息的方式。何时保存… | — |

## `session_search` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `session_search` | 搜索存储在本地会话数据库中的历史会话，或在某个会话内滚动浏览。基于 FTS5 检索；返回数据库中的实际消息（无 LLM 调用）。三种形态：发现（传入 `query`）、滚动（传入 `session_id` + `around_message_id`）、浏览（无参数）。 | — |

## `skills` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `skill_manage` | 管理 skill（创建、更新、删除）。Skill 是你的程序性记忆——针对重复任务类型的可复用方法。新 skill 保存到 `~/.hermes/skills/`；现有 skill 可在其所在位置修改。操作：create（完整 SKILL.m…） | — |
| `skill_view` | Skill 允许加载特定任务和工作流的信息，以及脚本和模板。加载某个 skill 的完整内容或访问其链接文件（参考资料、模板、脚本）。首次调用返回 SKILL.md 内容及… | — |
| `skills_list` | 列出可用 skill（名称 + 描述）。使用 `skill_view(name)` 加载完整内容。 | — |

## `terminal` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `process` | 管理通过 `terminal(background=true)` 启动的后台进程。操作：`list`（显示所有）、`poll`（检查状态 + 新输出）、`log`（带分页的完整输出）、`wait`（阻塞直到完成或超时）、`kill`（终止）、`write`（发送…） | — |
| `terminal` | 在 Linux 环境中执行 shell 命令。文件系统在调用之间持久化。对长时间运行的服务器设置 `background=true`。设置 `notify_on_complete=true`（配合 `background=true`）可在进程完成时自动收到通知——无需轮询。**不要**使用 `cat`/`head`/`tail`——使用 `read_file`。**不要**使用 `grep`/`rg`/`find`——使用 `search_files`。 | — |

## `todo` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `todo` | 管理当前会话的任务列表。适用于包含 3 个以上步骤的复杂任务，或用户提供多个任务时。不带参数调用可读取当前列表。写入：- 提供 `todos` 数组以创建/更新条目 - `merge=`… | — |

## `vision` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `vision_analyze` | 使用 AI 视觉分析图片。在支持视觉的主模型上，将原始图片像素作为多模态工具结果返回，使模型在下一轮能原生看到图片。在纯文本主模型上，回退到辅助视觉模型描述图片并以文本形式返回描述。两种情况下工具签名完全相同。 | — |

## `video` 工具集

可选工具集（默认 `hermes-cli` 集中不加载）。通过 `--toolsets video` 添加，或在 `toolsets:` 配置中包含 `video`。

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `video_analyze` | 分析来自 URL 或文件路径的视频内容——字幕、场景分解、关键时间戳和视觉描述。 | — |

## `video_gen` 工具集

可选工具集（默认 `hermes-cli` 集中不加载）。通过 `--toolsets video_gen` 添加，或在 `hermes tools` → Video Generation 中启用（同时引导你选择后端）。

后端以插件形式存放于 `plugins/video_gen/<name>/`：

- **xAI Grok-Imagine** —— 文本生成视频和图片生成视频（SuperGrok OAuth 或 `XAI_API_KEY`）。
- **FAL.ai** —— Veo 3.1、Pixverse v6、Kling O3（需要 `FAL_KEY`）。

单个 `video_generate` 工具涵盖两种模态——传入 `image_url` 可为静态图片制作动画，省略则从文本生成。活跃后端自动路由到正确的端点。工具描述在会话启动时重建，以反映活跃后端的实际能力（模态、宽高比、分辨率、时长范围、最大参考图片数、音频支持）。后端开发见 [视频生成提供者插件](../developer-guide/video-gen-provider-plugin.md)。

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `video_generate` | 使用用户配置的视频生成后端，从文本 prompt 生成视频（文本生成视频）或为静态图片制作动画（图片生成视频）。传入 `image_url` 可为该图片制作动画；省略则从文本生成。后端自动路由到正确端点。在 `video` 字段中返回 HTTP URL 或绝对文件路径。 | 活跃的 `video_gen` 插件 + 其凭据（如 `XAI_API_KEY`、`FAL_KEY`） |

## `web` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `web_search` | 在网络上搜索信息。默认返回最多 5 条结果，包含标题、URL 和描述。接受可选的 `limit`（1-100，默认 5）。查询直接传递给配置的后端，因此当后端支持时，`site:domain`、`filetype:pdf`、`intitle:word`、`-term`、`"exact phrase"` 等运算符可能有效。 | EXA_API_KEY 或 PARALLEL_API_KEY 或 FIRECRAWL_API_KEY 或 TAVILY_API_KEY |
| `web_extract` | 从网页 URL 提取内容。以 Markdown 格式返回页面内容。也支持 PDF URL——直接传入 PDF 链接即可转换为 Markdown 文本。预算内（默认 15000 字符）的页面完整返回；更大的页面截断为头+尾窗口，完整文本存储在磁盘上供 `read_file` 分页读取（无 LLM 摘要）。 | EXA_API_KEY 或 PARALLEL_API_KEY 或 FIRECRAWL_API_KEY 或 TAVILY_API_KEY |

## `x_search` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `x_search` | 使用 xAI 内置的 `x_search` Responses 工具搜索 X（Twitter）帖子、主页和话题串。用于获取 X 上的当前讨论、反应或观点，而非通用网页。默认关闭——通过 `hermes tools` → 🐦 X (Twitter) Search 选择启用。仅在配置了 xAI 凭据时注册 schema（check_fn 门控）。 | XAI_API_KEY **或** xAI Grok OAuth（SuperGrok / Premium+）登录 |

## `tts` 工具集

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `text_to_speech` | 将文本转换为语音音频。返回平台以语音消息形式传递的 `MEDIA:` 路径。在 Telegram 上以语音气泡播放，在 Discord/WhatsApp 上作为音频附件。在 CLI 模式下保存到 `~/voice-memos/`。语音和提供者… | — |

## `discord` 工具集

在 `hermes-discord` 平台工具集（仅 gateway）上注册。使用与消息适配器相同的 bot token。

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `discord` | 读取并参与 Discord 服务器。操作包括 `search_members`、`fetch_messages`、`send_message`、`react`、`fetch_channel`、`list_channels` 等。 | `DISCORD_BOT_TOKEN` |

## `discord_admin` 工具集

在 `hermes-discord` 平台工具集上注册。审核操作需要 bot 持有相应的 Discord 权限。

| 工具 | 描述 | 所需环境 |
|------|------|----------|
| `discord_admin` | 通过 REST API 管理 Discord 服务器：列出 guild/频道/角色，创建/编辑/删除频道，管理角色授予、禁言、踢出和封禁。 | `DISCORD_BOT_TOKEN` + bot 权限 |

**元宝工具**（`yb_*`，工具集 `yuanbao`）已不再内置，改由 `yuanbao` Hermes Labs 插件提供（`hermes plugins install yuanbao`）。参见 [Yuanbao](../user-guide/messaging/yuanbao.md)。
