---
title: 高级设置
description: 查看会话恢复、自动化、工具、网关和诊断相关的配置默认值。
---

# 高级设置

基础用法见[配置指南](../user-guide/configuration.mdx)。修改前先查看当前智能体的设置，例如：

```bash
hermes config get cron.output_retention
hermes config set cron.output_retention 100
```

第二条命令会更改每个任务保留的输出文件数。要恢复继承的值，请运行 `hermes config unset cron.output_retention`。下表列出的是**内置默认值**，不包含覆盖设置。空字符串和 `null` 通常表示由平台或提供商决定。列出默认值不等于启用上层功能或安装插件。

## 单轮限制与恢复

| 设置 | 默认值 | 用途 |
|---|---|---|
| `agent.build_wait_timeout` | `600` | 提交请求后等待智能体启动（包括工具发现）的秒数。 |
| `agent.empty_response_guard.enabled` | `true` | 若空回复的迹象表明重试无益，限制重复计费的尝试；请求达到 50,000 个输入 token 时，重试次数从三次降为一次。 |
| `agent.environment_hint` | `""` | 向模型说明特殊的本地工具链。`HERMES_ENVIRONMENT_HINT` 优先。不要填写凭据。 |
| `agent.environment_probe` | `true` | 检查本地 Python 工具链，必要时在提示词中说明问题。 |
| `agent.gateway_startup_restore_drain_timeout` | `30` | 启动时等待恢复任务再接收新消息的秒数。0 表示一直等待。 |
| `agent.gateway_startup_warmup_timeout` | `20` | 启动期间发送的消息等待预热的最长时间（秒）。客户端可在预热结束前连接。设为零则跳过预热。 |
| `agent.gateway_timeout_warning` | `900` | 空闲达到此秒数时提醒一次，不中断任务。0 关闭提醒。 |
| `agent.intent_ack_continuation` | `"auto"` | 模型只承诺执行但没有调用工具时提醒它继续。`auto` 按接口模式决定。 |
| `agent.parallel_tool_call_guidance` | `true` | 在提示词中说明如何合并独立工具调用，不改变并行执行权限。 |
| `agent.reasoning_echo` | `false` | 兼容字段，不是路由开关。代理需要推理占位时，请在模型或回退条目中设置 `reasoning_echo`。 |
| `agent.sanitizer_heal_escalation_threshold` | `3` | 十分钟内修复记录达到此次数时发出诊断通知。0 关闭升级提醒。 |
| `agent.task_completion_guidance` | `true` | 在提示词中要求完成任务并说明阻碍。 |
| `compression.abort_on_summary_failure` | `false` | 摘要失败时保留现有上下文，不采用有损回退。 |
| `compression.max_attempts` | `3` | 一个周期内最多尝试压缩的次数，范围 1 到 10。 |
| `sessions.auto_archive_days` | `3` | 启用 `sessions.auto_archive` 后，闲置多少天隐藏聊天。不会删除聊天。 |
| `sessions.fts_optimize_notice` | `"advise"` | 全文索引维护的提示方式：`advise`、`require` 或 `off`。 |
| `sessions.show_subagents` | `false` | 在支持的会话列表中显示委派任务，便于查看子智能体的记录。 |

## 定时与委派任务

| 设置 | 默认值 | 用途 |
|---|---|---|
| `cron.output_retention` | `50` | 每个任务保留的最新 Markdown 输出文件数。非正数关闭清理；执行历史另计。 |
| `cron.session_db_timeout_seconds` | `10` | 每次运行后清理操作的超时秒数。0 取消限制。 |
| `delegation.inherit_mcp_toolsets` | `true` | 集成缩小子智能体的工具范围时仍保留父智能体的 MCP 工具集。 |
| `delegation.max_summary_chars` | `24000` | 返回摘要的固定字符上限。0 仅取消此上限，仍受父智能体上下文预算限制。 |
| `delegation.subagent_auto_approve` | `false` | 让非交互式工作线程自动批准命令。处理不可信任务时请保持关闭。 |
| `kanban.notify_in_gateway` | `true` | 轮询并投递看板订阅，与任务分派相互独立。 |
| `kanban.worker_log_backup_count` | `1` | 每个工作线程保留的旧日志份数。0 不保留旧副本。 |
| `kanban.worker_log_rotate_bytes` | `2097152` | 单个工作日志超过此字节数时轮换，默认 2 MiB。 |
| `bot_mode.turn_wait_seconds` | `120` | 投递时等待接收方当前回合结束的秒数，超时返回 `target_busy`。 |

## 桌面、文件与电脑控制

| 设置 | 默认值 | 用途 |
|---|---|---|
| `attachments.storage` | `"hermes-home"` | 默认存入智能体主目录。改用 `workspace` 可将附件放入工作区 `.hermes/attachments`，便于受限智能体读取。请留意该目录的访问权限。 |
| `desktop.auto_continue.enabled` | `true` | 恢复时允许重新提交最近中断的请求。想先检查已完成的部分时请关闭。 |
| `desktop.auto_continue.freshness_minutes` | `15` | 可自动继续的中断最长距今多少分钟。 |
| `desktop.auto_continue.max_attempts` | `2` | 限制同一中断回合的自动重试次数，避免反复崩溃。 |
| `desktop.disable_gpu` | `"auto"` | 启动时的硬件加速策略。`true` 禁用 GPU，`auto` 由 Hermes 选择。 |
| `desktop.password_store` | `"auto"` | 选择 Linux 桌面启动时的密码存储方式，其他系统忽略。 |
| `desktop.renderer_accessibility` | `true` | 提供渲染器无障碍树。关闭可能影响辅助软件。 |
| `computer_use.ax_max_elements` | `200` | 限制一次捕获中的无障碍元素数量。 |
| `computer_use.capture_after_mode` | `"som"` | 后续截图使用 `som` 显示编号元素，`vision` 只返回图像。 |
| `computer_use.max_image_dimension` | `1456` | 截图最长边的像素上限。0 不缩放。 |
| `updates.refresh_cua_driver` | `true` | 允许更新程序在支持的安装中刷新电脑控制驱动。 |

## 终端和消息显示

| 设置 | 默认值 | 用途 |
|---|---|---|
| `display.battery` | `false` | 有电池时显示电量。 |
| `display.busy_steer_ack_enabled` | `true` | 确认已收到忙碌期间的引导消息。 |
| `display.cli_refresh_interval` | `1.0` | 经典命令行界面的刷新间隔（秒）。 |
| `display.ephemeral_system_ttl` | `0` | 支持的平台在此秒数后删除临时系统通知。0 保留通知。 |
| `display.friendly_tool_labels` | `true` | 在进度中使用易读的工具名称。 |
| `display.inline_diffs` | `true` | 在对话中预览文件修改。 |
| `display.persist_prompts` | `true` | 在回滚区用一行保留已处理的审批或澄清提示。 |
| `display.persistent_output` | `true` | 保留终端回滚内容。终端模拟器回放异常时可关闭。 |
| `display.persistent_output_max_lines` | `200` | 回放保留内容的行数上限。 |
| `display.platforms.slack.streaming` | `false` | 单独设置 Slack 的流式输出，不影响其他平台。 |
| `display.reasoning_full` | `false` | 在支持的界面显示完整可用推理内容，而非简短预览。 |
| `display.resume_exchanges` | `10` | 恢复会话时最多显示的问答对数。 |
| `display.resume_max_assistant_chars` | `200` | 回顾中较早回复的字符上限。 |
| `display.resume_max_assistant_lines` | `3` | 回顾中较早回复的行数上限。 |
| `display.resume_max_user_chars` | `300` | 回顾中每条用户消息的字符上限。 |
| `display.resume_skip_tool_only` | `true` | 回顾时略过只有工具调用的交互，不影响已保存的历史。 |
| `display.tui_agents_nudge` | `true` | 首次委派时提示可用 `/agents` 查看进度。 |
| `display.tui_auto_resume_recent` | `false` | 启动终端界面时自动恢复最近的会话。 |
| `display.tui_native` | `false` | 终端界面使用原生回滚，不跟踪鼠标。可用 `hermes --native` 试用一次。 |
| `display.turn_completion_explainer` | `true` | 说明回合为何没有正常的文本回复。 |
| `display.user_message_preview.first_lines` | `2` | 缩略用户消息时保留的开头行数。 |
| `display.user_message_preview.last_lines` | `2` | 缩略用户消息时保留的末尾行数。 |
| `paste_collapse_char_threshold` | `10000` | 终端中粘贴内容达到此字符数时，会变为文件引用，而不是以文本形式保留在输入框中。`0` 表示关闭此检查。 |
| `paste_collapse_threshold` | `50` | 按行数进行的同一检查。`0` 表示关闭。 |
| `paste_collapse_threshold_fallback` | `50` | 用于不支持括号粘贴（bracketed paste）的终端的行数检查。`0` 表示关闭。 |

## 消息与网关行为

| 设置 | 默认值 | 用途 |
|---|---|---|
| `discord.approval_mentions` | `false` | 在共享频道请求审批时提及获准用户。 |
| `discord.server_actions` | `""` | 用列表或逗号分隔的名称限制服务器操作。空值允许机器人权限及意图范围内的所有操作。 |
| `mattermost.free_response_channels` | `""` | 无需提及机器人的频道 ID，用逗号分隔。 |
| `mattermost.require_mention` | `true` | 在例外列表以外的频道中，需先提及机器人才会回复。 |
| `telegram.extra.rich_messages` | `false` | 在支持的客户端上使用富文本消息。 |
| `telegram.extra.rich_drafts` | `false` | 私聊中使用实验性富文本草稿预览。 |
| `telegram.extra.allow_cjk_rich_messages` | `false` | 客户端能正确显示时允许中日韩文本使用富文本格式。 |
| `telegram.extra.attachment_admission` | `false` | 可选启用的入站 Telegram 附件准入门：被拒绝的附件会在会话记录中标注，且不会被下载、缓存或注入模型上下文。 |
| `telegram.extra.attachment_admit_exts` | `""` | 准入门开启时被允许的扩展名及 `type/` MIME 前缀（逗号或空格分隔，例如 `pdf, png, text/`）。开启且列表为空时拒绝所有附件。 |
| `gateway.restart_loop_guard.window_seconds` | `60` | 将连续重启计为一组的最小时间窗口（秒）。 |
| `gateway.restart_loop_guard.max_gap_seconds` | `300` | 连续重启之间的最大间隔（秒），不小于上述窗口。频繁重启可暂停自动恢复，但不阻止接收消息。 |
| `gateway.scale_to_zero.idle_timeout_minutes` | `2` | 允许按需退出的网关在闲置多少分钟后退出。非正数或非有限值采用默认值。 |
| `dashboard.compute_host_heartbeat_secs` | `15` | 隔离的仪表盘计算进程的心跳间隔（秒）。 |
| `dashboard.compute_host_respawn_max` | `3` | 隔离计算进程的重启次数上限。 |

## 模型、连接与语音

| 设置 | 默认值 | 用途 |
|---|---|---|
| `local_runtime.models_max` | `4` | 本地路由器的常驻模型上限，运行时还会考虑可用内存。 |
| `local_runtime.port` | `0` | 托管本地服务器端口。0 在启动时选择可用端口。 |
| `mcp.auto_reload_on_config_change` | `true` | 经典命令行界面自动重新加载已更改的 MCP 连接。关闭后用 `/reload mcp`。 |
| `mcp_discovery_timeout` | `1.5` | 交互式启动等待 MCP 发现的秒数，不是工具执行超时。 |
| `mcp_single_query_discovery_timeout` | `15.0` | 单次查询等待 MCP 发现的秒数，让较慢的服务器有时间就绪。 |
| `moa.active_preset` | `""` | 当前选定的混合智能体预设。 |
| `moa.save_traces` | `false` | 保存混合智能体调用记录，应作为私人对话数据保管。 |
| `moa.trace_dir` | `""` | 更改记录目录，默认位于智能体主目录的 `moa-traces` 下。 |
| `models_dev.url` | `""` | 覆盖 models.dev 元数据源。空值使用 `https://models.dev/api.json`。 |
| `wake_word.sherpa.model_dir` | `""` | Sherpa 唤醒词模型目录。空值允许下载默认模型。 |
| `x_search.reasoning_effort` | `null` | 覆盖 X 搜索的推理强度。空值保留模型默认设置。 |

## 存储与诊断

| 设置 | 默认值 | 用途 |
|---|---|---|
| `context.memory_trim.enabled` | `true` | 允许定期尝试将空闲进程内存归还操作系统。 |
| `context.memory_trim.cooldown_seconds` | `60.0` | 常规内存回收尝试之间的最小秒数。 |
| `context.memory_trim.info_log_min_delta_mb` | `0.0` | 内存变化低于此 MiB 数时省略信息日志。 |
| `context.memory_trim.log_every_n` | `1` | 每隔 N 次记录一次常规内存回收；强制回收另计。 |
| `database.journal_size_limit` | `null` | SQLite 日志大小上限（字节）。空值保留常规数据库策略。 |
| `database.wal_autocheckpoint` | `null` | 触发自动检查点的 WAL 页数。空值保留常规策略。 |
| `doctor.live_probe_timeout` | `10` | `hermes doctor --live` 每次真实服务探测的超时秒数。 |
| `logging.level` | `"INFO"` | 写入 `agent.log` 的最低日志级别。 |
| `logging.max_size_mb` | `5` | 每个日志文件触发轮换的大小（MiB）。 |
| `logging.backup_count` | `3` | 保留的旧日志文件数。 |
| `monitoring.gateway_health_export.metrics_enabled` | `true` | 配置网关健康导出后包含指标。 |
| `monitoring.gateway_health_export.diagnostic_events_enabled` | `true` | 在已配置的导出中包含诊断事件。 |
| `monitoring.gateway_health_export.warning_error_events_enabled` | `true` | 在已配置的导出中包含警告和错误事件。 |
| `monitoring.gateway_health_export.export_interval_seconds` | `60` | 指标导出的间隔（秒）。 |
| `monitoring.gateway_health_export.logs_export_interval_seconds` | `5` | 日志导出的间隔（秒）。 |
| `monitoring.gateway_health_export.resource_attributes.deployment.environment.name` | `"production"` | 部署环境标签。`resource_attributes` 下使用字面键 `deployment.environment.name`。 |
| `monitoring.gateway_health_export.resource_attributes.service.name` | `"hermes-gateway"` | 服务标签。`resource_attributes` 下使用字面键 `service.name`。 |
| `telemetry.shared_metrics.endpoint` | `"https://telemetry.nousresearch.com/v1/telemetry"` | 启用共享指标后使用的目标地址。设置地址不代表同意共享指标。 |

## 指令文件与凭据库

| 设置 | 默认值 | 用途 |
|---|---|---|
| `security.acked_advisories` | `[]` | 已确认的通知 ID。确认不代表问题已解决。 |
| `security.protected_instruction_files` | `true` | 文件工具修改受保护的指令文件时请求审批。 |
| `security.protected_instruction_extra_patterns` | `[]` | 额外保护的指令文件名模式，例如 `*.mdc`。 |
| `vault.bitwarden.binary_path` | `""` | `bw` 的绝对路径。空值在 `PATH` 中查找。 |
| `vault.onepassword.binary_path` | `""` | `op` 的绝对路径。空值在 `PATH` 中查找。 |
