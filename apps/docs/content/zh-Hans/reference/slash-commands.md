---
sidebar_position: 2
title: "斜杠命令参考"
description: "交互式 CLI 和消息平台斜杠命令完整参考"
---

# 斜杠命令参考

Hermes 有两个斜杠命令入口，均由 `hermes_cli/commands.py` 中的中央 `COMMAND_REGISTRY` 驱动：

- **交互式 CLI 斜杠命令** — 由 `cli.py` 分发，支持从注册表自动补全
- **消息平台斜杠命令** — 由 `gateway/run.py` 分发，帮助文本和平台菜单均从注册表生成

已安装的 skill（技能）也会在两个入口以动态斜杠命令的形式暴露。（`/plan` 曾是其中之一；它现在是内置命令 — 见下方 Session 表。）

## 权限与管理员/用户分级

每个支持按用户白名单的消息平台（Telegram、Discord、Slack、Matrix、Mattermost、Signal 等）都支持两级斜杠命令分级：**管理员**可使用所有已注册命令，**普通用户**只能使用你在 `user_allowed_commands` 中列出的命令（以及始终允许的 `/help` 和 `/whoami`）。在 `~/.hermes/gateway-config.yaml` 中对应平台的 `extra:` 块内配置 `allow_admin_from` 和 `user_allowed_commands`（以及群组等效项 `group_allow_admin_from` / `group_user_allowed_commands`）。

各平台文档中有示例——结构在各平台间完全一致：

- [Telegram](../user-guide/messaging/telegram.md#slash-command-access-control)
- [Discord](../user-guide/messaging/discord.md)
- [Slack](../user-guide/messaging/slack.md)
- [Matrix](../user-guide/messaging/matrix.md)
- [Mattermost](../user-guide/messaging/mattermost.md)
- [Signal](../user-guide/messaging/signal.md)

如果某个作用域未设置 `allow_admin_from`，该作用域将保持不受限的向后兼容模式——所有允许的用户均可运行所有命令。

## 交互式 CLI 斜杠命令

在 CLI 中输入 `/` 可打开自动补全菜单。内置命令不区分大小写。

### 会话

| 命令 | 描述 |
|---------|-------------|
| `/new [name]`（别名：`/reset`） | 开始新会话（全新会话 ID + 历史记录）。可选的 `[name]` 设置初始会话标题——例如 `/new my-experiment` 打开一个已命名为 `my-experiment` 的新会话，便于之后用 `/resume` 查找。追加 `now`、`--yes` 或 `-y` 可跳过确认弹窗——例如 `/reset now`、`/new --yes my-experiment`。 |
| `/clear` | 清屏并开始新会话 |
| `/history` | 显示对话历史 |
| `/save <json\|md\|html> [文件名] [redact]` | 将当前会话导出为 JSON 快照、Markdown 记录或独立的 HTML 页面（也接受别名 `markdown` 和 `snapshot`）。`redact` 会在写入前清除 API 密钥、令牌和凭据，且始终放在可选文件名之后的最后一位：`/save md notes.md redact`。即使会话运行在远程机器上，文件也写在你自己的机器上（不支持 `session.export` 的旧版 Hermes 只能在其自身主机上保存默认命名的 JSON）。CLI 和 TUI：指定的文件名相对于当前目录解析，否则自动命名并保存在 `~/.hermes/sessions/saved/` 下。Desktop 会打开保存对话框（如提供文件名则预先填入）。直接输入 `/save` 在经典 CLI 中显示用法，在 TUI 和 Desktop 中保存为 JSON。 |
| `/retry` | 重试最后一条消息（重新发送给 agent） |
| `/undo` | 移除最后一轮用户/助手对话 |
| `/title` | 为当前会话设置标题（用法：/title My Session Name） |
| `/compress [here [N] \| focus topic \| --preview]` | 手动压缩对话上下文（刷新记忆 + 摘要）。`/compress here [N]` 摘要除最近 N 轮交流（默认 2）以外的全部内容，最近的交流原样保留——由你自己选择压缩边界。可选的焦点主题可缩小完整摘要保留的范围。`/compress --preview`（或 `--dry-run`）只显示将被压缩的内容，不改变对话。 |
| `/rollback` | 列出或恢复文件系统检查点（用法：/rollback [number]） |
| `/backup` | **仅限 CLI。** 状态快照与智能体归档的统一入口：`snapshot`、`export`、`import`（见下）。单独的 `/backup` 列出这三种用法。Desktop 通过自己的文件对话框运行 `/backup export [profile]` 和 `/backup import`；在 Desktop 中，单独的 `/backup` 或 `/backup snapshot` 会显示这两种用法。 |
| `/backup snapshot [create\|restore <id>\|prune]` | **仅限 CLI。** 创建或恢复 Hermes 配置/状态的快照。`create [label]` 保存快照，`restore <id>` 回滚到该快照，`prune [N]` 删除旧快照，不带参数则列出所有快照。在经典 `hermes chat` 中，恢复会先关闭本地读取句柄、排空本地 Gateway，再离线恢复并重新连接：快照中仍有当前会话时载入恢复后的历史，否则创建新会话。多路复用中的非启动智能体仅暂停并重新挂载自身，不重启其他智能体；恢复启动智能体则会排空整个 Gateway。底层恢复仍保留独占维护门禁和 SQLite 安全检查，无法释放的占用仍会阻止恢复。 |
| `/stop` | 终止所有正在运行的后台进程 |
| `/queue <prompt>`（别名：`/q`） | 将 prompt（提示词）加入队列等待下一轮处理（不会中断当前 agent 响应）。在 CLI 中，不带参数的 `/queue` 列出待处理队列；`/queue list`、`/queue edit N <新 prompt>`、`/queue rm N`、`/queue move A B` 和 `/queue clear` 可在发送前查看和管理队列中的 prompt。以管理关键词开头的 prompt 可用 `/queue add <prompt>` 强制入队。在 gateway 会话中，运行期间排队的 prompt 存放在该会话的共享队列里：`list`/`rm`/`edit`/`clear` 作用于其中的所有 prompt（包括其他窗口排入的），而 gateway 持有的 prompt 会按顺序运行，因此拒绝 `move`。 |
| `/discard <admission_id>` | 丢弃 gateway 在重启中丢失的一轮，不重新运行它，使你后续的 prompt 可以运行。Hermes 因丢失的轮次暂停时会打印该 id；该轮被记录为已中断。 |
| `/steer <prompt>` | 在**下一次工具调用之后**向 agent 注入一条中途说明——不中断、不产生新的用户轮次。当前工具完成后，该文本会追加到最后一条工具结果的内容中，在不打断当前工具调用循环的情况下为 agent 提供新上下文。可用于在任务进行中调整方向（例如在 agent 运行测试时说"专注于 auth 模块"）。 |
| `/goal <text>` | 设置一个持续目标，Hermes 将跨轮次持续推进——这是我们对 Ralph loop 的实现。每轮结束后，辅助裁判模型会判断目标是否完成；若未完成，Hermes 自动继续。子命令：`/goal status`、`/goal show`（显示完成契约）、`/goal pause`、`/goal resume [N]` / `/goal continue [N]`（暂停后开始新一轮 N 次轮次；不带 N 时沿用目标自身的预算）、`/goal clear`；`/goal draft <text>` 起草完成契约并设置目标；`/goal gate add <cmd>` 添加必须先通过的质量门禁；`/goal wait <pid>` 让循环等待后台进程退出，`/goal unwait` 立即恢复。目标文本以控制词开头时使用 `/goal -- <text>`。预算默认为 250 轮（`goals.max_turns`）；任何真实用户消息都会抢占继续循环，状态在 `/resume` 后保留。完整说明见 [持续目标](../user-guide/features/goals.md)。 |
| `/goal add <text>` | 在循环进行中向活动目标追加一个用户自定义条件。继续 prompt 会将所有子目标原文呈现给 agent，裁判也会将其纳入 DONE/CONTINUE 判断——因此只有原始目标**和**所有子目标都满足时，目标才会被标记为完成。子命令：`/goal subgoals`（列出）、`/goal remove <N>`、`/goal remove all`。需要有活动的 `/goal`。 |
| `/loop [interval] <prompt> [--times N] [--forever] [--later] [--until <condition>]` | 在**当前会话**中按周期重复运行一条 prompt（或另一条斜杠命令）——固定间隔（`/loop 5m check the deploy`；也支持 `1.5h`、`10min`、`2hours`、`1d` 等写法），未给间隔时由 agent 自行决定节奏。`--times N` 限制运行次数（默认上限 100 次，`loops.max_ticks`）；`--forever` 取消上限；`--later` 让第一次运行等待一个间隔而不是立即触发；`--until <condition>` 让辅助裁判在条件满足时停止循环。`/loop 10m <prompt> --later --forever` 即旧的 `/heartbeat every 10m <prompt>`。子命令：`/loop status`、`/loop pause`、`/loop resume`、`/loop stop`（或 `off`）。见 [Loops](../user-guide/features/loops.md)。 |
| `/refine [focus]` | **立即**运行后台 memory/skill 自我改进复盘，而不是等待自动的轮后触发。可选的焦点文本引导复盘方向（例如 `/refine save the deploy workflow as a skill`）。在后台分支中针对对话快照运行——实时会话和 prompt 缓存不受影响；完成后报告结果。 |
| `/review [instructions]` | 派生一个独立的、拥有完整权限的审查子智能体，审查刚讨论的工作——PR、代码、文档，或最近 10 条聊天消息中提到的任何产物。它在后台调查（打开 PR、阅读 diff、运行代码），完整审查结果作为后台子智能体完成消息回到本会话，供主 agent 处理。可在 config.yaml 中通过 `auxiliary.review` 指定专用审查模型（默认使用主模型）。见 [子智能体委派](../user-guide/features/delegation.md#the-review-command)。 |
| `/moa <prompt>` | 用默认的 [Mixture of Agents](../user-guide/features/mixture-of-agents.md) 预设运行单条 prompt，然后恢复当前模型。一次性操作——不改变会话模型。 |
| `/context [all]`（别名：`/ctx`） | 可视化上下文窗口分布。在 CLI/TUI 中：5×20 字形方格（每格约占模型窗口的 1%），以及按类别估算的表格——系统 prompt、工具定义、规则、skill 索引、MCP、子智能体、memory、对话——与剩余空间对比。在消息平台中：用量仪表、自动压缩阈值/余量、压缩统计、累计吞吐量，以及同样的纯文本类别表。在 CLI、消息平台以及计算主机上的 TUI/Desktop 会话中，输出末尾会列出每个**上下文文件**（.hermes.md、AGENTS.md 链、CLAUDE.md、.cursorrules + .cursor/rules/*.mdc、SOUL.md）的 token 估算及其状态：已加载、超出 `context_file_max_chars` 被截断、被更高优先级的上下文类型遮蔽、被注入扫描拦截、为空/不可读、因解析到项目之外（或受保护文件）而跳过，或被安装目录保护屏蔽——这回答了“为什么我的 CLAUDE.md 被忽略了？”。`/context all` 追加按 skill 和按工具集的开销明细（索引开销与 SKILL.md 加载开销；每个工具集的 schema token）。只读且在本地计算——不调用 LLM，不影响 prompt 缓存。 |
| `/resume [name]` | 恢复之前命名的会话 |
| `/redraw` | 强制完整重绘 UI（在 tmux 调整大小、鼠标选择产生残影等导致终端错位后恢复）。 |
| `/status` | 显示会话信息——模型、提供商、智能体、会话 ID、工作目录、标题、创建/更新时间戳、token 总量、agent 运行状态——随后显示本地**会话摘要**块（近期用户/助手轮次数、工具结果数、最常用工具、最近访问的文件、最新用户 prompt 和最新助手回复）。摘要从内存中的对话本地计算，不调用 LLM，不影响 prompt 缓存。 |
| `/agents`（别名：`/tasks`） | 显示当前会话中的活动 agent 和运行中的任务。 |
| `/bg <prompt>` | 在独立的后台会话中运行 prompt。agent 独立处理你的 prompt——当前会话保持空闲可继续其他工作。任务完成后结果以面板形式显示。见 [CLI 后台会话](../user-guide/cli.mdx#background-sessions)。 |
| `/btw <question>` | 在不打断当前工作的情况下，就**当前对话**提出一个快速的顺带问题。由一次一次性辅助 LLM 调用根据对话快照作答——实时会话的历史和提示缓存不受影响，当前回合继续运行。需要全新上下文的独立任务请使用 `/bg`。 |
| `/branch [name]`（别名：`/fork`） | 分支当前会话（探索不同路径） |
| `/prompt`（别名：`/compose`） | 在 `$EDITOR` 中（Markdown 格式）编写下一条 prompt，而不是使用行内输入——适合较长、多行或需要精心排版的 prompt。 |
| `/rewind [N \| fork N]` | **回溯**（经典 CLI；在空闲且为空的输入框中按 `Esc`、`Esc` 也可：第一次会显示 `esc again to edit previous message`）。打开对话记录浏览器，以反色高亮选中最近一条 prompt：`←`/`→`（`h`/`l`）选择 prompt，`↑`/`↓`（`k`/`j`）和 `PgUp`/`PgDn` 滚动。`Enter` 把它放回输入框编辑：发送编辑后的内容会把会话截回该 prompt 之前（之后的消息被归档，与 `/undo` 相同）并发送新文本；用 `Esc Esc`、`Ctrl+C` 或空提交取消则不删除任何内容。`f` 改为分叉：创建一个只包含该 prompt 之前历史的新分支会话，并预填该 prompt（不发送）；原会话保持不变。`Esc` 或 `q` 关闭。`/rewind N` 直接编辑第 N 条 prompt，`/rewind fork N` 在其之前分叉。 |
| `/diff [staged\|all\|session] [--stat] [path...]` | 显示工作目录中的 git 变更。默认：未暂存的变更加未跟踪文件。`staged` 显示已暂存待提交的内容，`all` 显示自 HEAD 以来的全部变更，`session` 显示 Hermes 在此处所做全部变更的累计 diff（从最早保留的检查点基线开始——需启用检查点；与 `/rollback diff <N>` 互补）。`--stat` 只打印变更文件摘要；路径参数限制 diff 范围。 |
| `/worktree [new [--anyway] [name]\|list\|prune [--dry-run]]` | **仅限 CLI。** 在会话中查看、创建或清理隔离的 git worktree。单独的 `/worktree` 显示当前 worktree；`/worktree list` 列出仓库的 worktree；`/worktree prune` 删除安全的（干净且已合并的）树和已完全合并的本地分支，绝不删除本会话正在使用的树，`--dry-run` 预览将删除的内容；`/worktree new [name]` 在 `.worktrees/` 下创建 worktree（从刚获取的远程最新提交分出，遵循 `worktree_sync`），并把会话的终端和文件工具切换到其中。磁盘几乎已满时会拒绝创建（见 `worktree_min_free_gb`）；`--anyway` 强制创建。命名的树使用你的名称（`hermes/<name>` 分支）；未命名的获得随机的 `hermes-<id>`。退出时，有未提交或未推送改动的树会触发保留 / 归档 / 删除的询问——与 `hermes -w` 的生命周期相同。见 [Git Worktrees](../user-guide/git-worktrees.md)。 |
| `/journey [list\|delete <id>\|edit <id>]`（别名：`/learning`、`/memory-graph`） | 打开已学习 skill 和 memory 的学习历程时间线。可在经典 CLI、TUI 浮层以及桌面应用（Star Map 面板）中使用。消息平台不可用。见 [Learning Journey](../user-guide/features/memory.md#learning-journey-journey)。 |
| `/handoff <platform>` | **仅限 CLI。** 将当前会话移交给消息平台（Telegram、Discord、Slack、WhatsApp、Signal、Matrix）。gateway 立即接管，在支持线程的平台上创建新线程（Telegram 话题、Discord 文字频道线程、Slack 和 Matrix 消息锚定线程），将目标重新绑定到你的 CLI session_id 以重放完整的角色感知转录，并伪造一条合成用户轮次让 agent 确认已在新位置工作。成功后 CLI 干净退出并提示 `/resume`；随时可用 `/resume <title>` 在本地恢复。轮次进行中拒绝执行。需要 gateway 正在运行且目标平台已配置 home 频道（从目标聊天中执行 `/sethome`）。见 [跨平台移交](../user-guide/sessions.mdx#cross-platform-handoff)。 |

### 配置

| 命令 | 描述 |
|---------|-------------|
| `/config` | 显示当前配置 |
| `/model [model-name]` | 显示或更改当前模型。支持：`/model claude-sonnet-4`、`/model provider:model`（切换提供商）、`/model custom:model`（自定义端点）、`/model custom:name:model`（命名自定义提供商）、`/model custom`（从端点自动检测）、`--reasoning <level>`（在同一步、同一作用域下设置推理强度：`none`、`minimal` … `ultra`；选择器在选完模型后会多出一步推理强度选择，目录标记为无推理控制的路线会跳过该步），以及用户自定义别名（`/model fav`、`/model grok`——见[自定义模型别名](#custom-model-aliases)）。使用 `--global` 将更改持久化到 config.yaml。**注意：** `/model` 只能在已配置的提供商之间切换。如需添加新提供商，请退出会话后在终端运行 `hermes model`。 |
| `/model --runtime [auto\|codex_app_server\|on\|off]` | 切换 OpenAI/Codex 模型的可选 [Codex app-server runtime](../user-guide/features/codex-app-server-runtime)。`auto`（默认）使用 Hermes 标准 chat completions；`codex_app_server` 将轮次交给 `codex app-server` 子进程，支持原生 shell、apply_patch、ChatGPT 订阅认证和迁移的 Codex 插件。下次会话生效。 |
| `/personality` | 设置预定义的 personality（人格） |
| `/verbose` | 循环切换工具进度显示：off → new → all → verbose。可通过配置[为消息平台启用](#notes)。 |
| `/fast [normal\|fast\|auto\|cold\|ultrafast\|status] [--global]` | 快速模式——OpenAI Priority Processing / Anthropic Fast Mode。`fast` = 每个请求；`auto` = 仅每轮前 `agent.fast_auto_seconds`（默认 60 秒）内的请求；`cold` = 仅会话第一轮中的同一时间窗口；`ultrafast`（简写 `ultra`）= OpenAI Ultrafast，仅在支持的 OpenAI 模型上提供。默认 `normal`（关闭）。更改作用于当前会话；加 `--global` 保存到 `config.yaml`。见 [快速模式](../user-guide/configuration.mdx#fast-mode)。 |
| `/reasoning` | 管理推理力度和显示（用法：/reasoning [level\|show\|hide]） |
| `/skin` | 显示或更改显示皮肤/主题 |
| `/statusbar`（别名：`/sb`） | 切换上下文/模型状态栏的显示与隐藏 |
| `/voice [on\|off\|tts\|status]` | 切换 CLI 语音模式和语音播放。录音使用 `voice.record_key`（默认：`Ctrl+B`）。 |
| `/yolo` | 切换 YOLO 模式——跳过所有危险命令审批提示。 |
| `/footer [on\|off\|status]` | 切换最终回复中的 gateway 运行时元数据页脚（显示模型、工具调用次数、耗时）。 |
| `/busy [queue\|steer\|interrupt\|status]` | 控制 Hermes 工作时发送消息的行为——将新消息加入队列、中途引导，或立即中断。支持 CLI 和消息 gateway。 |
| `/autoprune [on\|off\|later\|status]` | 决定是否自动清理旧的已结束 session（默认关闭）。当 `state.db` 所在磁盘空间不足时 Hermes 会询问一次；`on`/`off` 保存 `sessions.auto_prune` 并不再询问，`later` 一周后再提醒。支持 CLI、TUI、Desktop 和消息 gateway（Slack 上用 `/hermes autoprune`）。 |
| `/backup export [profile] [-o out.tar.gz]` | **仅限 CLI。** 将智能体打包成可分享的 `.tar.gz`——skill、memory、人格、定时任务、插件、设置，以及（从桌面应用导出时）主题和布局。凭据（`auth.json`、`.env`）会被剥离。默认导出当前智能体，归档通常位于默认 Hermes 主目录下的 `profile-exports/<name>-<timestamp>.tar.gz`。备用路径见[智能体命令](./profile-commands.md)。与 `hermes profile export` 生成的归档相同；如需带版本、可更新的分享方式，请改用[智能体分发](../user-guide/profile-distributions.md)。 |
| `/backup import <archive.tar.gz> [--name <name>]` | **仅限 CLI。** 将智能体归档安装为新智能体，除非指定 `--name`，否则从归档推断名称。拒绝覆盖已有智能体，且不能导入为 `default`。名称可用时会创建 shell 包装命令。见[导出和导入智能体文件](../user-guide/profile-distributions.md#export-and-import-a-profile-file)。 |
| `/approvals [manual\|smart\|off]` | 显示或设置持久的危险命令审批模式。 |
| `/timestamps [on\|off\|status]`（别名：`/ts`） | 仅限 CLI：切换消息和 `/history` 中的 `[HH:MM]` 时间戳。 |
| `/wake [on\|off\|status]` | 仅限 CLI：切换“Hey Hermes”唤醒词监听。 |
| `/statusbar indicator [kaomoji\|emoji\|unicode\|ascii]` | 仅限 CLI：选择 TUI 忙碌指示器样式。 |

### 工具与 Skill

| 命令 | 描述 |
|---------|-------------|
| `/tools [list\|disable\|enable] [name...]` | 管理工具：列出可用工具，或为当前会话禁用/启用特定工具。禁用工具会将其从 agent 工具集中移除并触发会话重置。 |
| `/toolsets` | 列出可用工具集 |
| `/mcp` | 仅限 CLI。打开交互式 MCP 服务器选择器，查看已配置的 MCP 服务器和插件 MCP 服务器，实时开关单个工具（无需重连），重新连接、启用/禁用，或对 OAuth 服务器进行认证/取消认证。 |
| `/browser [connect\|disconnect\|status]` | 管理本地 Chromium 系浏览器的 CDP 连接。`connect` 将浏览器工具附加到正在运行的 Chrome、Brave、Chromium 或 Edge 实例（默认：`http://127.0.0.1:9222`）。`disconnect` 断开连接。`status` 显示当前连接状态。若未检测到调试器，则自动启动支持的 Chromium 系浏览器。 |
| `/skills` | 从在线注册表搜索、安装、检查或管理 skill |
| `/memory [pending\|approve\|reject\|approval] [id\|all\|on\|off]` | 审核由写入审批门控（`memory.write_approval`）暂存的待处理 memory 写入：`/memory approve <id\|all>`、`/memory reject <id\|all>`，并用 `/memory approval on\|off` 切换该门控。见 [Memory 功能](../user-guide/features/memory.md)。 |
| `/bundles` | 列出已配置的 skill bundle——即一次预加载多个 skill 的 `/<name>` 斜杠别名。在 `~/.hermes/config.yaml` 的 `bundles:` 下配置。见 [Skills 功能](../user-guide/features/skills.md)。 |
| `/learn <what to learn from>` | 从你描述的任何内容中提炼可复用的 skill——一个目录、一个 URL、你刚带 agent 走过的工作流程，或粘贴的笔记。开放式：agent 用自己的工具收集来源，并按内部编写规范撰写 `SKILL.md`。可在 CLI、消息 gateway、TUI 和仪表盘的 Skills 页面中使用。 |
| `/init [notes]` | 扫描仓库后生成或更新 `AGENTS.md` 项目说明。agent 用只读工具检查清单文件、目录结构和工具链配置，然后写出简洁的 `AGENTS.md`——若已存在，则合并更新并保留你的内容。可选的 notes 用于引导侧重点。可在 CLI、消息 gateway 和 TUI 中使用。 |
| `/cron` | 管理定时任务（列出、添加/创建、编辑、暂停、恢复、运行、删除） |
| `/suggestions [accept <id> [confirm <code>]\|dismiss <id>\|catalog\|clear]`（别名：`/suggest`） | 审核建议的自动化。使用 `/suggestions` 列出待处理建议及其 id，`/suggestions accept <id>` 显示确切的指令、计划和投递目标，`/suggestions accept <id> confirm <code>` 才创建任务；操作只接受 id，不接受会变动的列表序号，`/suggestions dismiss <id>` 拒绝单条建议，`/suggestions catalog` 添加精选起步自动化，`/suggestions clear` 清理已解决的建议记录。被接受的任务会保留当前表面作为投递来源。请复制预览中的完整命令，在同一聊天或会话串中发送。 |
| `/blueprint [name] [slot=value ...]`（别名：`/bp`） | 通过 blueprint 模板设置自动化。裸 `/blueprint` 列出目录；`/blueprint <name>` 会在下一次 agent 轮次启动引导式填槽流程；`/blueprint <name> slot=value ...` 直接创建任务。 |
| `/curator` | 后台 skill 维护——`status`、`run`、`pin`、`archive`。见 [Curator](../user-guide/features/curator.md)。 |
| `/kanban <action>` | 无需离开聊天即可操作多智能体、多项目协作看板。完整的 `hermes kanban` 命令面均可用：`/kanban list`、`/kanban show t_abc`、`/kanban create "title" --assignee X`、`/kanban comment t_abc "text"`、`/kanban unblock t_abc`、`/kanban dispatch` 等。支持多看板：`/kanban boards list`、`/kanban boards create <slug>`、`/kanban boards switch <slug>`、`/kanban --board <slug> <action>`。见 [Kanban 斜杠命令](../user-guide/features/kanban.md#kanban-slash-command)。 |
| `/reload mcp` | 从 config.yaml 重新加载 MCP 服务器 |
| `/reload skills` | 重新扫描 `~/.hermes/skills/` 以发现新安装或已删除的 skill |
| `/reload` | 将 `.env` 变量重新加载到运行中的会话（无需重启即可获取新 API 密钥） |
| `/plugins` | 列出已安装的插件及其状态 |
| `/pet [toggle\|list\|scale <n>\|hatch <description>\|<slug>]` | 切换或领养一个 [petdex](../user-guide/features/pets.md) 吉祥物。`/pet` 切换面板，`/pet list` 显示已安装的宠物，`/pet <slug>` 领养指定宠物，`/pet scale <n>` 调整宠物在所有界面中的大小（保存为 `display.pet.scale`），`/pet hatch <description>` 使用已配置的图像后端（OpenRouter / Nous Portal）根据文字描述生成全新的 petdex 宠物。 |

### 信息

| 命令 | 描述 |
|---------|-------------|
| `/help` | 显示帮助信息 |
| `/version` | 显示 Hermes Agent 版本、构建及环境信息。 |
| `/usage [reset [--force]]` | 显示 token 用量、费用明细、会话时长，以及——当活动提供商支持时——从提供商 API 实时拉取的**账户限额**部分，包含剩余配额/积分/套餐用量。 在 `openai-codex` 提供商上，`/usage reset` 兑换一次已储备的 ChatGPT 用量限额重置；若你的限额尚未用尽，Hermes 会拒绝，除非加上 `--force`。 |
| `/credits` | 显示你的 Nous 积分余额和充值跳转链接。 |
| `/billing` | Nous 的 CLI 终端计费流程——查看余额、购买积分并管理自动充值 / 月度限额。 |
| `/insights` | 显示用量洞察和分析（最近 30 天） |
| `/platforms [list\|pause <name>\|resume <name>]` | 单独的 `/platforms`（或 `list`）在所有界面上显示消息平台状态。在聊天中，`pause <name>` 停止一个已经失败的适配器的重连监视，`resume <name>` 将其重新排队；二者都不作用于已连接的适配器。在 CLI 和 TUI 中，`pause`/`resume` 会提示你到消息聊天中使用。 |
| `/paste` | 附加剪贴板图片 |
| `/copy [number]` | 将最后一条助手回复复制到剪贴板（或用数字指定倒数第 N 条）。仅限 CLI。 |
| `/image <path>` | 为下一条 prompt 附加本地图片文件。 |
| `/debug [upload\|nous upload\|local]` | 调试报告。单独的 `/debug` 只显示隐私说明，不上传任何内容；`/debug upload` 上传到公开粘贴服务并返回可分享链接；`/debug nous upload` 上传到 Nous 内部存储（仅限经典 CLI：消息平台、TUI 和桌面应用会拒绝，并提示改用 `hermes debug share --nous` 或 Desktop 的“发送诊断信息”）；`/debug local` 只打印报告，不上传。消息平台中也可用。 |
| `/profile` | 显示活动智能体名称和主目录 |
| `/palette` | 打开模糊搜索命令面板（也可按 **Ctrl+P**）——输入以筛选所有命令和 skill，↑/↓ 移动，Enter 将所选命令插入输入框（绝不自动运行），Esc 取消。匹配优先按命令名排序，因此简短的查询依然精确。 |
| `/login` | 使用 Nous 账户登录。在轮次之外运行：授权链接和验证码会发送到会话中，你在浏览器中批准后登录完成。 |

### 退出

| 命令 | 描述 |
|---------|-------------|
| `/quit` | 退出 CLI（也可用：`/exit`）。关于 `/q` 请参见上方 `/queue` 的说明。传入 `--delete`（或 `-d`）——例如 `/exit --delete`——可在退出前永久删除当前会话的 SQLite 历史记录和磁盘上的转录文件。适用于隐私敏感或一次性任务。 |

### 动态 CLI 斜杠命令

| 命令 | 描述 |
|---------|-------------|
| `/<skill-name>` | 将任意已安装的 skill 作为按需命令加载。示例：`/arxiv`、`/github`、`/pdf`。 |
| `/skills ...` | 从注册表和官方可选 skill 目录搜索、浏览、检查、安装、审计、发布和配置 skill。 |

### 快捷命令

用户自定义快捷命令将一个短斜杠命令映射到 shell 命令或另一个斜杠命令。在 `~/.hermes/config.yaml` 中配置：

```yaml
quick_commands:
  status:
    type: exec
    command: systemctl status hermes-agent
  deploy:
    type: exec
    command: scripts/deploy.sh
  inbox:
    type: alias
    target: /gmail unread
```

然后在 CLI 或消息平台中输入 `/status`、`/deploy` 或 `/inbox`。快捷命令在分发时解析，可能不会出现在所有内置自动补全/帮助表中。

不支持将纯字符串 prompt 快捷方式作为快捷命令。较长的可复用 prompt 请放入 skill，或使用 `type: alias` 指向现有斜杠命令。

### 自定义模型别名

为常用模型定义自己的短名称，然后在 CLI 或任意消息平台中通过 `/model <alias>` 调用。别名在两者中的行为完全一致，支持仅会话（默认）和 `--global` 切换。

支持两种配置格式：

**完整格式** — 固定精确的模型、提供商，以及可选的 base URL。写入 `~/.hermes/config.yaml`：

```yaml
model_aliases:
  fav:
    model: claude-sonnet-4.6
    provider: anthropic
  grok:
    model: grok-4
    provider: x-ai
  ollama-qwen:
    model: qwen3-coder:30b
    provider: custom
    base_url: http://localhost:11434/v1
```

**简短格式** — 用一个字符串表示 `provider/model`。无需编辑 YAML，直接从 shell 设置：

```bash
hermes config set model.aliases.fav anthropic/claude-opus-4.6
hermes config set model.aliases.grok x-ai/grok-4
```

然后在聊天中：

```
/model fav            # 仅当前会话
/model grok --global  # 同时将当前模型更改持久化到 config.yaml
```

用户别名优先于内置短名称，因此将别名命名为 `sonnet`、`kimi`、`opus` 等会覆盖内置名称。别名名称不区分大小写。

### 别名解析

命令支持前缀匹配：输入 `/h` 解析为 `/help`，`/mod` 解析为 `/model`。当前缀有歧义（匹配多个命令）时，注册表顺序中的第一个匹配项优先。完整命令名和已注册别名始终优先于前缀匹配。

## 消息平台斜杠命令

消息 gateway 在 Telegram、Discord、Slack、WhatsApp、Signal、Email、Home Assistant 和 Teams 聊天中支持以下内置命令：

| 命令 | 描述 |
|---------|-------------|
| `/start` | 平台协议命令。许多聊天平台（Telegram、Discord 等）会在用户首次打开 bot 对话时自动发送 `/start`。Hermes 会静默确认这个 ping——不触发 agent 回复，也不消耗会话轮次——因此首次握手不会浪费一次对话。你也可以显式发送它来确认 gateway 可达。 |
| `/new` | 开始新对话。 |
| `/reset` | 重置对话历史。 |
| `/status` | 显示会话信息，随后显示本地**会话摘要**块（近期轮次数、最常用工具、访问的文件、最新 prompt + 回复）。 |
| `/stop` | 终止所有正在运行的后台进程并中断运行中的 agent。 |
| `/model [provider:model]` | 显示或更改模型。支持提供商切换（`/model zai:glm-5`）、自定义端点（`/model custom:model`）、命名自定义提供商（`/model custom:local:qwen`）、自动检测（`/model custom`），以及用户自定义别名（`/model fav`、`/model grok`——见[自定义模型别名](#custom-model-aliases)）。使用 `--global` 将更改持久化到 config.yaml；成功的 `--global` 选择（键入或选择器）还会清除本聊天的仅会话覆盖，因此网关重启后仅由 config.yaml 决定模型（设有 `channel_overrides` 模型的聊天会保留该覆盖，否则频道设置会优先于 config.yaml；CLI/TUI 则有意保留各自的会话固定，以便恢复时沿用该聊天所用的模型）。**注意：** `/model` 只能在已配置的提供商之间切换。如需添加新提供商或设置 API 密钥，请在终端（聊天会话外）运行 `hermes model`。 |
| `/model --runtime [auto\|codex_app_server\|on\|off]` | 切换可选的 [Codex app-server runtime](../user-guide/features/codex-app-server-runtime)。持久化到 config.yaml 中的 `model.openai_runtime` 并驱逐缓存的 agent，使下一条消息使用新 runtime。下次会话生效。 |
| `/personality [name]` | 为会话设置 personality 覆盖层。 |
| `/fast [normal\|fast\|auto\|cold\|ultrafast\|status] [--global]` | 快速模式——OpenAI Priority Processing / Anthropic Fast Mode。`auto`/`cold` 分别按轮次 / 按会话开启有界的快速窗口；`ultrafast`（`ultra`）在支持的模型上使用 OpenAI Ultrafast。`--global` 将模式保存到 `config.yaml`。 |
| `/retry` | 重试最后一条消息。 |
| `/undo` | 移除最后一轮对话。 |
| `/sethome` | 将当前聊天标记为该平台的 home 频道，用于消息投递。 |
| `/login` | 使用 Nous 账户登录。**仅限已配对的私信**——在群组、频道或广播类平台中 Hermes 会拒绝。在 Slack 上使用 `/hermes login`。 |
| `/discard` | 丢弃 Hermes 在重启中丢失的一轮，使本聊天中排队的消息重新开始运行。丢失的轮次不会重新运行（只有你知道是否要重新发送）；它被记录为已中断。Hermes 因丢失的轮次暂停对话时会提示此命令。在 Slack 上使用 `/hermes discard`。 |
| `/diff [staged\|all\|session] [--stat]` | 显示工作目录中的 git 变更（以代码块呈现，并按平台消息长度截断）。`session` 显示 Hermes 所做全部变更的累计 diff；`--stat` 只显示摘要。 |
| `/compress [here [N] \| focus topic \| --preview]` | 手动压缩对话上下文。`/compress here [N]` 原样保留最近 N 轮交流（默认 2），摘要其余部分。可选的焦点主题可缩小完整摘要保留的范围。`--preview`（或 `--dry-run`）只显示将发生的操作，不执行压缩。 |
| `/topic [off\|help\|session-id]` | **仅限 Telegram DM。** 管理用户自主的多会话话题模式。`/topic` 启用或显示状态；`/topic off` 禁用并清除绑定；`/topic help` 显示用法；在话题中执行 `/topic <session-id>` 可恢复之前的会话。见 [多会话 DM 模式](../user-guide/messaging/telegram.md#multi-session-dm-mode-topic)。 |
| `/save <json\|md\|html> [文件名] [redact]` | 将当前会话导出为 JSON、Markdown 或 HTML，并作为文档发送到聊天中。直接输入 `/save` 显示用法；`redact` 会先清除密钥等敏感信息。 |
| `/title [name]` | 设置或显示会话标题。 |
| `/resume [name]` | 恢复之前命名的会话。 |
| `/usage [reset [--force]]` | 显示 token 用量、估算费用明细（输入/输出）、上下文窗口状态、会话时长，以及——当活动提供商支持时——从提供商 API 实时拉取的**账户限额**部分，包含剩余配额/积分。 在 `openai-codex` 上，`/usage reset` 兑换一次已储备的用量限额重置（`--force` 在限额未用尽时也兑换）。 |
| `/credits` | 显示你的 Nous 积分余额，以及会在浏览器中打开 portal 计费页的充值链接。 |
| `/insights [days]` | 显示用量分析。 |
| `/reasoning [level\|show\|hide]` | 更改推理力度或切换推理显示。 |
| `/voice [on\|off\|tts\|join\|channel\|leave\|status]` | 控制聊天中的语音回复。`join`/`channel`/`leave` 管理 Discord 语音频道模式。 |
| `/rollback [number]` | 列出或恢复文件系统检查点。 |
| `/bg <prompt>` | 在独立的后台会话中运行 prompt。任务完成后结果投递回同一聊天。见 [消息平台后台会话](../user-guide/messaging/index.md#background-sessions)。 |
| `/btw <question>` | 在不打断当前对话的情况下，就当前对话提出顺带问题。根据对话快照作答；答案就绪后发送到聊天中。 |
| `/queue [<prompt>\|list\|edit N <prompt>\|rm N\|move A B\|clear]`（别名：`/q`） | 将 prompt 加入队列等待下一轮处理，不中断当前轮次。`list`、`edit N`、`rm N` 和 `clear` 管理已排队的 prompt；gateway 持有的 prompt 按顺序运行，因此拒绝 `move`。 |
| `/steer <prompt>` | 在下一次工具调用后注入一条消息，不中断——模型在下一次迭代时获取，而非作为新轮次。 |
| `/goal <text>` | 设置一个持续目标，Hermes 将跨轮次持续推进——这是我们对 Ralph loop 的实现。裁判模型在每轮后检查；若未完成，Hermes 自动继续，直到完成、你暂停/清除，或达到轮次预算（默认 250）。子命令：`/goal status`、`/goal show`、`/goal pause`、`/goal resume [N]` / `/goal continue [N]`（新一轮 N 次轮次；不带 N 时沿用目标的预算）、`/goal clear`、`/goal draft <text>`、`/goal add <criterion>`、`/goal subgoals`、`/goal remove <N\|all>`、`/goal gate add <cmd>`（需要已配置的 gateway 管理员）、`/goal wait <pid>`、`/goal unwait`。agent 运行中可安全执行 status/pause/clear；设置新目标需先执行 `/stop`。见 [持续目标](../user-guide/features/goals.md)。 |
| `/loop [interval] <prompt> [--times N] [--forever] [--later] [--until <condition>]` | 在当前会话中按周期重复运行一条 prompt（`--forever`：不限运行次数；`--later`：第一次运行等待一个间隔）。子命令：`status`、`pause`、`resume`、`stop`（或 `off`）。见 [Loops](../user-guide/features/loops.md)。 |
| `/refine [focus]` | 立即运行 memory/skill 自我改进复盘，可附带焦点说明。聊天空闲时也可使用（无需先发消息）：它复盘已保存的对话，并在同一聊天中发布结果。在 Slack 上使用 `/hermes refine …`。 |
| `/review [instructions]` | 为刚讨论的工作（PR、代码、文档）派生一个独立的审查子智能体；审查完成后结果回到本聊天。在 Slack 上使用 `/hermes review …`。 |
| `/moa <prompt>` | 用默认的 [Mixture of Agents](../user-guide/features/mixture-of-agents.md) 预设运行一条 prompt，然后恢复会话模型。 |
| `/context [all]`（别名：`/ctx`） | 上下文窗口用量仪表和类别分布（适合消息平台的文本形式）。`/context all` 追加按 skill / 按工具集的开销明细。prompt 缓存一行会说明缓存的 prompt 保持有效到何时（并标明 Hermes 的把握程度：已验证、已声明或推测）、已过期多久，或无法得知。 |
| `/init [notes]` | 扫描仓库后生成或更新 `AGENTS.md`。 |
| `/learn <what to learn from>` | 从你描述的任何内容中提炼可复用的 skill。 |
| `/mute [duration]` | 切换本聊天的静音：`/mute` 静音，再次 `/mute` 取消静音。静音期间，gateway 确定性地丢弃收到的消息（不运行 agent 轮次、不消耗 token、不回复、不显示输入状态或表情回应）；斜杠命令仍然有效，包括它们启动的轮次（`/queue`、`/goal`）。`/mute 30m`、`/mute 2h`、`/mute 1d` 则静音指定时长（纯数字表示分钟）。消息按到达时间计算：在 `/mute` 之前刚发送的消息仍会运行，静音期间发送的消息保持丢弃。已在运行的轮次会继续完成（用 `/stop` 结束它）；其间发送的消息不会到达该轮次，除非是回答它正在等待的问题（clarify 提示，或对命令审批的单独 `yes`/`no`）。静音属于本 bot 在本聊天中的状态，并在 gateway 重启后保留。 |
| `/approvals [manual\|smart\|off]` | 显示或设置持久的危险命令审批模式。 |
| `/footer [on\|off\|status]` | 切换最终回复中的运行时元数据页脚（显示模型、工具调用次数、耗时）。 |
| `/curator [status\|run\|pin\|archive]` | 后台 skill 维护控制。 |
| `/suggestions [accept <id> [confirm <code>]\|dismiss <id>\|catalog\|clear]` | 直接在聊天中审核建议的自动化。`/suggestions` 列出待处理建议及其 id，`accept <id>` 回复确切的指令和投递目标，`accept <id> confirm <code>` 才创建任务，`catalog` 添加精选起步自动化，`clear` 清理已解决的建议记录。被接受的建议会保留当前聊天/线程作为任务投递来源。请复制预览中的完整命令，在同一聊天或会话串中发送。 |
| `/blueprint [name] [slot=value ...]` | 浏览 cron blueprint、启动引导式填槽对话，或直接创建 blueprint 任务。直接创建的任务会回投到当前聊天/线程。 |
| `/memory [pending\|approve\|reject\|approval] [id\|all\|on\|off]` | 审核由写入审批门控（`memory.write_approval`）暂存的待处理 memory 写入——可直接在聊天中按 id 或用 `all` 批准或拒绝——并通过 `/memory approval on\|off` 切换门控。见 [Memory 功能](../user-guide/features/memory.md)。 |
| `/skills [pending\|approve\|reject\|diff\|approval]` | 审核由写入审批门控（`skills.write_approval`）暂存的待处理 **skill** 写入。每条待写入会显示一行摘要；`/skills diff <id>` 在聊天中会截断——完整 diff 请在 CLI 或 `~/.hermes/pending/skills/<id>.json` 中查看。仅当门控开启（或仍有待处理写入）时出现；搜索/安装仍然是 CLI-only。 |
| `/kanban <action>` | 从聊天中操作多智能体、多项目协作看板——参数与 CLI 完全一致。绕过运行中 agent 的保护，因此 `/kanban unblock t_abc`、`/kanban comment t_abc "…"`、`/kanban list --mine`、`/kanban boards switch <slug>` 等均可在轮次进行中使用。`/kanban create …` 会自动将发起聊天订阅到新任务的终态事件。见 [Kanban 斜杠命令](../user-guide/features/kanban.md#kanban-slash-command)。 |
| `/platforms [list\|pause <name>\|resume <name>]` | 显示每个适配器的状态（不带参数或 `list`）；`pause <name>` 停止重试一个已经失败的适配器，`resume <name>` 将暂停的适配器重新排队。已连接的适配器不能暂停。 |
| `/reload mcp` | 从配置重新加载 MCP 服务器。 |
| `/yolo` | 切换 YOLO 模式——跳过所有危险命令审批提示。 |
| `/approve [session\|always]` | 审批并执行待处理的危险命令。`session` 仅为本次会话审批；`always` 添加到永久白名单。 |
| `/deny [all] [reason]` | 拒绝最早的一条待处理危险命令；`/deny all` 拒绝全部待处理命令。可选的一行理由会转告 agent。 |
| `/update` | 将 Hermes Agent 更新到最新版本。 |
| `/restart` | 在排空活动运行后优雅重启 gateway。gateway 重新上线后，会向请求者的聊天/线程发送确认消息。 |
| `/debug [upload\|local]` | 单独的 `/debug` 只显示隐私说明，不上传任何内容；从消息聊天中调用 `/debug local` 会被拒绝，因为报告无法留在你的机器上；`/debug upload` 上传调试摘要（版本、配置键名、错误计数；不含日志或消息文本）并获取可分享链接。 |
| `/help [page]` | 显示消息平台帮助；`/help <page>` 分页浏览所有命令和 skill。 |
| `/<skill-name>` | 按名称调用任意已安装的 skill。 |

## 注意事项

- `/skin`、`/backup`、单独的 `/reload`（`.env`）、`/tools`、`/mcp`、`/toolsets`、`/browser`、`/config`、`/cron`、`/paste`、`/image`、`/statusbar`、`/plugins`、`/wake`、`/journey`、`/redraw`、`/clear`、`/history`、`/copy`、`/handoff`、`/prompt`、`/pet`、`/timestamps`、`/worktree`、`/rewind`、`/palette` 和 `/quit` 是**仅限 CLI** 的命令。
- `/skills` **仅在搜索/浏览/安装时属于 CLI-only**；其写入审批子命令（`pending`、`approve`、`reject`、`diff`、`approval`）在 `skills.write_approval` 开启时也可在消息平台使用。`/memory` 可在**两个表面**使用。
- `/verbose` **默认仅限 CLI**，但可通过在 `config.yaml` 中设置 `display.tool_progress_command: true` 为消息平台启用。启用后，它会循环切换 `display.tool_progress` 模式并保存到配置。
- `/sethome`、`/restart`、`/approve`、`/deny`、`/topic`、`/mute` 和 `/start` 是**仅限消息平台**的命令。在 CLI 中输入时，它们会提示应在消息聊天中运行。TUI 和 Desktop 不提供这些命令，但 `/approve` 和 `/deny` 例外（它们在那里同样可以回应待处理的审批）。
- `/discard` 可在 CLI（`/discard <admission_id>`）和消息聊天（单独的 `/discard`）中使用。
- `/status`、`/version`、`/whoami`、`/bg`、`/btw`、`/queue`、`/steer`、`/voice`、`/reload mcp`、`/reload skills`、`/rollback`、`/diff`、`/debug`、`/fast`、`/approvals`、`/busy`、`/footer`、`/curator`、`/kanban`、`/billing`、`/login`、`/suggestions`、`/blueprint`、`/learn`、`/init`、`/resume`、`/loop`、`/pause`、`/platforms` 和 `/yolo` 在 **CLI 和消息 gateway 中均可使用**。
- `/voice join`、`/voice channel` 和 `/voice leave` 仅在 Discord 上有意义。

## 破坏性命令的确认提示

CLI 在执行会丢弃未保存会话状态的斜杠命令前会提示确认。当前破坏性命令集为：

| 命令 | 销毁的内容 |
|---------|------------------|
| `/clear` | 清屏并开始新会话——当前会话 ID 和内存中的历史记录将丢失。 |
| `/new` / `/reset` | 开始新会话（新会话 ID + 空历史记录）。 |
| `/undo` | 从历史记录中移除最后一轮用户/助手对话。 |
| `/exit --delete` / `/quit --delete` | 退出**并**永久删除当前会话的 SQLite 历史记录和磁盘上的转录文件。 |

对于上述每个命令，CLI 会打开一个三选项弹窗：**Approve Once**（本次执行）、**Always Approve**（执行并持久化 `approvals.destructive_slash_confirm: false`，使未来的破坏性命令无需提示直接运行），或 **Cancel**。

**内联跳过：** 追加 `now`、`--yes` 或 `-y` 可为单次调用绕过弹窗——例如 `/reset now`、`/new --yes my-session`、`/clear -y`、`/undo -y`。适用于弹窗在你的终端无法正常渲染的情况（见 [issue #30768](https://github.com/NousResearch/hermes-agent/issues/30768)，原生 Windows PowerShell）或对 CLI 进行脚本化操作时。

在 `~/.hermes/config.yaml` 中设置 `approvals.destructive_slash_confirm: false` 可全局禁用提示；设置回 `true` 可重新启用。背景说明见 [安全——破坏性斜杠命令确认](../user-guide/security.md#dangerous-command-approval)。

## 已更名的命令

已更名的命令不会运行任何操作：输入旧名称只会回复一行，指向新命令。所有命令名中 `_` 与 `-` 视为同一字符（`/set_home` 即 `/set-home`），因此下表不列出下划线写法。

| 旧名称 | 新名称 |
|---|---|
| `/set-home` | `/sethome` |
| `/platform` | `/platforms` |
| `/gateway` | `/platforms` |
| `/snapshot`、`/snap` | `/backup snapshot` |
| `/export` | `/backup export` |
| `/import` | `/backup import` |
| `/sessions`、`/session`、`/switch` | `/resume`（`/sessions all` → `/resume all`，`/sessions full` → `/resume full`，`/sessions search <q>` → `/resume search <q>`） |
| `/reload-mcp` | `/reload mcp` |
| `/reload-skills` | `/reload skills` |
| `/focus` | `/verbose focus` |
| `/battery` | `/statusbar battery` |
| `/indicator` | `/statusbar indicator` |
| `/egress` | `/status`（启用或设置了 Docker 出口代理时显示出口信息块） |
| `/codex-runtime` | `/model --runtime` |
| `/hatch`、`/generate-pet` | `/pet hatch` |
| `/subgoal` | `/goal add`（`/subgoal` → `/goal subgoals`，`/subgoal remove <N>` → `/goal remove <N>`，`/subgoal clear` → `/goal remove all`） |
| `/commands` | `/help`（`/commands <page>` → `/help <page>`） |
| `/topup` | `/billing topup` |
| `/subscription`、`/upgrade` | `/billing upgrade` |
| `/details`、`/detail`（TUI） | `/verbose details` |
| `/density`（TUI） | `/verbose density` |
| `/heartbeat`、`/hb` | `/loop … --later --forever`（`/heartbeat every 10m <prompt>` → `/loop 10m <prompt> --later --forever`；`/heartbeat clear` → `/loop stop`） |
| `/proactive` | `/loop` |
