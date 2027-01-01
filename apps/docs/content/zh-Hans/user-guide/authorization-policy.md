---
sidebar_position: 9
title: "授权策略"
description: "可选的工具集 RBAC 策略：把每个表面上的已验证主体映射到角色，把角色映射到工具集白名单，并带有仅所有者可用的能力和 fail-closed 默认值"
---

# 授权策略

Hermes 提供一套可选的授权策略，称为 **toolset RBAC**（工具集 RBAC）。它在会话、回合或 cron 任务构建的接缝处回答同一个问题：**该表面上的这个主体允许使用哪些工具集？** 模型是通用的：一个**主体**（表面上的已验证身份）映射到一个**角色**（有名称的工具集白名单），角色再映射到**工具集**。所有者位（`is_owner`）位于角色旁边。同一结构也用于在阶段 2 承载多用户和多租户部署；阶段 1 只在单个部署中按下面的表面限制智能体工具面。该策略是可选的，默认关闭：配置中没有 `toolset_rbac` 块时，Hermes 的行为与今天完全一致：不过滤，不拒绝（deny）。

## 配置

策略是配置档案 `config.yaml` 中的**顶层** `toolset_rbac` 块，与 `gateway:` 平级，不在其内部：

```yaml
toolset_rbac:
  toolset_roles:
    owner: ["*"]
    member: ["web", "vision", "todo", "clarify", "memory", "skills"]
    guest: ["web", "todo"]
  subjects:
    telegram:
      "123456789": member
    tui:
      'auth:v1:["basic","hermes","alice"]': owner
    local:
      "local:alice": member
  default_role: guest
```

该块由 `gateway/toolset_access.py::load_toolset_policy` 解析，`_BLOCK_KEYS` 只接受 `toolset_roles`、`subjects` 和 `default_role`；出现未知的块键会拒绝整份配置（见[启用与 fail-closed](#启用与-fail-closed)）。

| 键 | 含义 |
|---|---|
| `toolset_roles` | 角色名到非空工具集白名单的映射，可包含工具集、插件和 MCP 名称。角色全局只定义一次。`*` 是通配符：列表中包含 `*` 的角色是所有者角色，其主体就是所有者。 |
| `subjects` | 按表面（`telegram`、`discord`、`slack` 等消息表面，以及 `tui`、`desktop`、`web`、`acp`、`local`）给出规范主体 id 到角色名的映射。`subjects.local` 只有显式条目才能授予角色。 |
| `default_role` | 可选项：表面上没有显式条目的已验证主体使用的角色。通配角色和 `owner` 都不能作为 `default_role`。`default_role` 永不授予所有者，也从不作用于 `local`。 |

## 启用与 fail-closed

- **没有 `toolset_rbac` 块**：行为与今天完全一致：不过滤，不拒绝。
- **块存在且非空**：限制（gating）生效。
- **块为空或无效**：类型错误、未知块键、未知角色、空角色、未知工具集名、`subjects` 格式错误、非所有者角色列出了 `NON_OWNER_ALLOWED_TOOLSETS` 之外的任何工具集（无论是否 OS 等价），限制保持生效，deny 并输出一条 WARNING。已存在的块永远不会被当成"关闭"；这里的每次拒绝都是整份配置的拒绝，deny 同样作用于所有者。

缺失或未验证的身份会 deny 并输出一条 WARN。不存在回退到所有者的路径，未验证的身份不会得到 `default_role`，也不存在远程到本地所有者的提升。

## 各表面的主体格式

`subjects.<surface>` 的每个键都必须符合该表面的规范格式。格式错误的键会拒绝整份配置，限制保持生效，deny 并输出一条 WARN。

| 表面 | 规范主体键 |
|---|---|
| 消息（`telegram`、`discord`、`slack`、`whatsapp`、`whatsapp_cloud`、`signal`、`email`、`mattermost`、`matrix`、`sms`、`bluebubbles`、`webhook`、`msgraph_webhook`、`relay`） | 适配器规范的 `SessionSource.user_id`，原样、不带前缀（例如 `123456789`） |
| `tui`、`desktop`、`web`（Dashboard 登录） | `auth:v1:[provider,issuer,user]`，即 `session_identity.authenticated_subject` 的值；绝不是 `host_owner_subject` 或 `principal_subject` |
| `acp` | `local:<os-subject>`（连接的 `SessionActor.subject`） |
| `local`（CLI、批处理、Kanban 调度器） | `local:<os-subject>`，只能通过显式的 `subjects.local` 条目；不使用 `default_role` |
| `cron` | 没有 `subjects.cron`；键位于来源表面（`subjects.<origin_platform>`），取任务的 `origin.user_id` |
| `subagent` | 继承父主体与父角色，没有自己的格式 |
| `api_server`、`hosted_room` | 阶段 1 关闭：不存在主体，这两个表面的键会被拒绝（阶段 2：逐用户令牌、房间成员资格） |

## 非所有者角色可以包含什么

非所有者的正向列表恰好是：`web`、`vision`、`todo`、`clarify`、`tts`、`image_gen`。`memory` 和 `skills` 只允许只读；写入记忆存储或技能目录仍然只限所有者。这些名称来自 `gateway/toolset_access.py` 的 `NON_OWNER_POSITIVE_TOOLSETS`、`PROFILE_WRITE_TOOLSETS`、`NON_OWNER_ALLOWED_TOOLSETS` 和 `OS_EQUAL_TOOLSETS`。**仅所有者：`browser`、`session_search`。**

非所有者被禁止：`*`、`browser`、`session_search`、`terminal`、`file`、`code_execution`、`delegation`、`cronjob`、`moa`、`rl`、`homeassistant`、`computer_use`、`kanban`，以及每个 MCP 工具集（`mcp-<server>`）和每个插件工具集。被分配给主体（或被命名为 `default_role`）的非所有者角色只能列出上面正向列表中的工具集，外加只读的 `memory` 和 `skills`。其它任何条目都不会在运行时被过滤掉：它会拒绝整份配置，限制保持生效，deny 并输出一条 WARN，对所有者同样如此。`moa` 和 `rl` 根本不在工具集注册表中：列出它们的角色会被当作未知工具集名拒绝。包含 `terminal`、`file` 或 `code_execution` 的角色属于 OS 等价角色：把这样的角色分配给非所有者主体会拒绝整份配置，限制保持生效，deny 并输出一条 WARN，而 OS 等价角色只能通过沙箱或独立 OS 账户区分。

## 所有者定义（`is_owner`）

主体是所有者（`is_owner`）需同时满足：身份已通过验证、存在显式的 `subjects.<surface>.<id>` 条目、其角色为 `owner`、`*` 或列表中包含 `*` 的角色。`default_role` 从不计入所有者；仅所有者可写的配置档案内容包括记忆存储、技能目录和 curator。

## RBAC 运维角色与共享群组会话

运维角色（RBAC 中的非所有者运营角色）不携带 `cron`/`cronjob` 工具集，因此 cron 仍然只限所有者：`cronjob` 和 `kanban` 都不在非所有者允许列表中，非所有者角色列出其中任何一个都会拒绝整份配置。在共享群组会话（shared group session）中只使用 `default_role`，不存在按发言者的查找（no per-speaker lookup）：同一个共享群组会话内切换发言者不会扩大角色（fail-closed），会话处于共享状态时不会查阅成员的显式 `subjects.<surface>` 条目。

## 无登录的 `hermes serve`

即使在单用户部署中，限制生效时也需要登录（Dashboard 登录）：没有登录时 verified=False 即为 deny，不会回退到 local:owner。`hermes serve`、传统部署令牌、stdio 会话和 PTY 子进程都不携带已通过的登录：verified=False 即为 deny 并输出一条 WARN；同一条规则在[安全](./security.md)页面中也有概述。

## Cron 与旧任务迁移

运行时 cron 任务使用的工具集是以下四者的交集：任务已启用的工具集、创建者的角色、最后修改者的角色，以及 `platform_toolsets.cron`。创建、修改或手动触发任务仅限其创建者或所有者；每次修改都会把修改者盖为 `last_modified_by`，运行同时受创建者与最后修改者两者的角色限制。没有可验证 `origin.user_id` 的任务（本地旧任务、插件与蓝图任务、异步投递）在限制生效时不会运行：deny 并输出一条 WARN，不会自动回退到所有者或 `default_role`。

显式的一次性所有者接管只对已通过验证的所有者开放，并且是编程接口：`cron.jobs.adopt_job_origin(job_id, actor)`（位于 `cron/jobs.py`），没有对应的 CLI 或 RPC 命令。该调用把 `origin.platform` 与 `origin.user_id` 设为所有者主体，盖上 `last_modified_by` 印记，并把一条 `action: explicit_owner_takeover` 的审计记录追加到 `cron/origin_migration_audit.jsonl`。已经具有已验证创建者来源但没有修改者印记的任务只盖上 `last_modified_by`（审计 `migration: modifier_only`）；对非所有者或未验证的调用者会抛出 `PermissionError`，对已经具有已验证来源和修改者的任务会拒绝。

## 本地表面：CLI、批处理与 Kanban worker

`subjects.local` 是给本地表面授予角色的唯一途径。没有 `subjects.local` 条目时，本地表面 deny 并输出一条 WARN：批处理中止，Kanban 调度器不启动 worker，CLI 得到的工具列表为空 `[]`。`default_role` 从不作用于 `local`。

对 Kanban worker 的运维后果：如果 `subjects.local` 中登记的是非所有者，受管的 Kanban worker 得不到 `kanban` 生命周期工具集，因为 `kanban` 不在非所有者正向列表中，`tools/toolsets.py::_select_tool_names` 中的对称门禁会把它从选择中移除。该 worker 无法用 `kanban_complete` 或 `kanban_comment` 结束自己的卡片，卡片会保持 `running`，直到调度器或运维人员介入。非所有者角色根本无法获得 `kanban`：在非所有者角色中列出它会拒绝整份配置。`subjects.local` 条目必须是所有者条目（已通过验证的主体、显式的 `subjects.local` 条目，且其角色为 `owner`、`*` 或列表中包含 `*` 的角色）。本地 OS 进程主体没有过期属性；最接近的等价物是配置本身：无法读取或无效的配置会让限制保持生效（deny）。

## 角色检查的边界：操作系统边界

角色检查守护的是工具面，而不是文件系统。能在机器上读写 `config.yaml`、`.env`、状态数据库或代码的人，可以修改策略，或者以该 OS 用户身份启动 `hermes`、`batch_runner.py` 或 Python。对此只有带文件权限（ACL）的独立 OS 账户，或者沙箱与容器才有帮助。包含 `terminal`、`file`、`code_execution` 的角色属于 OS 等价角色，只能通过沙箱或独立 OS 账户区分。本地控制套接字（control socket）是同用户边界（私有目录加对端 uid）；对 Desktop 和 TUI 而言，机器访问的 OS 边界是唯一的隔离手段。

## 威胁模型与信任边界

### 身份来源

| 表面 | 身份来源 | 规范键 |
|---|---|---|
| 消息 | 适配器 `SessionSource.user_id`，在回合接缝 `gateway/run_turn.py` 处验证 | 适配器规范用户 id，无前缀 |
| `tui`、`desktop`、`web` | Dashboard 登录会话（`session_identity.authenticated_subject`） | `auth:v1:[provider,issuer,user]` |
| `acp` | 连接的 `SessionActor.subject` | `local:<os-subject>` |
| `local` | OS 进程身份（`local_surface_subject()`） | `local:<os-subject>` |
| `cron` | 任务创建者 `origin.platform` 与 `origin.user_id`；修改时为 `last_modified_by` | 位于来源表面的键 |
| `subagent` | 从父级继承 | 父级键 |
| `api_server`、`hosted_room` | 阶段 1 关闭 | 无 |

### 网关自己验证的内容

- OIDC 登录令牌经身份提供者的 JWKS 校验；Dashboard 登录：scrypt 口令的 Basic 加 HMAC 会话令牌。
- 一次性 WebSocket 票据，以及网关签名的转发令牌：对带域分隔的绑定 `instance_id|profile|subject|purpose|expiry` 计算的 HMAC-SHA256，一次性且带过期时间。
- 受门禁调用中的请求体、查询参数和请求头从不携带身份。

### 网关不信任的内容

- 没有网关签名、来自请求头、查询、请求体或 `forwarded` 字段的 `auth:v1:[...]`。
- 对端标签、回环来源或"localhost"连接作为身份。
- 作为主体通道的 `principal_subject`、`host_owner_subject` 或 `user_id_alt`。
- 部署会话令牌：它不是个人登录。

### 阶段 1 关闭的内容

- `api_server` 的 HTTP 路由（除 `/api/cron/fire` 外）；Hosted Rooms 与 `groups.approve`。
- `hermes serve`、传统令牌、stdio 与没有登录的 PTY 子进程（`verified=False`，deny）。
- 没有 `origin.user_id` 的 cron、`auto_resume` 与心跳；插件与蓝图任务。
- 没有 `subjects.local` 条目的 `local`；策略快照之后才加入的 MCP（Late-MCP）；没有父主体的审查分支。

### 票据、转发与回环风险

转发令牌一次性和带过期，并绑定 `instance_id`、配置档案、主体与用途；被重放或篡改的令牌会被拒绝。WebSocket 票据一次性且短时效。回环不是身份：同一 OS 用户的任何进程都能访问控制套接字；没有转发登录的直接套接字调用只携带内核对端标签，绝不是 `auth:v1`，绝不是所有者。

### 阶段 2

留给后续阶段：`api_server` 的逐用户令牌、Hosted Rooms 以房间成员资格作为主体、多用户 Dashboard 登录、ACP 客户端身份，以及通过沙箱或 OS 账户区分 `terminal`、`file` 和 `code_execution`。

## 覆盖矩阵与审计

按表面的覆盖矩阵（13 个表面，每个都附有守护它的策略测试与绕过测试）和阶段 E 审计报告保存在拉取请求（pull request）的说明中，不在本用户指南里。未决项表（B6、V4、V1/V2、D1-1、D1-2、R36）也在那里跟踪。
