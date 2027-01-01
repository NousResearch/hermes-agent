# 会话存储

Hermes Agent 使用 SQLite 数据库（`~/.hermes/state.db`）跨 CLI 和 gateway 会话持久化会话元数据、完整消息历史及模型配置。这替代了早期的逐会话 JSONL 文件方案。

源文件：`persistence/` 中的存储契约、入口 `persistence_assembly.py`（`open_persistence`、`open_persistence_reader`），以及 `persistence/sqlite/` 中的 SQLite 后端

## Hermes home 与智能体隔离 [#hermes-home-与-profile-隔离]

`get_hermes_home()` 是状态与配置的权威文件系统解析器。它依次使用上下文本地覆盖、`HERMES_HOME`
环境变量，最后才是平台默认值（macOS 和 Linux 上为 `~/.hermes`；Windows 上为
`%LOCALAPPDATA%/hermes`）。因此默认数据库始终是 `get_hermes_home() / "state.db"`，
调用方不应硬编码 `~/.hermes/state.db`。

命名智能体是相互隔离的目录：例如名为 `coder` 的智能体使用
`<默认 Hermes 根目录>/profiles/coder/`，拥有自己的 `state.db`、配置、日志和其他智能体级状态。
为某个智能体创建数据库、读取配置或启动子进程的进程必须保留或传递该智能体的
`HERMES_HOME`；回退到默认根目录会把错误智能体的状态混入操作中。

CLI 启动流程在导入 Hermes 其余部分之前调用 `_apply_profile_override()`。显式的
`--profile`/`-p` 会解析该智能体并把解析后的目录写入 `HERMES_HOME`。没有显式选择器时，
指向智能体的 `HERMES_HOME` 会被保留；否则启动流程可以使用默认根目录中的活跃智能体
选择。`HOME` 只决定在没有上下文覆盖和 `HERMES_HOME` 时使用的平台默认值，修改 `HOME`
不是选择命名智能体的安全方式。特别地，丢弃了 `HERMES_HOME` 的子进程即使在另一个智能体
处于激活状态时也可能回退到默认智能体，因此子进程的启动方应显式传递 `HERMES_HOME`。

`display_hermes_home()` 仅用于面向用户的文本：它在可能时把解析出的 home 格式化为相对用户主目录
的形式（例如 `~/.hermes/profiles/coder`），并不提供另一套解析规则。

### 测试隔离守卫

测试必须使用临时 `HERMES_HOME` 或显式的临时数据库路径。实时系统守卫会在测试上下文进程打开
真实默认 Hermes 根目录或真实命名智能体下的生产 `state.db` 之前抛出异常，防止 fixture 数据或
SQLite 副作用触及正在使用的安装。

`HERMES_STATE_DB_GUARD_BYPASS=1` 是仅供测试使用的逃生口，用于确实必须访问实时数据库的派生子进程。
进程内的等价逃生口是 `@pytest.mark.live_system_guard_bypass`。不要在普通 Hermes 命令、开发 shell
或应用配置中设置任一绕过：它会禁用保护实时会话历史的守卫（一个硬性的 `RuntimeError`），而导出了
它的 shell 会把该绕过传给之后的每一次 pytest 运行。


## 架构概览

```
~/.hermes/state.db (SQLite, WAL mode)
├── sessions              — 会话元数据、token 计数、计费信息
├── messages              — 每个会话的完整消息历史
├── messages_fts          — FTS5 虚拟表（content + tool_name + tool_calls）
├── messages_fts_trigram  — 使用 trigram tokenizer 的 FTS5 虚拟表（CJK / 子串搜索）
├── state_meta            — 键值元数据表
└── schema_version        — 单行表，跟踪迁移状态
```

关键设计决策：
- **WAL 模式**：支持并发读取 + 单写入（gateway 多平台）
- **FTS5 虚拟表**：跨所有会话消息的快速全文搜索
- **会话血缘**：通过 `parent_session_id` 链实现（压缩触发的会话分割）
- **来源标记**（`cli`、`telegram`、`discord` 等）：用于平台过滤
- 批量运行器和 RL 轨迹不存储于此（独立系统）


## SQLite Schema

### Sessions 表

以下为节选，完整的当前列清单见 `persistence/sqlite/_schema_ddl.py` 中的 `SCHEMA_SQL`（由 `persistence/sqlite/_schema.py` 应用）。完整表还包含网关路由元数据、工作区字段、交接与压缩相关字段、`profile_name`、`archived`、`pinned` 等列：

```sql
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    user_id TEXT,
    model TEXT,
    model_config TEXT,
    system_prompt TEXT,
    parent_session_id TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    end_reason TEXT,
    message_count INTEGER DEFAULT 0,
    tool_call_count INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cache_read_tokens INTEGER DEFAULT 0,
    cache_write_tokens INTEGER DEFAULT 0,
    reasoning_tokens INTEGER DEFAULT 0,
    billing_provider TEXT,
    billing_base_url TEXT,
    billing_mode TEXT,
    estimated_cost_usd REAL,
    actual_cost_usd REAL,
    cost_status TEXT,
    cost_source TEXT,
    pricing_version TEXT,
    title TEXT,
    api_call_count INTEGER DEFAULT 0,
    FOREIGN KEY (parent_session_id) REFERENCES sessions(id)
);

CREATE INDEX IF NOT EXISTS idx_sessions_source ON sessions(source);
CREATE INDEX IF NOT EXISTS idx_sessions_parent ON sessions(parent_session_id);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_title_unique
    ON sessions(title) WHERE title IS NOT NULL;
```

### Messages 表

以下为节选，完整 schema 还包含 `effect_disposition`、`platform_message_id`、`observed`、`active`、`compacted`、`api_content`、`display_kind`、`display_metadata`、`message_uid`、`absorbed_message_uids`、`tool_call_uids` 和 `tool_call_uid`：

```sql
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT,
    tool_call_id TEXT,
    tool_calls TEXT,
    tool_name TEXT,
    timestamp REAL NOT NULL,
    token_count INTEGER,
    finish_reason TEXT,
    reasoning TEXT,
    reasoning_content TEXT,
    reasoning_details TEXT,
    codex_reasoning_items TEXT,
    codex_message_items TEXT
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id);
```

说明：
- `tool_calls` 以 JSON 字符串存储（序列化的 tool call 对象列表）
- `reasoning_details`、`codex_reasoning_items` 和 `codex_message_items` 以 JSON 字符串存储
- `reasoning` 存储提供商暴露的原始推理文本
- 时间戳为 Unix epoch 浮点数（`time.time()`）

### 其他表

上面列出的是使用方最常查询的表。`SCHEMA_SQL` 还声明了 `schema_version`、`system_prompts`、`session_model_usage`、`runtime_epoch`、`session_admissions`、`worker_executions`、`worker_receipts`、`state_meta`、`sessions_change_journal`、`gateway_routing`、`gateway_hygiene_state`、`conversation_generations`、`gateway_heartbeats`、`compression_locks`、`session_turn_leases`、`async_delegations` 和 `resumable_subagents`，以及下文介绍的 `messages_fts` 和 `messages_fts_trigram` 虚拟表。

### FTS5 全文搜索

```sql
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    tool_name,
    tool_calls,
    content='messages',
    content_rowid='id'
);
```

FTS5 表通过三个触发器与 `messages` 表保持同步，分别在 INSERT、UPDATE 和 DELETE 时触发。当前触发器受 `state_meta` 中 `fts_rebuild_high_water` / `fts_rebuild_progress` 标记的约束（使后台 FTS 重建不会重复索引），并覆盖全部三个索引列。确切 SQL 见 `persistence/sqlite/_schema_ddl.py` 中的 `SCHEMA_SQL`。


## 修改存储 [#making-storage-changes]

`persistence/` 与 `persistence_assembly.py` 之外的代码只通过存储接口访问 `state.db`。以下三条规则保证这一点：

1. 需要接口未提供的数据时：在接口中新增一个动词并附上契约测试，再在后端中实现它。绝不直接打开数据库文件。
2. 表和触发器属于后端。每个存储都通过升级步骤获得它们，而不是在任何代码打开文件时创建。
3. 合并 schema 变更之前，用新代码打开一个上一版本的存储，只读和读写各试一次。

`scripts/ci/check_backend_imports.py` 在 CI 和 `scripts/check` 中强制执行第一条规则。存储层之外的函数出现以下任一情况时检查失败：打开 SQLite 连接且提到 `state.db`（`state-db-connect`）；在一个无法确定指向其他数据库的连接上对 `state.db` 的表执行 SQL（`state-db-sql`：传入的连接计入，在 `kanban.db` 上打开的连接不计入）；在提到 `state.db` 的文件中读取 `sqlite_master`（`state-db-schema-read`）。每条失败信息都会给出文件、行号和规则。测试、`evals/` 下的评测工具和 `scripts/desktop_rig/` 下的测试台工具不在检查范围内，因为它们有意从外部检查存储。

检查从后端的 `CREATE TABLE` 语句读取表名，另加检查脚本中的 `_RUNTIME_TABLES`，用于名称在运行时生成的表。当 `tests/scripts/test_check_backend_imports.py` 报告新建存储创建了扫描遗漏的表时，把该表名加入 `_RUNTIME_TABLES`。

在迁移到存储接口之前暂时保留此类访问的文件列在 `scripts/ci/state_db_access_allowlist.tsv` 中，每行一个 `path<TAB>reason`。列出的文件不再访问 `state.db` 后，检查会失败，直到删除该行。

当检查标记了并不访问 `state.db` 的代码时，在打开连接的地方写明另一个数据库：例如字面路径 `kanban.db`，或以该数据库命名的路径函数，例如 `kanban_db_path()`。`gateway.hosted_rooms.default_db_path()` 不算：它返回由存储层管理的 `shared-state.db`。当代码确实需要读取 `state.db` 而接口没有对应的动词时，新增该动词。允许列表中的条目是例外，新增一行需要存储负责人审核。

## Schema 版本与迁移

当前 schema 版本：**35**

`schema_version` 表存储单个整数。简单的列添加由 `_reconcile_columns()` 声明式处理（对比实时列与 `SCHEMA_SQL` 并 ADD 缺失列）。版本门控链保留用于无法声明式表达的数据迁移及索引/FTS 变更：

| 版本 | 变更 |
|------|------|
| 1 | 初始 schema（sessions、messages、FTS5） |
| 2 | 向 messages 添加 `finish_reason` 列 |
| 3 | 向 sessions 添加 `title` 列 |
| 4 | 在 `title` 上添加唯一索引（允许 NULL，非 NULL 必须唯一） |
| 5 | 添加计费列：`cache_read_tokens`、`cache_write_tokens`、`reasoning_tokens`、`billing_provider`、`billing_base_url`、`billing_mode`、`estimated_cost_usd`、`actual_cost_usd`、`cost_status`、`cost_source`、`pricing_version` |
| 6 | 向 messages 添加推理列：`reasoning`、`reasoning_details`、`codex_reasoning_items` |
| 7 | 向 messages 添加 `reasoning_content` 列 |
| 8 | 向 sessions 添加 `api_call_count` 列 |
| 9 | 向 messages 添加 `codex_message_items` 列，用于 Codex Responses 消息 id/phase 重放 |
| 10 | 添加 `messages_fts_trigram` 虚拟表（trigram tokenizer，用于 CJK / 子串搜索）并回填现有行 |
| 11 | 重新索引 `messages_fts` 和 `messages_fts_trigram` 以覆盖 `tool_name` + `tool_calls`，从外部内容模式切换为内联模式；删除旧触发器并回填所有消息行 |
| 16 | 在 `model_config` 中标记委托子智能体行（`$._delegate_from`），使父会话删除导致其成为孤儿后会话选择器仍保持整洁 |
| 18 | 网关元数据整合：从 `sessions.json` 回填 `display_name` / `origin_json` / `expiry_finalized` |
| 20 | 按模型的用量归属：根据历史的每会话汇总值填充 `session_model_usage` 行 |
| 22 | 任务维度的用量归属：重建 `session_model_usage`，使 `task` 列加入 PRIMARY KEY |
| 23 | FTS 存储重构：用外部内容 FTS 表替换 v11 的内联模式副本（已有数据库需主动选择迁移） |
| 25 | 将系统提示词快照去重到 `system_prompts` 表（旧的内联 `sessions.system_prompt` 列保留为读取回退） |
| 29 | Cron 会话移出 trigram（子串/CJK）索引；`messages_fts_trigram_src` 视图和触发器按 `sessions.source` 过滤，并一次性重建以清除历史行 |
| 30 | 委托子会话（子智能体）同样移出 trigram 索引（`source='subagent'` 或 `$._delegate_from` 标记）。这些行仍保留在 `messages` 和标准 `messages_fts` 词索引中，`session_search` 依然能找到；仅 trigram 影子表缩小。一次性重建方式与 v29 相同 |
| 31 | 新增 `messages.message_uid`、`absorbed_message_uids`、`tool_call_uids`、`tool_call_uid` 列（声明式添加），为早于该列的行分块回填新的 `message_uid`（每次打开只处理有限的分块，后续打开继续，避免大库长时间持有写锁），并添加 `messages_message_uid_insert` 触发器为缺少该值的插入行生成一个 |
| 32 | 无数据迁移：仅记录存储已具备 v31 声明的表和列（这些已由 `SCHEMA_SQL` + `_reconcile_columns()` 创建） |
| 33 | 重新标记 `model_config` 丢失 `$._delegate_from` 标记的委托子智能体行（带父会话的 `source='subagent'`），使父会话恢复时不再把子会话当作续接 |
| 34 | 将以子智能体身份创建、之后通过 `/handoff` 交接的会话标记为已被对话接管（`$._chat_adopted`），使路由守卫保留它们而不是作为捕获驱逐 |
| 35 | 在续接操作用其他所有者的会话覆盖了子会话标记的情况下，恢复 `$._delegate_from` 标记，使子会话不再被读作父会话自身的续接 |

未列出的版本是由 `_reconcile_columns()` 处理的声明式列添加（仅提升版本号，无数据迁移）。

数据迁移链只在末尾写入一次 `schema_version`；FTS5 不可用时不会写入。

声明式列添加使用 `ALTER TABLE ADD COLUMN`，包裹在 try/except 中以处理列已存在的情况（幂等）。


## 写入竞争处理

多个 hermes 进程（gateway + CLI 会话 + worktree agent）共享同一个 `state.db`。SQLite 后端的存储持有者（`persistence/sqlite/_holder.py` 中的 `StoreHolder`）通过以下方式处理写入竞争：

- **短 SQLite 超时**（1 秒），而非默认的 30 秒
- **应用层重试**，带随机抖动（20–150ms，最多 15 次重试）
- **BEGIN IMMEDIATE** 事务，在事务开始时暴露锁竞争
- **定期 WAL checkpoint**，每 50 次成功写入执行一次（PASSIVE 模式）

这避免了"护卫效应"——SQLite 确定性内部退避会导致所有竞争写入者在相同间隔重试。

```
_WRITE_MAX_RETRIES = 15
_WRITE_RETRY_MIN_S = 0.020   # 20ms
_WRITE_RETRY_MAX_S = 0.150   # 150ms
_CHECKPOINT_EVERY_N_WRITES = 50
```


## 常用操作

应用代码通过唯一入口 `persistence_assembly` 访问存储。`open_persistence(scope)` 返回绑定到某个智能体存储的句柄。句柄为每项能力提供一个仓库（`sessions`、`messages`、`lineage`、`search`、`maintenance`、`state_meta` 等），所有操作都不再接收智能体参数。契约及其类型化记录位于 `persistence/`，由 `persistence/sqlite/` 中的 SQLite 后端实现。运行在 asyncio 事件循环上的代码使用可等待视图 `store.aio`（`await store.aio.messages.read_transcript(...)`），每次调用都在事件循环之外执行。

### 初始化

```python
from pathlib import Path
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope

store = open_persistence(profile_scope())          # 默认：get_hermes_home() / "state.db"
store = open_persistence(profile_scope("coder"))   # 命名 profile 的存储
store = open_persistence(profile_scope(home=Path("/tmp/test-home")))  # <home>/state.db
store.close()                                      # 每个句柄只释放一次引用

# 只读访问不会创建、迁移或修复存储
with open_persistence_reader("coder") as reader:
    count = reader.sessions.count_sessions()
```

### 创建和管理会话

```python
from persistence.conversation.sessions import NewSession

# 创建新会话
store.sessions.create(NewSession(
    session_id="sess_abc123",
    source="cli",
    model="anthropic/claude-sonnet-4.6",
    user_id="user_1",
    parent_session_id=None,  # 或用于血缘追踪的上一个会话 ID
))

# 结束会话
store.sessions.end("sess_abc123", "user_exit")

# 重新打开会话（清除 ended_at/end_reason）
store.sessions.reopen("sess_abc123")
```

### 存储消息

```python
from persistence.conversation.messages import NewMessage

msg_id = store.messages.append("sess_abc123", NewMessage(
    role="assistant",
    content="Here's the answer...",
    tool_calls=({"id": "call_1", "function": {"name": "terminal", "arguments": "{}"}},),
    token_count=150,
    finish_reason="stop",
    reasoning="Let me think about this...",
))
```

### 检索消息

```python
# 包含所有元数据的原始消息（TranscriptRow 记录；as_wire_row() 返回字典）
rows = store.messages.read_transcript("sess_abc123")

# OpenAI 对话格式（用于 API 重放）
conversation = [m.as_openai_message() for m in store.messages.read_conversation("sess_abc123")]
# 返回：[{"role": "user", "content": "..."}, {"role": "assistant", ...}]
```

### 会话标题

```python
# 设置标题（非 NULL 标题中必须唯一，否则抛出 TitleConflict）
store.sessions.set_title("sess_abc123", "Fix Docker Build")

# 按标题解析（返回血缘中最新的）
session_id = store.sessions.resolve_by_title("Fix Docker Build")

# 自动生成血缘中的下一个标题
next_title = store.sessions.next_title_in_lineage("Fix Docker Build")
# 返回："Fix Docker Build #2"
```


## 全文搜索

`search` 仓库的 `search_messages()` 支持 FTS5 查询语法，并自动对用户输入进行清理。

### 基本搜索

```python
hits = store.search.search_messages("docker deployment")
```

### FTS5 查询语法

| 语法 | 示例 | 含义 |
|------|------|------|
| 关键词 | `docker deployment` | 两个词均包含（隐式 AND） |
| 引号短语 | `"exact phrase"` | 精确短语匹配 |
| 布尔 OR | `docker OR kubernetes` | 任一词 |
| 布尔 NOT | `python NOT java` | 排除词 |
| 前缀 | `deploy*` | 前缀匹配 |

### 过滤搜索

```python
# 仅搜索 CLI 会话
hits = store.search.search_messages("error", source_filter=["cli"])

# 排除 gateway 会话
hits = store.search.search_messages("bug", exclude_sources=["telegram", "discord"])

# 仅搜索用户消息
hits = store.search.search_messages("help", role_filter=["user"])
```

### 搜索结果格式

每条结果是一个 `SearchHit` 记录（`persistence/conversation/search.py`），包含：
- `message_id`、`session_id`、`role`、`timestamp`、`tool_name`
- `snippet`：FTS5 生成的片段，带 `>>>match<<<` 标记
- `context`：匹配前一条消息、匹配本身及后一条消息，均为 `SearchContext` 记录（内容截断至 200 字符）
- `source`、`model`、`session_started`：来自父会话

SQLite 后端的 `_sanitize_fts5_query()`（`persistence/sqlite/conversation/_store/search.py`）处理边缘情况：
- 去除不匹配的引号和特殊字符
- 将含连字符的词包裹在引号中（`chat-send` → `"chat-send"`）
- 移除悬空的布尔运算符（`hello AND` → `hello`）


## 会话血缘

会话可通过 `parent_session_id` 形成链。这发生在 gateway 中上下文压缩触发会话分割时。

### 查询：查找会话血缘

```sql
-- 查找会话的所有祖先
WITH RECURSIVE lineage AS (
    SELECT * FROM sessions WHERE id = ?
    UNION ALL
    SELECT s.* FROM sessions s
    JOIN lineage l ON s.id = l.parent_session_id
)
SELECT id, title, started_at, parent_session_id FROM lineage;

-- 查找会话的所有后代
WITH RECURSIVE descendants AS (
    SELECT * FROM sessions WHERE id = ?
    UNION ALL
    SELECT s.* FROM sessions s
    JOIN descendants d ON s.parent_session_id = d.id
)
SELECT id, title, started_at FROM descendants;
```

### 查询：带预览的最近会话

```sql
SELECT s.*,
    COALESCE(
        (SELECT SUBSTR(m.content, 1, 63)
         FROM messages m
         WHERE m.session_id = s.id AND m.role = 'user' AND m.content IS NOT NULL
         ORDER BY m.timestamp, m.id LIMIT 1),
        ''
    ) AS preview,
    COALESCE(
        (SELECT MAX(m2.timestamp) FROM messages m2 WHERE m2.session_id = s.id),
        s.started_at
    ) AS last_active
FROM sessions s
ORDER BY s.started_at DESC
LIMIT 20;
```

### 查询：Token 使用统计

```sql
-- 按模型统计总 token 数
SELECT model,
       COUNT(*) as session_count,
       SUM(input_tokens) as total_input,
       SUM(output_tokens) as total_output,
       SUM(estimated_cost_usd) as total_cost
FROM sessions
WHERE model IS NOT NULL
GROUP BY model
ORDER BY total_cost DESC;

-- token 使用量最高的会话
SELECT id, title, model, input_tokens + output_tokens AS total_tokens,
       estimated_cost_usd
FROM sessions
ORDER BY total_tokens DESC
LIMIT 10;
```


## 导出与清理

```python
from gateway.session_ingress_media import native_inputs_root
from persistence.conversation.messages import ReplaceMode

media_root = str(native_inputs_root())  # profile 保留的媒体，随会话一并删除

# 导出单个会话及其消息（SessionExport：.session 行，.messages）
export = store.maintenance.export_session("sess_abc123")

# 导出所有会话（含消息）
all_exports = store.maintenance.export_all(source="cli")

# 删除旧会话（仅已结束的会话）；返回 PruneResult(count, deleted_ids)
result = store.maintenance.prune_sessions(older_than_days=90, media_root=media_root)
result = store.maintenance.prune_sessions(older_than_days=30, source="telegram", media_root=media_root)

# 清空消息但保留会话记录
store.messages.replace_transcript("sess_abc123", [], ReplaceMode.DESTRUCTIVE)

# 删除会话及其所有消息；返回被删除的 ID
store.sessions.delete("sess_abc123", media_root=media_root)
```


## 数据库位置

默认路径：`~/.hermes/state.db`

该路径由 `hermes_constants.get_hermes_home()` 推导，默认解析为 `~/.hermes/`，或 `HERMES_HOME` 环境变量的值。

数据库文件、WAL 文件（`state.db-wal`）和共享内存文件（`state.db-shm`）均创建于同一目录。