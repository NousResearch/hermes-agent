---
sidebar_position: 4
title: "Memory Providers"
description: "外部记忆提供者插件 — Honcho、OpenViking、Mem0、Hindsight、EverOS、Holographic、Supermemory、ByteRover、RetainDB"
---

# Memory Providers

外部记忆提供者插件，为 Agent 提供跨会话的持久化知识，超越内置的 MEMORY.md 和 USER.md。同一时间只能激活**一个**外部提供者——内置记忆始终与其并行工作。

## 快速开始

```bash
hermes memory setup      # 交互式选择器 + 配置
hermes memory status     # 查看当前激活状态
hermes memory off        # 禁用外部提供者
```

也可以通过 `hermes plugins` → Provider Plugins → Memory Provider 选择激活的记忆提供者。

或在 `~/.hermes/config.yaml` 中手动设置：

```yaml
memory:
  provider: openviking   # 或 honcho, mem0, hindsight, everos, holographic, supermemory, byterover, retaindb
```

## 工作原理

当记忆提供者激活时，Hermes 会自动：

1. **注入提供者上下文**到系统 prompt（提示词）中（提供者已知的内容）
2. **在每轮对话前预取相关记忆**（后台非阻塞）
3. **在每次响应后将对话轮次同步**到提供者
4. **在会话结束时提取记忆**（适用于支持此功能的提供者）
5. **将内置记忆写入镜像**到外部提供者
6. **添加提供者专属工具**，使 Agent 能够搜索、存储和管理记忆

内置记忆（MEMORY.md / USER.md）继续按原有方式工作。外部提供者是增量叠加的。

## 可用提供者

### Honcho

:::info[插件目录]
Honcho 由 [Plastic Labs](https://github.com/plastic-labs/honcho/tree/main/hermes-plugin-honcho) 维护，从[插件目录](./plugins.md)安装，不再随 Hermes 内置。它就是之前内置的同一个提供者：工具、配置文件和 `hermes honcho` 命令都没有变化。
:::

AI 原生的跨会话用户建模，具备辩证推理、会话范围上下文注入、语义搜索和持久化结论。基础上下文现在包含会话摘要以及用户表示和 peer card，使 Agent 能感知已讨论的内容。

| | |
|---|---|
| **适合场景** | 具有跨会话上下文的多 Agent 系统、用户-Agent 对齐 |
| **依赖** | `hermes plugins install honcho`（同时安装 `honcho-ai` SDK）；[API key](https://app.honcho.dev) 或自托管实例 |
| **数据存储** | Honcho Cloud 或自托管 |
| **费用** | Honcho 定价（云端）/ 免费（自托管） |

**工具（5 个）：** `honcho_profile`（读取/更新 peer card）、`honcho_search`（语义搜索）、`honcho_context`（会话上下文——摘要、表示、card、消息）、`honcho_reasoning`（LLM 合成）、`honcho_conclude`（创建/删除结论）

**架构：** 双层上下文注入——基础层（会话摘要 + 表示 + peer card，按 `contextCadence` 刷新）加上辩证补充层（LLM 推理，按 `dialecticCadence` 刷新）。辩证层根据基础上下文是否存在，自动选择冷启动 prompt（通用用户事实）或热 prompt（会话范围上下文）。

**三个正交配置项**独立控制成本和深度：

- `contextCadence` — 基础层刷新频率（API 调用频率）
- `dialecticCadence` — 辩证 LLM 触发频率（LLM 调用频率）
- `dialecticDepth` — 每次辩证调用的 `.chat()` 轮数（1–3，推理深度）

**安装向导：**
```bash
hermes memory setup        # 选择 "honcho" — 运行 Honcho 专属的安装后配置
```

旧版 `hermes honcho setup` 命令仍然有效（现在会重定向到 `hermes memory setup`），但只有在 Honcho 被选为激活记忆提供者后才会注册。

**配置：** `$HERMES_HOME/honcho.json`（智能体本地）或 `~/.honcho/config.json`（全局）。解析顺序：`$HERMES_HOME/honcho.json` > `~/.hermes/honcho.json` > `~/.honcho/config.json`。参见[插件 README](https://github.com/plastic-labs/honcho/tree/main/hermes-plugin-honcho)和 [Honcho 集成指南](https://docs.honcho.dev/v3/guides/integrations/hermes)。

<details>
<summary>完整配置参考</summary>

| 键 | 默认值 | 描述 |
|-----|---------|-------------|
| `apiKey` | -- | 来自 [app.honcho.dev](https://app.honcho.dev) 的 API key |
| `baseUrl` | -- | 自托管 Honcho 的 Base URL |
| `peerName` | -- | 用户 peer 身份 |
| `aiPeer` | host key | AI peer 身份（每个智能体一个） |
| `workspace` | host key | 共享 workspace ID |
| `contextTokens` | `null`（无上限） | 每轮自动注入上下文的 token 预算。按词边界截断 |
| `contextCadence` | `1` | `context()` API 调用之间的最小轮数（基础层刷新） |
| `dialecticCadence` | `2` | `peer.chat()` LLM 调用之间的最小轮数。建议 1–5。仅适用于 `hybrid`/`context` 模式 |
| `dialecticDepth` | `1` | 每次辩证调用的 `.chat()` 轮数。限制在 1–3。第 0 轮：冷/热 prompt，第 1 轮：自我审计，第 2 轮：调和 |
| `dialecticDepthLevels` | `null` | 可选的每轮推理级别数组，例如 `["minimal", "low", "medium"]`。覆盖比例默认值 |
| `dialecticReasoningLevel` | `'low'` | 基础推理级别：`minimal`、`low`、`medium`、`high`、`max` |
| `dialecticDynamic` | `true` | 为 `true` 时，模型可通过工具参数在每次调用时覆盖推理级别 |
| `dialecticMaxChars` | `600` | 注入系统 prompt 的辩证结果最大字符数 |
| `recallMode` | `'hybrid'` | `hybrid`（自动注入 + 工具）、`context`（仅注入）、`tools`（仅工具） |
| `writeFrequency` | `'async'` | 消息刷新时机：`async`（后台线程）、`turn`（同步）、`session`（会话结束时批量）或整数 N |
| `saveMessages` | `true` | 是否将消息持久化到 Honcho API |
| `observationMode` | `'directional'` | `directional`（全部开启）或 `unified`（共享池）。通过 `observation` 对象覆盖 |
| `messageMaxChars` | `25000` | 每条消息的最大字符数（超出时分块） |
| `dialecticMaxInputChars` | `10000` | 传入 `peer.chat()` 的辩证查询输入最大字符数 |
| `sessionStrategy` | `'per-directory'` | `per-directory`、`per-repo`、`per-session`、`global` |

</details>

<details>
<summary>最简 honcho.json（云端）</summary>

```json
{
  "apiKey": "your-key-from-app.honcho.dev",
  "hosts": {
    "hermes": {
      "enabled": true,
      "aiPeer": "hermes",
      "peerName": "your-name",
      "workspace": "hermes"
    }
  }
}
```

</details>

<details>
<summary>最简 honcho.json（自托管）</summary>

```json
{
  "baseUrl": "http://localhost:8000",
  "hosts": {
    "hermes": {
      "enabled": true,
      "aiPeer": "hermes",
      "peerName": "your-name",
      "workspace": "hermes"
    }
  }
}
```

</details>

:::tip[从 `hermes honcho` 迁移]
如果你之前使用过 `hermes honcho setup`，你的配置和所有服务端数据均完好无损。只需通过安装向导重新启用，或手动设置 `memory.provider: honcho`，即可通过新系统重新激活。
:::

**多 peer 配置：**

Honcho 将对话建模为 peer 之间的消息交换——每个 Hermes 智能体对应一个用户 peer 加一个 AI peer，共享同一个 workspace。workspace 是共享环境：用户 peer 在各智能体间全局共享，每个 AI peer 拥有独立身份。每个 AI peer 从自身的观察中独立构建表示/card，因此 `coder` 智能体保持代码导向，而 `writer` 智能体针对同一用户保持编辑导向。

映射关系：

| 概念 | 含义 |
|---------|-----------|
| **Workspace** | 共享环境。同一 workspace 下的所有 Hermes 智能体共享同一用户身份。 |
| **用户 peer**（`peerName`） | 人类用户。在 workspace 内跨智能体共享。 |
| **AI peer**（`aiPeer`） | 每个 Hermes 智能体一个。host key `hermes` → 默认；其他智能体使用 `hermes.<profile>`。 |
| **Observation** | 每个 peer 的开关，控制 Honcho 从哪些消息中建模。`directional`（默认，全部开启）或 `unified`（单一观察者池）。 |

### 新建智能体，创建新 Honcho peer [#新建-profile创建新-honcho-peer]

```bash
hermes profile create coder --clone
```

`--clone` 在 `honcho.json` 中创建一个 `hermes.coder` host 块，包含 `aiPeer: "coder"`、共享的 `workspace`、继承的 `peerName`、`recallMode`、`writeFrequency`、`observation` 等。AI peer 会在 Honcho 中提前创建，确保在第一条消息之前就已存在。

### 为现有智能体补充 Honcho peer [#为现有-profile-补充-honcho-peer]

```bash
hermes honcho sync
```

扫描所有 Hermes 智能体，为没有 host 块的智能体创建 host 块，从默认 `hermes` 块继承设置，并提前创建新的 AI peer。幂等操作——跳过已有 host 块的智能体。

### 每个智能体的 observation 配置 [#每个-profile-的-observation-配置]

每个 host 块可以独立覆盖 observation 配置。示例：一个以代码为中心的智能体，AI peer 观察用户但不自我建模：

```json
"hermes.coder": {
  "aiPeer": "coder",
  "observation": {
    "user": { "observeMe": true, "observeOthers": true },
    "ai":   { "observeMe": false, "observeOthers": true }
  }
}
```

**Observation 开关（每个 peer 一组）：**

| 开关 | 效果 |
|--------|--------|
| `observeMe` | Honcho 根据该 peer 自身的消息构建其表示 |
| `observeOthers` | 该 peer 观察另一 peer 的消息（用于跨 peer 推理） |

通过 `observationMode` 使用预设：

- **`"directional"`**（默认）——四个标志全部开启。完全互相观察；启用跨 peer 辩证。
- **`"unified"`**——用户 `observeMe: true`，AI `observeOthers: true`，其余为 false。单一观察者池；AI 对用户建模但不自我建模，用户 peer 仅自我建模。

通过 [Honcho 控制台](https://app.honcho.dev) 设置的服务端开关优先于本地默认值——在会话初始化时同步回来。

参见 [Honcho 页面](./honcho.md#观察模式定向-vs-统一) 获取完整的 observation 参考。

<details>
<summary>完整 honcho.json 示例（多智能体）</summary>

```json
{
  "apiKey": "your-key",
  "workspace": "hermes",
  "peerName": "eri",
  "hosts": {
    "hermes": {
      "enabled": true,
      "aiPeer": "hermes",
      "workspace": "hermes",
      "peerName": "eri",
      "recallMode": "hybrid",
      "writeFrequency": "async",
      "sessionStrategy": "per-directory",
      "observation": {
        "user": { "observeMe": true, "observeOthers": true },
        "ai": { "observeMe": true, "observeOthers": true }
      },
      "dialecticReasoningLevel": "low",
      "dialecticDynamic": true,
      "dialecticCadence": 2,
      "dialecticDepth": 1,
      "dialecticMaxChars": 600,
      "contextCadence": 1,
      "messageMaxChars": 25000,
      "saveMessages": true
    },
    "hermes.coder": {
      "enabled": true,
      "aiPeer": "coder",
      "workspace": "hermes",
      "peerName": "eri",
      "recallMode": "tools",
      "observation": {
        "user": { "observeMe": true, "observeOthers": false },
        "ai": { "observeMe": true, "observeOthers": true }
      }
    },
    "hermes.writer": {
      "enabled": true,
      "aiPeer": "writer",
      "workspace": "hermes",
      "peerName": "eri"
    }
  },
  "sessions": {
    "/home/user/myproject": "myproject-main"
  }
}
```

</details>

参见[插件 README](https://github.com/plastic-labs/honcho/tree/main/hermes-plugin-honcho)和 [Honcho 集成指南](https://docs.honcho.dev/v3/guides/integrations/hermes)。

#### 从内置 Honcho 升级

早期 Hermes 版本内置了 Honcho。如果某个智能体仍配置 `memory.provider: honcho`，Hermes 会在下次启动或运行 `hermes update` 时自动安装插件目录中的插件——你的 `~/.honcho/config.json`（或 `$HERMES_HOME/honcho.json`）、host 块、peer 和会话映射都按原样读取，记忆不会丢失。如需手动安装，或启动时机器无法联网，请运行 `hermes plugins install honcho`。


---

### OpenViking

由 Volcengine（ByteDance）提供的上下文数据库，具备文件系统式知识层级、分层检索，以及自动将记忆提取为 6 个类别的功能。

| | |
|---|---|
| **适合场景** | 具有结构化浏览功能的自托管知识管理 |
| **依赖** | 独立部署的 OpenViking 服务器；通过 `hermes memory setup` 准备 Hermes 端依赖 |
| **数据存储** | 自托管（本地或云端） |
| **费用** | 免费（开源，AGPL-3.0） |

**工具：** `viking_search`（语义搜索）、`viking_read`（分层：摘要/概览/全文）、`viking_browse`（文件系统导航）、`viking_remember`（存储事实）、`viking_add_resource`（导入 URL/文档）

**安装：**
```bash
# 使用独立部署的 OpenViking 服务器，不要安装到 Hermes 的依赖环境
openviking-server init
openviking-server doctor
openviking-server

# 然后配置 Hermes
hermes memory setup    # 选择 "openviking"
# 或手动配置：
hermes config set memory.provider openviking
echo "OPENVIKING_ENDPOINT=http://localhost:1933" >> ~/.hermes/.env
```

当端点为本地地址且没有进程在监听时，Hermes 会在后台启动 `openviking-server`。该服务器会获得你的模型提供商密钥（供其嵌入和 VLM 模型使用）、你的 `HOME` 与 `OPENVIKING_CONFIG_FILE`，但绝不会获得机器人、网关或中继令牌，也不会获得 Hermes 的 `PYTHONPATH`。服务器需要的其他设置请写入 `ov.conf`。

**主要特性：**
- 分层上下文加载：L0（约 100 tokens）→ L1（约 2k）→ L2（完整）
- 会话提交时自动提取记忆（profile、偏好、实体、事件、案例、模式）
- `viking://` URI 方案用于层级知识浏览

---

### Mem0

服务端 LLM 事实提取，具备语义搜索、重排序和自动去重功能。

| | |
|---|---|
| **适合场景** | 免维护的记忆管理——Mem0 自动处理提取 |
| **依赖** | `hermes memory setup` 通过 PM 准备 Mem0 SDK；API key 或自托管/OSS 服务配置 |
| **数据存储** | Mem0 Cloud |
| **费用** | Mem0 定价 |

**工具：** `mem0_profile`（所有已存储记忆）、`mem0_search`（语义搜索 + 重排序）、`mem0_conclude`（逐字存储事实）

**安装：**
```bash
hermes memory setup    # 选择 "mem0"
# 或手动配置：
hermes config set memory.provider mem0
echo "MEM0_API_KEY=your-key" >> ~/.hermes/.env
```

**配置：** `$HERMES_HOME/mem0.json`

| 键 | 默认值 | 描述 |
|-----|---------|-------------|
| `user_id` | `hermes-user` | 用户标识符 |
| `agent_id` | `hermes` | Agent 标识符 |

---

### Hindsight

具备知识图谱、实体解析和多策略检索的长期记忆。`hindsight_reflect` 工具提供其他提供者均不具备的跨记忆合成能力。自动保留完整对话轮次（包括工具调用），并进行会话级文档追踪。

| | |
|---|---|
| **适合场景** | 基于知识图谱的实体关系召回 |
| **依赖** | 云端：来自 [ui.hindsight.vectorize.io](https://ui.hindsight.vectorize.io) 的 API key。本地：LLM API key（OpenAI、Groq、OpenRouter 等） |
| **数据存储** | Hindsight Cloud 或本地嵌入式 PostgreSQL |
| **费用** | Hindsight 定价（云端）或免费（本地） |

**工具：** `hindsight_retain`（带实体提取的存储）、`hindsight_recall`（多策略搜索）、`hindsight_reflect`（跨记忆合成）

**安装：**
```bash
hermes memory setup    # 选择 "hindsight"
# 或手动配置：
hermes config set memory.provider hindsight
echo "HINDSIGHT_API_KEY=your-key" >> ~/.hermes/.env
```

安装向导会自动安装依赖，并仅安装所选模式所需的内容（云端用 `hindsight-client`，本地用 `hindsight-all`）。需要 `hindsight-client >= 0.4.22`（会话启动时若版本过旧则自动升级）。

**本地模式 UI：** `hindsight-embed -p hermes ui start`

**配置：** `$HERMES_HOME/hindsight/config.json`

| 键 | 默认值 | 描述 |
|-----|---------|-------------|
| `mode` | `cloud` | `cloud`、`local_embedded` 或 `local_external` |
| `bank_id` | `hermes` | 记忆库标识符 |
| `recall_budget` | `mid` | 召回彻底程度：`low` / `mid` / `high` |
| `memory_mode` | `hybrid` | `hybrid`（上下文 + 工具）、`context`（仅自动注入）、`tools`（仅工具） |
| `auto_retain` | `true` | 自动保留对话轮次 |
| `auto_recall` | `true` | 每轮对话前自动召回记忆 |
| `retain_async` | `true` | 在服务器上异步处理保留操作 |
| `retain_context` | `conversation between Hermes Agent and the User` | 保留记忆的上下文标签 |
| `retain_tags` | — | 应用于保留记忆的默认标签；与每次工具调用的标签合并 |
| `retain_source` | — | 附加到保留记忆的可选 `metadata.source` |
| `retain_user_prefix` | `User` | 自动保留的对话记录中用户轮次前的标签 |
| `retain_assistant_prefix` | `Assistant` | 自动保留的对话记录中助手轮次前的标签 |
| `recall_tags` | — | 召回时用于过滤的标签 |

完整配置参考参见[插件 README](https://github.com/NousResearch/hermes-agent/blob/main/plugins/memory/hindsight/README.md)。

---

### Holographic

本地 SQLite 事实存储，具备 FTS5 全文搜索、信任评分和 HRR（Holographic Reduced Representations，全息降维表示）用于组合代数查询。

| | |
|---|---|
| **适合场景** | 无外部依赖的纯本地高级检索记忆 |
| **依赖** | 无（SQLite 始终可用）。NumPy 可选，用于 HRR 代数。 |
| **数据存储** | 本地 SQLite |
| **费用** | 免费 |

**工具：** `fact_store`（9 个动作：add、search、probe、related、reason、contradict、update、remove、list）、`fact_feedback`（有用/无用评分，用于训练信任评分）

**安装：**
```bash
hermes memory setup    # 选择 "holographic"
# 或手动配置：
hermes config set memory.provider holographic
```

**配置：** `plugins.hermes-memory-store` 下的 `config.yaml`

| 键 | 默认值 | 描述 |
|-----|---------|-------------|
| `db_path` | `$HERMES_HOME/memory_store.db` | SQLite 数据库路径 |
| `auto_extract` | `false` | 会话结束时自动提取事实 |
| `default_trust` | `0.5` | 默认信任评分（0.0–1.0） |

**独特能力：**
- `probe` — 针对特定实体的代数召回（某人/某物的所有事实）
- `reason` — 跨多个实体的组合 AND 查询
- `contradict` — 自动检测冲突事实
- 信任评分，带非对称反馈（有用 +0.05 / 无用 -0.10）

---

### ByteRover 与 RetainDB（Hermes Labs）

:::caution[Hermes Labs 插件：不提供支持]
ByteRover 和 RetainDB 曾内置于 Hermes，现在作为 [Hermes Labs](https://github.com/NousResearch/hermes-labs-plugins) 插件从插件目录安装：由 Nous Research 构建，**不提供支持**，今后很可能不再维护，欢迎社区修复。已配置 `memory.provider: byterover` 或 `retaindb` 的智能体会自动安装该插件，并收到一次性提示。
:::

**ByteRover**：通过外部 `brv` CLI 实现持久化记忆（分层知识树 + 分层检索），本地优先，可选云端同步（`BRV_API_KEY`）。工具：`brv_query`、`brv_curate`、`brv_status`。

```bash
npm install -g byterover-cli          # brv CLI（需单独安装）
hermes plugins install byterover
hermes config set memory.provider byterover
```

**RetainDB**：云端记忆 API（付费 RetainDB 账号，`RETAINDB_API_KEY`；自托管实例用 `RETAINDB_BASE_URL`），混合搜索覆盖 7 种记忆类型。

```bash
hermes plugins install retaindb
hermes config set memory.provider retaindb
echo "RETAINDB_API_KEY=your-key" >> ~/.hermes/.env
```

---

### Supermemory

语义长期记忆，具备 profile 召回、语义搜索、显式记忆工具，以及逐轮对话捕获（每个会话每 4 小时一个文档）。

| | |
|---|---|
| **适合场景** | 带用户 profile 和会话级图谱构建的语义召回 |
| **依赖** | `hermes memory setup` 通过 PM 准备 Supermemory SDK；[云端 API key](http://app.supermemory.ai/integrations?connect=hermes)，或[自托管服务器](https://supermemory.ai/docs/self-hosting/overview) |
| **数据存储** | Supermemory 云端或自托管 |
| **费用** | 云端按 Supermemory 定价 / 自托管免费 |

**工具：** `supermemory_store`（保存显式记忆）、`supermemory_search`（语义相似度搜索）、`supermemory_forget`（按 ID 或最佳匹配查询遗忘）、`supermemory_profile`（持久化 profile + 近期上下文）

**安装：**
```bash
hermes memory setup    # 选择 "supermemory"
# 或手动配置：
hermes config set memory.provider supermemory
echo 'SUPERMEMORY_API_KEY=***' >> ~/.hermes/.env
```

自托管安装：

```bash
npx supermemory local
```

在运行 `hermes memory setup` **之前**，先在
`$HERMES_HOME/supermemory.json` 中设置 `base_url`：

```json
{
  "base_url": "http://localhost:6767"
}
```

然后运行 `hermes memory setup` 并输入本地服务器打印的 API key。先配置端点可确保安装连接探测也只访问本地服务器。

**配置：** `$HERMES_HOME/supermemory.json`

| 键 | 默认值 | 描述 |
|-----|---------|-------------|
| `base_url` | `https://api.supermemory.ai` | 托管或自托管 Supermemory 的 API 端点。优先级高于 `SUPERMEMORY_BASE_URL`。 |
| `container_tag` | `hermes` | 用于搜索和写入的容器标签。支持 `{identity}` 模板用于智能体范围隔离。 |
| `auto_recall` | `true` | 在每轮对话前注入相关记忆上下文 |
| `auto_capture` | `true` | 每次响应后存储清理过的用户-助手轮次 |
| `max_recall_results` | `10` | 格式化为上下文的最大召回条目数 |
| `profile_frequency` | `50` | 在第一轮及每 N 轮包含 profile 事实 |
| `capture_mode` | `all` | 默认跳过过短或无意义的轮次 |
| `search_mode` | `hybrid` | 搜索模式：`hybrid`、`memories` 或 `documents` |
| `api_timeout` | `5.0` | SDK 请求的超时时间 |

**环境变量：** `SUPERMEMORY_API_KEY`（必填）、`SUPERMEMORY_BASE_URL`（未配置 `base_url` 时的兼容回退）、`SUPERMEMORY_CONTAINER_TAG`（覆盖配置）。

Base URL 优先级为 `supermemory.json` → `SUPERMEMORY_BASE_URL` → `https://api.supermemory.ai`。SDK 操作和安装/状态探测都会使用解析后的同一端点。

**主要特性：**
- 自动上下文隔离——从捕获的轮次中剥离已召回的记忆，防止递归记忆污染
- 逐轮捕获——每轮完成后立即写入，每个会话每 4 小时一个文档
- 失败的轮次写入会重试（至少一次语义）：下一轮、会话结束、`/reset` 或关闭时
- 端到端自托管路由——SDK 和探测请求使用同一配置端点
- 在第一轮及可配置间隔注入 profile 事实
- **智能体范围容器**——在 `container_tag` 中使用 `{identity}`（例如 `hermes-{identity}` → `hermes-coder`），按 Hermes 智能体隔离记忆
- **多容器模式**——启用 `enable_custom_container_tags` 并配置 `custom_containers` 列表，让 Agent 跨命名容器读写。自动操作（同步、预取）保持在主容器上。

<details>
<summary>多容器示例</summary>

```json
{
  "container_tag": "hermes",
  "enable_custom_container_tags": true,
  "custom_containers": ["project-alpha", "shared-knowledge"],
  "custom_container_instructions": "Use project-alpha for coding context."
}
```

</details>

**支持：** [Discord](https://supermemory.link/discord) · [support@supermemory.com](mailto:support@supermemory.com)

---

### EverOS

:::info[插件目录]
EverOS 由 [EverMind AI](https://github.com/EverMind-AI/EverOS/tree/main/plugins/hermes) 维护，通过[插件目录](./plugins.md)安装（`hermes plugins install everos`）。
:::

本地优先、原生 Markdown 存储的长期记忆提供者，由本地 EverOS 服务（`~/.everos/`）驱动。所有记忆以可读可编辑的纯 Markdown 文件保存，配合本地 SQLite 与 LanceDB 索引实现混合检索（向量 + BM25 + 标量过滤），并区分用户画像/情景记忆与智能体案例/技能双轨。每轮自动召回与捕获，不向模型注入额外工具定义。

| | |
|---|---|
| **最适合** | 本地优先、透明可审阅的纯 Markdown 记忆，并跨多个编程与自主智能体共享 |
| **依赖** | `hermes plugins install everos`（Hermes 侧零额外 Python 依赖）+ 本地 `everos` 服务（`pip install everos && everos init`） |
| **数据存储** | 本地 Markdown 文件 + SQLite / LanceDB 索引（`~/.everos/`） |
| **费用** | 免费（Apache-2.0 开源；使用你在 `~/.everos/everos.toml` 中配置的 LLM/Embedding 提供商） |

**工具：** 无（每轮自动预取与捕获，零工具 Schema 开销）

**安装：**
```bash
# 1. 安装并初始化 EverOS（在 ~/.everos/everos.toml 中配置 LLM/Embedding）
pip install everos && everos init

# 2. 从插件目录安装 Hermes 提供者
hermes plugins install everos
hermes memory setup     # 选择 "everos"
hermes memory status    # 确认提供者已激活且 EverOS 健康
```

若本地 EverOS 未启动，插件可在智能体启动时按配置自动拉起服务（仅透传基础系统路径/区域变量与 `EVEROS_*` 配置，不会透传 Hermes 的模型密钥）。你也可以将 EverOS 的 `[llm].base_url` 指向 Hermes 的[订阅代理](./subscription-proxy.md)（`http://127.0.0.1:8645/v1`），直接复用 Hermes 托管订阅而无需额外配置静态 LLM API Key。

**配置：** `$HERMES_HOME/everos.json`（由 `hermes memory setup` 生成）

| 键 | 默认值 | 描述 |
|-----|---------|-------------|
| `base_url` | `http://127.0.0.1:8000` | 本地 EverOS HTTP API 地址 |
| `user_id` | 系统账号名 | 用户记忆轨的开发者身份标识 |
| `agent_id` | `hermes` | 智能体案例/技能轨的共享标识 |
| `query_max_units` | `500` | 召回查询加权长度上限（中日韩字符计 2 单位） |
| `everos_dir` | — | 可选的 EverOS 源码目录，用于自动启动其虚拟环境 |
| `start_cmd` | `everos server start` | 端点未监听时的自动启动命令 |

完整说明参见 [EverOS Hermes 插件 README](https://github.com/EverMind-AI/EverOS/tree/main/plugins/hermes#readme)。

---

## 提供者对比

| 提供者 | 存储 | 费用 | 工具数 | 依赖 | 独特特性 |
|----------|---------|------|-------|-------------|----------------|
| **Honcho** | 云端 | 付费 | 5 | `honcho-ai` | 辩证用户建模 + 会话范围上下文 |
| **OpenViking** | 自托管 | 免费 | 5 | `openviking` + 服务器 | 文件系统层级 + 分层加载 |
| **Mem0** | 云端 | 付费 | 3 | `mem0ai` | 服务端 LLM 提取 |
| **Hindsight** | 云端/本地 | 免费/付费 | 3 | `hindsight-client` | 知识图谱 + reflect 合成 |
| **Holographic** | 本地 | 免费 | 2 | 无 | HRR 代数 + 信任评分 |
| **Supermemory** | 云端/自托管 | 免费/付费 | 4 | `supermemory` | 上下文隔离 + 会话图谱导入 + 多容器 |
| **EverOS** | 本地（Markdown） | 免费 | 0（自动） | `hermes plugins install everos` + 服务器 | 纯 Markdown 透明存储 + 混合检索 + 用户/智能体双轨 |
| **ByteRover**（Hermes Labs，不提供支持） | 本地/云端 | 免费/付费 | 3 | `hermes plugins install byterover` + `brv` CLI | 预压缩提取 |
| **RetainDB**（Hermes Labs，不提供支持） | 云端 | 付费 | 10 | `hermes plugins install retaindb` | 增量压缩 |

## 智能体隔离 [#profile-隔离]

每个提供者的数据按 [智能体](../profiles.md) 隔离：

- **本地存储提供者**（Holographic、ByteRover）使用 `$HERMES_HOME/` 路径，各智能体路径不同
- **配置文件提供者**（Honcho、Mem0、Hindsight、Supermemory、EverOS）将配置存储在 `$HERMES_HOME/` 中，每个智能体拥有独立凭证
- **云端提供者**（RetainDB）自动派生智能体范围的项目名称
- **环境变量提供者**（OpenViking）通过每个智能体的 `.env` 文件配置

ByteRover 和 RetainDB 没有找到维护者，因此移入 [Hermes Labs](https://github.com/NousResearch/hermes-labs-plugins) 仓库（由 Nous Research 构建，不提供支持）。`hermes update` 或下一次 Agent 启动会为配置了它们的智能体安装插件目录中的插件，并提示一次它现在是不受支持的 Hermes Labs 插件。你的配置、数据目录和密钥保持不变。

## 构建记忆提供者

参见[开发者指南：Memory Provider 插件](../../developer-guide/memory-provider-plugin.md)了解如何创建自己的提供者。
