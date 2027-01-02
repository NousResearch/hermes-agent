---
sidebar_position: 11
title: 模型目录
description: 远程托管的清单文件，驱动 OpenRouter 和 Nous Portal 的精选模型选择器列表。
---

# 模型目录

Hermes 从托管于文档站点旁的 JSON 清单中获取 **OpenRouter** 和 **Nous Portal** 的精选模型列表。这样维护者无需发布新的 `hermes-agent` 版本即可更新选择器列表。

当清单不可达时（离线、网络受阻、托管故障），Hermes 会静默回退到随 CLI 一同发布的仓库内置快照。清单永远不会导致选择器崩溃——最坏情况下，你看到的是与已安装版本捆绑的列表。

## 线上清单 URL

```
https://hermes-agent.nousresearch.com/docs/api/model-catalog.json
```

每次合并到 `main` 时，通过现有的 `deploy-site.yml` GitHub Pages 流水线发布。规范来源位于仓库的 `apps/docs/public/api/model-catalog.json`。请保持 `website/static/api/model-catalog.json` 与其字节一致，以兼容仍通过原始 GitHub URL 获取清单的已发布客户端。

## Schema（模式）

```json
{
  "version": 1,
  "updated_at": "2026-04-25T22:00:00Z",
  "metadata": {},
  "providers": {
    "openrouter": {
      "metadata": {},
      "models": [
        {"id": "moonshotai/kimi-k3",   "description": "recommended", "metadata": {}},
        {"id": "openai/gpt-5.4",       "description": ""}
      ]
    },
    "nous": {
      "metadata": {},
      "models": [
        {"id": "anthropic/claude-opus-4.7"},
        {"id": "moonshotai/kimi-k3"}
      ]
    }
  }
}
```

字段说明：

- **`version`** — 整数类型的 schema 版本号。未来的 schema 会递增此值；Hermes 拒绝处理版本号未知的清单，并回退到硬编码快照。
- **`metadata`** — 清单、provider 及模型级别的自由格式字典，支持任意键。Hermes 会忽略未知字段，因此你可以为条目添加注解（如 `"tier": "paid"`、`"tags": [...]` 等），无需协调 schema 变更。
- **`description`** — 仅限 OpenRouter。驱动选择器徽章文本（`"recommended"`、`"free"` 或空字符串）。Nous Portal 不使用此字段。
- **定价和上下文长度**不在清单中。这些数据在获取时来自各 provider 的实时 API（`/v1/models` 端点、models.dev）。

## 获取行为

| 时机 | 行为 |
|---|---|
| 未打开选择器 | 没有定期刷新任务。经典 CLI 和 TUI 启动时会在后台预热一次选择器缓存，可能会获取缺失或过期的清单以及提供商的模型列表。其他读取模型列表的操作也可能刷新清单 |
| `/model` 或 `hermes model` | 先显示已保存的列表；若磁盘缓存已过期，发送一次条件请求（`If-None-Match`）：`304` 或内容相同的 `200` 只重置缓存有效期，列表内容变化时才替换文件并通知已打开的选择器 |
| 磁盘缓存新鲜（< TTL） | 不请求清单。提供商的模型列表单独刷新 |
| 网络故障且有缓存 | 静默回退到缓存，输出一行日志 |
| 网络故障且无缓存 | 静默回退到仓库内置快照 |
| 清单未通过 schema 校验 | 视为不可达 |

缓存位置：`~/.hermes/cache/model_catalog.json`。

## 配置

```yaml
model_catalog:
  enabled: true
  url: https://hermes-agent.nousresearch.com/docs/api/model-catalog.json
  ttl_hours: 1
  providers: {}
```

将 `enabled` 设为 `false` 可完全禁用远程获取，始终使用仓库内置快照。

### 按 provider 覆盖 URL

第三方可使用相同 schema 自托管自己的精选列表。将某个 provider 指向自定义 URL：

```yaml
model_catalog:
  providers:
    openrouter:
      url: https://example.com/my-openrouter-curation.json
```

覆盖清单只需填充其关心的 provider 块，其他 provider 继续从主 URL 解析。

### OpenRouter 实时免费模型

清单按精选顺序列出 OpenRouter 模型 id；选择器随后会对照 OpenRouter 实时的 `/v1/models` 目录过滤该列表（工具支持、免费定价）。不在精选列表中的实时模型，若明确免费（`prompt` 与 `completion` 价格均存在且为零）并在 `supported_parameters` 中声明了 `tools`，会以 `free` 徽标追加在精选列表之后。缺少价格字段或未声明 `tools` 的条目不会被追加：这些默认值只对有人精选过的 id 生效。该行为同样适用于自定义的 OpenRouter 精选 URL：自定义列表保持其顺序，实时免费模型排在其后。若精选 id 全部未通过实时过滤，则原样返回上次保存的列表。

## 更新清单

维护者操作：

```bash
# 从仓库内硬编码列表重新生成（在编辑 hermes_cli/models.py 中的
# OPENROUTER_MODELS 或 _PROVIDER_MODELS["nous"] 后保持清单同步）。
python scripts/build_model_catalog.py
```

然后将生成的两个副本（`apps/docs/public/api/model-catalog.json` 和 `website/static/api/model-catalog.json`）的变更一同提交 PR 到 `main`。文档站点在合并后自动部署，新清单将在几分钟内生效。

你也可以直接手动编辑 JSON，用于不适合放入仓库内置快照的细粒度元数据变更——生成脚本只是便捷工具，并非唯一的真实来源。