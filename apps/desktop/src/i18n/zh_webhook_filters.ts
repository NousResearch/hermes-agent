import type { WebhookFiltersCopy } from './types_webhook_filters'

export const zhWebhookFilters: WebhookFiltersCopy = {
  title: '过滤条件',
  hint: '只有满足所有过滤条件的事件才会启动运行。留空则接受全部。',
  slackStarter: '某位作者的 Slack 顶层消息',
  add: '添加过滤条件',
  remove: '移除过滤条件',
  field: '字段',
  check: '判断',
  value: '值',
  sample: '示例事件',
  preview: '用示例测试',
  previewHint: '在脱敏示例上运行网关匹配器。不会运行任何脚本、智能体或工具，也不会保存任何内容。',
  previewFailed: '无法预览过滤条件',
  previewTimeout: '正则表达式检查超时。请尝试更简单的模式。',
  previewBusy: '其他预览正在运行。请稍后重试。',
  updateRequired: '请更新此后端上的 Hermes 以保存过滤器。订阅未创建。',
  wouldRun: '符合筛选条件',
  wouldIgnore: '不符合筛选条件',
  count: (n: number) => `${n} 个过滤条件`,
  fields: {
    author: '作者（用户 ID）',
    channel: '频道',
    thread: '所属话题',
    type: '事件类型'
  },
  ops: {
    contains: '包含',
    equals: '等于',
    exists: '存在',
    missing: '不存在',
    not_equals: '不等于',
    regex: '匹配正则'
  },
  samples: {
    noAuthor: '无作者的消息',
    reply: '话题回复',
    root: '顶层消息'
  },
  reasons: {
    field_present: '不匹配：示例包含此字段，但它必须不存在',
    group_failed: '不匹配：分组条件未满足',
    invalid: '不匹配：过滤条件不完整',
    matched: '匹配',
    missing_field: '不匹配：示例中此字段没有值',
    not_previewable: '未预览：需要读取网关上的文件',
    value_mismatch: '不匹配：值不同'
  }
}
