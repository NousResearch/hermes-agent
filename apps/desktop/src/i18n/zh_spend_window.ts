import type { SpendWindowCopy } from './types_spend_window'

export const zhSpendWindow: SpendWindowCopy = {
  custom: '自定义',
  from: '开始',
  to: '结束',
  provider: '提供商',
  source: '来源',
  allProviders: '所有提供商',
  allSources: '所有来源',
  export: '导出',
  exported: '已导出用量时段',
  loading: '正在加载请求…',
  retry: '重试',
  empty: '此时段内没有记录的请求。',
  invalidRange: '请选择晚于开始时间、且不超过 366 天的结束时间。',
  unsupported: '此版本 Hermes 尚未记录单个请求。请更新 Hermes 以使用自定义时段。',
  kind: '工作',
  requests: '请求',
  input: '输入',
  cacheRead: '缓存读取',
  cacheWrite: '缓存写入',
  output: '输出',
  observed: '已计费',
  estimated: '估算',
  kinds: { main: '对话', child: '子代理', auxiliary: '后台任务', total: '合计' },
  observedHint: '已计费为提供商报告的金额；估算按 Hermes 价格表计算。每个请求只计一次。',
  attributionOff:
    '未记录每个请求携带了哪些工具结果（默认关闭；记录内容只保留在本机）。如需记录，请在终端运行 `hermes config set privacy.local_request_attribution true`，然后查看 `hermes insights`。',
  unrecorded: (replies, chats) =>
    `此时段内 ${chats} 个对话中的 ${replies} 条回复没有记录的请求（Hermes 开始记录请求之前的活动），未计入上方统计。`,
  unpriced: requests => `${requests} 个请求的模型没有价格。`,
  partial: message => `部分代理无法响应：${message}`
}
