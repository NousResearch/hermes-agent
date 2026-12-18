import type { WebhookFiltersCopy } from './types_webhook_filters'

export const zhHantWebhookFilters: WebhookFiltersCopy = {
  title: '篩選條件',
  hint: '只有符合所有篩選條件的事件才會啟動執行。留空則接受全部。',
  slackStarter: '某位作者的 Slack 頂層訊息',
  add: '新增篩選條件',
  remove: '移除篩選條件',
  field: '欄位',
  check: '判斷',
  value: '值',
  sample: '範例事件',
  preview: '用範例測試',
  previewHint: '在遮蔽後的範例上執行與即時事件相同的篩選檢查。不會執行任何指令碼、代理或工具，也不會儲存任何內容。',
  previewFailed: '無法預覽篩選條件',
  previewTimeout: '規則運算式檢查逾時。請嘗試更簡單的模式。',
  previewBusy: '其他預覽正在執行。請稍後再試。',
  updateRequired: '請更新此後端上的 Hermes 以儲存篩選條件。訂閱未建立。',
  wouldRun: '符合篩選條件',
  wouldIgnore: '不符合篩選條件',
  count: (n: number) => `${n} 個篩選條件`,
  fields: {
    author: '作者（使用者 ID）',
    channel: '頻道',
    thread: '所屬討論串',
    type: '事件類型'
  },
  ops: {
    contains: '包含',
    equals: '等於',
    exists: '存在',
    missing: '不存在',
    not_equals: '不等於',
    regex: '符合正規表示式'
  },
  samples: {
    noAuthor: '沒有作者的訊息',
    reply: '討論串回覆',
    root: '頂層訊息'
  },
  reasons: {
    field_present: '不符合：範例含有此欄位，但它必須不存在',
    group_failed: '不符合：群組條件未滿足',
    invalid: '不符合：篩選條件不完整',
    matched: '符合',
    missing_field: '不符合：範例中此欄位沒有值',
    not_previewable: '未預覽：此條件會讀取磁碟上的檔案',
    value_mismatch: '不符合：值不同'
  }
}
