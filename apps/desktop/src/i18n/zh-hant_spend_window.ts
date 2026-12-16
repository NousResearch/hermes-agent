import type { SpendWindowCopy } from './types_spend_window'

export const zhHantSpendWindow: SpendWindowCopy = {
  custom: '自訂',
  from: '開始',
  to: '結束',
  provider: '供應商',
  source: '來源',
  allProviders: '所有供應商',
  allSources: '所有來源',
  export: '匯出',
  exported: '已匯出用量時段',
  loading: '正在載入請求…',
  retry: '重試',
  empty: '此時段內沒有記錄的請求。',
  invalidRange: '請選擇晚於開始時間、且不超過 366 天的結束時間。',
  unsupported: '此版本 Hermes 尚未記錄個別請求。請更新 Hermes 以使用自訂時段。',
  kind: '工作',
  requests: '請求',
  input: '輸入',
  cacheRead: '快取讀取',
  cacheWrite: '快取寫入',
  output: '輸出',
  observed: '已計費',
  estimated: '估算',
  kinds: { main: '對話', child: '子代理', auxiliary: '背景工作', total: '合計' },
  observedHint: '已計費為供應商回報的金額；估算依 Hermes 價格表計算。每個請求只計一次。',
  attributionOff:
    '未記錄每個請求攜帶了哪些工具結果（預設關閉；記錄內容只會保留在本機）。如需記錄，請在終端機執行 `hermes config set privacy.local_request_attribution true`，然後查看 `hermes insights`。',
  unrecorded: (replies, chats) =>
    `此時段內 ${chats} 個對話中的 ${replies} 則回覆沒有記錄的請求（Hermes 開始記錄請求之前的活動），未計入上方統計。`,
  unpriced: requests => `${requests} 個請求的模型沒有價格。`,
  partial: message => `部分代理無法回應：${message}`
}
