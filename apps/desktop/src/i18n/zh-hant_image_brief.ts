import type { ImageBriefCopy } from './types_image_brief'

export const zhHantImageBrief: ImageBriefCopy = {
  menuItem: '圖像簡報…',
  title: '圖像簡報',
  description: '下一張圖像的草稿需求。這裡不會產生任何內容：準備好後在聊天中要求產生圖像。',
  shapeLabel: '形狀',
  shapeNames: { landscape: '橫向', square: '方形', portrait: '直向' },
  shapeUnset: '未設定',
  textLabel: '需原樣保留的文字',
  textPlaceholder: '例如：夏季特賣',
  textHint: '將逐字顯示在圖像中。',
  referenceLabel: '參考圖像',
  referencePlaceholder: '路徑或 URL',
  optional: '（選填）',
  starterLabel: '起始範本',
  starterNone: '無',
  starterNames: {
    poster: '海報',
    'social-post': '社群貼文',
    infographic: '資訊圖表',
    'product-shot': '產品照',
    banner: '橫幅'
  },
  backendLabel: '目前的圖像後端',
  backendValue: (provider, model) => (model ? `${provider} · ${model}` : provider),
  backendNone: '尚未設定圖像後端',
  backendShapes: shapes => `支援：${shapes}`,
  providerSize: '服務商尺寸',
  converted: (intent, shape, size) => `此後端無法產生「${intent}」圖像：將改用 ${shape}（${size}）。`,
  statusDraft: '草稿，未確認',
  statusConfirmed: '已針對此後端確認',
  statusNeedsReconfirm: '確認後後端已變更',
  statusEdited: '確認後已編輯：產生下一張圖像前請重新確認',
  changedTarget: (pinned, active) =>
    `已確認目標：${pinned}。目前後端為 ${active}。在你確認新目標或清除簡報之前，圖像產生將暫停。`,
  unsavedHint: '確認前請先儲存修改。',
  save: '儲存草稿',
  confirm: '確認目標',
  confirmChanged: '確認新目標',
  clear: '清除簡報',
  working: '處理中…',
  loadFailed: '無法從此後端載入圖像簡報。'
}
