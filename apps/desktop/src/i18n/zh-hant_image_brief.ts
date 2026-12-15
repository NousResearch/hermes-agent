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
  textHint: '僅儲存在此草稿中：如果圖像需要，請在聊天中說明。',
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
  loadFailed: '無法從此後端載入圖像簡報。',
  draftOnly:
    '文字、參考圖像和起始範本只是草稿備註：不會傳送給模型或圖像後端。確認只會鎖定下方的後端、形狀和尺寸。',
  resolved: (shape, size) => `將產生：${shape}（${size}）`,
  resolvedUnset: (shape, size) => `未設定形狀：將產生 ${shape}（${size}）`,
  resolvedDefault: '將使用後端預設的形狀和尺寸產生',
  staleWarning:
    '在你的確認送達之前，簡報或圖像後端已變更。未確認任何內容：請檢查更新後的資訊，然後重新確認。',
  unreadable: '已儲存的圖像簡報已損壞，無法讀取。清除後即可重新開始。',
  clearConfirm: '清除已儲存的圖像簡報？此操作無法復原。',
  clearUnreadableConfirm: '清除已損壞的圖像簡報？其內容無法復原，此操作無法撤銷。'
}
