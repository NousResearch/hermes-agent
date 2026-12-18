import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The rendered HTML preview's Publish dialog (`preview.publish`).
export const zhHantPublish: TranslationOverride<Translations['preview']['publish']> = {
  button: '發布',
  tip: '以選定的存取範圍發布此應用程式',
  title: '發布此應用程式',
  description: '選擇誰可以開啟它。只能選擇已安裝託管方能強制執行的存取範圍；否則它仍是這台電腦上的私人預覽。',
  loading: '正在檢查已安裝的發布託管方…',
  loadFailed: r => `無法檢查發布狀態：${r}`,
  noHost: '未安裝發布託管方，因此不會有任何內容離開這台電腦。它仍是這裡的私人預覽。',
  audienceLegend: '誰可以開啟',
  audiences: { only_me: '僅限我自己', named_people: '指定的人', organization: '我的組織', public: '任何擁有連結的人' },
  enforcedBy: h => `由 ${h} 強制執行`,
  notEnforced: '沒有已安裝的託管方能強制執行此範圍',
  hostLegend: '託管方',
  viewersLabel: '可以開啟的人',
  viewersPlaceholder: 'name@example.com, other@example.com',
  disclosure: (f, s, d, h) => `將從 ${d} 上傳 ${f} 個檔案（${s}）到 ${h}。`,
  publish: '發布',
  releaseUpdate: '向同一連結發布更新',
  working: '處理中…',
  checkStatus: '檢查狀態',
  withdraw: '撤回',
  liveBadge: '已上線',
  draftBadge: '有草稿變更',
  withdrawnBadge: '已撤回',
  recordLine: (h, r, a) => `${h} · 修訂 ${r} · ${a}`,
  viewersLine: v => `已分享給 ${v}`,
  draftNote: r => `發布後已編輯：連結仍提供修訂 ${r}。`,
  withdrawnNote: '託管方已確認不再提供。你的檔案未變更。',
  lastError: m => `上次嘗試失敗：${m}`
}
