import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const zhHantSuggestionOffers: SuggestionOffersCopy = {
  title: '建議',
  stepLine: '一次性步驟。開啟一份由你自己傳送的草稿。',
  jobLine: (schedule: string) => `依排程重複：${schedule}`,
  forGoal: (goal: string) => `對應目標：${goal}`,
  openDraft: '開啟草稿',
  schedule: '排程',
  dismiss: '略過',
  showAll: (count: number) => `顯示全部 ${count} 則`,
  showFewer: '收合',
  draftReady: '草稿已放入訊息框。編輯後傳送，或清除以取消。尚未執行任何內容。',
  scheduled: (title: string) => `已設定「${title}」。將依排程執行。`,
  dismissFailed: '無法略過此建議，請再試一次。',
  acceptFailed: '無法開啟此建議，請再試一次。'
}
