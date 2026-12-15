import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const zhSuggestionOffers: SuggestionOffersCopy = {
  title: '建议',
  stepLine: '一次性步骤。打开一份由你自己发送的草稿。',
  jobLine: (schedule: string) => `按计划重复：${schedule}`,
  forGoal: (goal: string) => `对应目标：${goal}`,
  openDraft: '打开草稿',
  schedule: '安排',
  dismiss: '忽略',
  showAll: (count: number) => `显示全部 ${count} 条`,
  showFewer: '收起',
  draftReady: '草稿已放入消息框。编辑后发送，或清空以取消。尚未运行任何内容。',
  scheduled: (title: string) => `已设置“${title}”。将按计划运行。`,
  dismissFailed: '无法忽略此建议，请重试。',
  acceptFailed: '无法打开此建议，请重试。'
}
