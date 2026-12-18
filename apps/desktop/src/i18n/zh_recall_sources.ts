import type { Translations } from './types'

// The private "sources supplied" footer under a reply (`assistant.thread.recallSources`).
export const zhRecallSources: Translations['assistant']['thread']['recallSources'] = {
  title: '提供的来源',
  hint: '已提供给模型用于此回复；不代表模型使用了它们。仅你可见。',
  supplied: count => `已提供 ${count} 条`,
  opaque: (count, provider) => `另有 ${count} 条来自 ${provider}（仅计数）`,
  opaqueAny: count => `另有 ${count} 条（仅计数）`,
  open: '打开',
  opening: '正在打开…',
  unavailable: '已不可用：已删除，或你已无法打开。',
  failed: '无法打开此来源',
  undated: '日期未知'
}
