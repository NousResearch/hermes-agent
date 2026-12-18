import type { Translations } from './types'

// The private "sources supplied" footer under a reply (`assistant.thread.recallSources`).
export const zhHantRecallSources: Translations['assistant']['thread']['recallSources'] = {
  title: '提供的來源',
  hint: '已提供給模型用於此回覆；不代表模型使用了它們。僅你可見。',
  supplied: count => `已提供 ${count} 則`,
  opaque: (count, provider) => `另有 ${count} 則來自 ${provider}（僅計數）`,
  opaqueAny: count => `另有 ${count} 則（僅計數）`,
  open: '開啟',
  opening: '正在開啟…',
  unavailable: '已無法使用：已刪除，或你已無法開啟。',
  failed: '無法開啟此來源',
  undated: '日期不明'
}
