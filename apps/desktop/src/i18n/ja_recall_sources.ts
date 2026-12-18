import type { Translations } from './types'

// The private "sources supplied" footer under a reply (`assistant.thread.recallSources`).
export const jaRecallSources: Translations['assistant']['thread']['recallSources'] = {
  title: '提供されたソース',
  hint: 'この返信のためにモデルへ渡されたもので、使われた証拠ではありません。あなただけに表示されます。',
  supplied: count => `${count} 件提供`,
  opaque: (count, provider) => `${provider} からさらに ${count} 件（件数のみ）`,
  opaqueAny: count => `さらに ${count} 件（件数のみ）`,
  open: '開く',
  opening: '開いています…',
  unavailable: '利用できません：削除されたか、開く権限がなくなりました。',
  failed: 'このソースを開けませんでした',
  undated: '日付不明'
}
