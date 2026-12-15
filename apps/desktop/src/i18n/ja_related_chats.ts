import type { RelatedChatsCopy } from './types_related_chats'

export const jaRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `関連チャット · ${goalTitle}（${count}）`,
  thisChat: 'このチャット',
  untitled: '無題のチャット',
  unavailable: '利用できません',
  unavailableHint: 'このチャットは削除されました。リンクは残りますが、代わりに別のチャットが開かれることはありません。',
  open: title => `${title} を開く`,
  loadFailed: '関連チャットを読み込めませんでした'
}
