import type { RelatedChatsCopy } from './types_related_chats'

export const jaRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `関連チャット · ${goalTitle}（${count}）`,
  thisChat: 'このチャット',
  untitled: '無題のチャット',
  unavailable: '利用できません',
  unavailableHint: 'このチャットは削除されました。リンクは残りますが、代わりに別のチャットが開かれることはありません。',
  open: title => `${title} を開く`,
  loadFailed: '関連チャットを読み込めませんでした',
  priorityLabel: groupTitle => `優先度 · ${groupTitle}`,
  priorityTopLevel: 'トップレベルの目標',
  priorityHint: 'ドラッグするか Alt+↑ / Alt+↓ で目標を並べ替え',
  priorityRow: (goalTitle, rank, count) => `${goalTitle}、${count} 件中 ${rank} 番目`,
  priorityReloaded: '別の場所で順序が変更されたため再読み込みしました。もう一度お試しください。',
  priorityFailed: '新しい順序を保存できませんでした。保存済みの順序を表示しています。'
}
