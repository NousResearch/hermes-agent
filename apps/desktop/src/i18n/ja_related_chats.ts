import type { RelatedChatsCopy } from './types_related_chats'

export const jaRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `関連チャット · ${goalTitle}（${count}）`,
  thisChat: 'このチャット',
  untitled: '無題のチャット',
  unavailable: '利用できません',
  unavailableHint: 'このチャットは削除されました。リンクは残りますが、代わりに別のチャットが開かれることはありません。',
  open: title => `${title} を開く`,
  loadFailed: '関連チャットを読み込めませんでした',
  briefings: {
    label: (goalTitle, count) => `ブリーフィング · ${goalTitle} (${count})`,
    resume: report => `${report} を再開`,
    openNext: '次のブリーフィングを開く',
    open: report => `${report} を開く`,
    read: '既読',
    unread: '未読',
    unavailable: '利用できません',
    openFailed: 'ブリーフィングを開けませんでした',
    confirmFailed: '表示しましたが、既読として記録できませんでした。',
    notMarked: reason => `${reason} 既読にはしていません。`,
    fellThrough: goalTitle =>
      `指定したブリーフィングが見つからないため、${goalTitle} の次のブリーフィングを開きました。`,
    viewerHint: goalTitle => `${goalTitle} のブリーフィング`
  }
}
