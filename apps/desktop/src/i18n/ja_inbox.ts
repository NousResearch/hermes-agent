import type { InboxCopy } from './types_inbox'

export const jaInbox: InboxCopy = {
  fromChat: 'チャット内',
  messageGone: 'そのメッセージはもうチャットにありません。削除されたか、要約された可能性があります。',
  openFailed: 'チャットを開けませんでした',
  hermesEntry: 'Hermes',
  hermesEntryHint: 'いつものチャット',
  title: '受信トレイ',
  unreadCount: (count: number) => `未読 ${count} 件`,
  loading: '受信トレイを読み込み中…',
  loadFailed: '受信トレイを読み込めませんでした',
  emptyTitle: 'まだ結果はありません',
  emptyDesc:
    'Hermes とボットからのメッセージ、そしてスケジュールしたジョブがここに届ける結果です。ジョブの配信設定と最近の実行は「スケジュールされたジョブ」で確認できます。',
  running: '実行中',
  unread: '未読',
  noPreview: '応答なしで完了しました。',
  refresh: '更新',
  refreshing: '更新中…',
  markReadFailed: '結果を既読にできませんでした',
  newResultsTitle: (count: number) => `スケジュール済みジョブの新しい結果が ${count} 件あります`,
  newResultsBody: '受信トレイを開いて確認してください。'
}
