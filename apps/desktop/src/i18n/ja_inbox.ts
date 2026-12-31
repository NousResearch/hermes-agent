import type { InboxCopy } from './types_inbox'

export const jaInbox: InboxCopy = {
  title: '受信トレイ',
  unreadCount: (count: number) => `未読 ${count} 件`,
  loading: '受信トレイを読み込み中…',
  loadFailed: '受信トレイを読み込めませんでした',
  unsupported: '接続先の Hermes が古いため、受信トレイに対応していません。そのマシンで Hermes を更新してから、もう一度お試しください。',
  emptyTitle: 'まだ結果はありません',
  emptyDesc:
    'この受信トレイには、スケジュール済みジョブがここに送った結果が表示されます。ジョブの配信設定と最近の実行はスケジュール済みジョブで確認できます。',
  running: '実行中',
  unread: '未読',
  noPreview: '応答なしで完了しました。',
  refresh: '更新',
  refreshing: '更新中…',
  markReadFailed: '結果を既読にできませんでした',
  newResultsTitle: (count: number) => `スケジュール済みジョブの新しい結果が ${count} 件あります`,
  newResultsBody: '受信トレイを開いて確認してください。'
}
