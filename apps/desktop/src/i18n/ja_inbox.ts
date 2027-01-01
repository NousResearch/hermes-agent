import type { InboxCopy } from './types_inbox'

export const jaInbox: InboxCopy = {
  title: '受信トレイ',
  unreadCount: (count: number) => `未読 ${count} 件`,
  loading: '受信トレイを読み込み中…',
  loadFailed: '受信トレイを読み込めませんでした',
  unsupported:
    '接続先の Hermes では受信トレイを利用できません。古いバージョンの場合は、更新してからもう一度お試しください。',
  emptyTitle: 'まだ結果はありません',
  emptyDesc:
    'この受信トレイには、スケジュール済みジョブがここに送った結果が表示されます。ジョブの配信設定と最近の実行はスケジュール済みジョブで確認できます。',
  running: '実行中',
  all: 'すべて',
  unread: '未読',
  caughtUp: 'すべて確認済みです',
  showAll: 'すべての結果を表示',
  earlierResults: (count: number) => `以前の結果 ${count} 件`,
  failedCount: (count: number) => `失敗 ${count} 件`,
  runningCount: (count: number) => `実行中 ${count} 件`,
  noPreview: '応答なしで完了しました。',
  rowActions: (name: string) => `${name} の操作`,
  refresh: '更新',
  refreshing: '更新中…',
  markReadFailed: '結果を既読にできませんでした',
  markAllReadFailed: 'すべての結果を既読にすることはできませんでした',
  newResultsTitle: (count: number) => `スケジュール済みジョブの新しい結果が ${count} 件あります`,
  newResultsBody: '受信トレイを開いて確認してください。',
  resultGone: 'この結果は受信トレイにもうありません。'
}
