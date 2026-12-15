import type { InboxCopy } from './types_inbox'

export const jaInbox: InboxCopy = {
  title: '受信トレイ',
  unreadCount: (count: number) => `未読 ${count} 件`,
  loading: '受信トレイを読み込み中…',
  loadFailed: '受信トレイを読み込めませんでした',
  emptyTitle: 'まだ結果はありません',
  emptyDesc: 'この受信トレイには、このプロファイルのスケジュール済みジョブがここに送った結果が表示されます。ジョブの配信設定と最近の実行はスケジュール済みジョブで確認できます。',
  running: '実行中',
  unread: '未読',
  noPreview: '応答なしで完了しました。',
  refresh: '更新',
  refreshing: '更新中…',
  markReadFailed: '結果を既読にできませんでした',
  newResultsTitle: (count: number) => `スケジュール済みジョブの新しい結果が ${count} 件あります`,
  newResultsBody: '受信トレイを開いて確認してください。',
  needsReview: '要確認',
  markReviewed: '確認済みにする',
  reopen: '再オープン',
  reviewFailed: '確認状態を保存できませんでした',
  archived: 'アーカイブ済み',
  older: '以前の結果を表示',
  olderFailed: '以前の結果を読み込めませんでした',
  summary: (unread: number, needsReview: number, kept: number) =>
    `未読 ${unread} 件 · 要確認 ${needsReview} 件 · 保存 ${kept} 件`,
  alertNotOpenedTitle: 'その結果を開けませんでした',
  alertResultRemoved: 'この結果は削除されました。代わりにエージェントの受信トレイを開きました。',
  alertOtherOwner: (profile: string) => `この結果はエージェント ${profile} のものです。切り替えてから結果を開いてください。`,
  alertUnavailable: '今は結果を確認できませんでした。代わりに受信トレイを開きました。'
}
