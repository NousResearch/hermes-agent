import type { InboxCopy } from './types_inbox'

export const jaInbox: InboxCopy = {
  title: '受信トレイ',
  unreadCount: (count: number) => `未読 ${count} 件`,
  loading: '受信トレイを読み込み中…',
  loadFailed: '受信トレイを読み込めませんでした',
  emptyTitle: 'まだ結果はありません',
  emptyDesc:
    'この受信トレイには、このプロファイルのスケジュール済みジョブがここに送った結果が表示されます。ジョブの配信設定と最近の実行はスケジュール済みジョブで確認できます。',
  running: '実行中',
  unread: '未読',
  noPreview: '応答なしで完了しました。',
  refresh: '更新',
  refreshing: '更新中…',
  markReadFailed: '結果を既読にできませんでした',
  newResultsTitle: (count: number) => `スケジュール済みジョブの新しい結果が ${count} 件あります`,
  newResultsBody: '受信トレイを開いて確認してください。',
  today: '今日',
  earlier: '以前',
  saveAsChat: 'チャットとして保存',
  openSaved: '保存したチャットを開く',
  askFollowUp: '追加で質問',
  openFollowUp: 'フォローアップを開く',
  keepFailed: 'この結果を保存できませんでした',
  savedNotice: 'チャットとして保存しました。この結果が「今日」から外れても残ります。'
}
