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
  sidebarLayout: 'サイドバーレイアウト',
  results: '受信トレイの結果',
  selectPrompt: '結果を選択すると内容を表示します。',
  openChat: 'チャットを開く',
  viewRun: '実行を表示',
  runningNote: '実行中です。完了後に返信できます。',
  searchResults: '結果を検索',
  searchPlaceholder: '結果を検索',
  unreadOnly: '未読のみ',
  noMatches: '検索に一致する結果はありません。',
  clearSearch: '検索をクリア',
  noUnread: '未読の結果はありません。',
  backToChats: 'チャットに戻る',
  openTable: '受信トレイを表で開く'
}
