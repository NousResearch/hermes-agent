import type { InboxCopy } from './types_inbox'

export const jaInbox: InboxCopy = {
  title: '受信トレイ',
  unreadCount: (count: number) => `未読 ${count} 件`,
  loading: '受信トレイを読み込み中…',
  loadFailed: '受信トレイを読み込めませんでした',
  unsupported: '接続先の Hermes では受信トレイを利用できません。古いバージョンの場合は、更新してからもう一度お試しください。',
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
  resultGone: 'この結果は受信トレイにもうありません。',
  waiting: {
    title: '回答待ち',
    count: (count: number) => `回答待ち ${count} 件`,
    kinds: {
      approval: '承認',
      card: 'ブロック中のカード',
      lost_turn: '中断したターン',
      question: '質問'
    },
    blocks: {
      chat: () => 'このチャットは回答を待っています',
      nothing: () => 'チャットは別の作業を続けています',
      queue: (held: number) => `このチャットは停止中です。待機中のメッセージ: ${held}`,
      task: (held: number) => `カードは停止中です。待機中のカード: ${held}`,
      turn: () => '実行中のターンが回答を待っています'
    },
    choices: {
      once: '一度だけ許可',
      session: 'このチャットで許可',
      deny: '拒否',
      discard: '手放す'
    },
    untitled: '無題のチャット',
    answerLabel: '回答',
    openChat: 'チャットを開く',
    dismiss: '質問を取り下げる',
    alreadyAnswered: (answer: string) => `回答済みです: ${answer}`,
    inChat: 'その後このチャットに書き込みがあったため、質問は閉じました。まだ必要なら、そのチャットで回答してください。',
    seeChat: 'このリクエストには、ここに表示しきれない詳細があります。許可するにはチャットを開いてください。',
    gone: 'もう回答待ちではありません。回答済み、期限切れ、またはチャットがありません。',
    answerFailed: '回答を送信できませんでした'
  }
}
