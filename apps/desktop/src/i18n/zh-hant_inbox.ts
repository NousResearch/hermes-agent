import type { InboxCopy } from './types_inbox'

export const zhHantInbox: InboxCopy = {
  title: '收件匣',
  unreadCount: (count: number) => `${count} 則未讀`,
  loading: '正在載入收件匣…',
  loadFailed: '無法載入收件匣',
  unsupported: '此應用程式連線的 Hermes 不提供收件匣。如果是舊版本，請更新後再試一次。',
  emptyTitle: '尚無結果',
  emptyDesc: '此收件匣顯示排程工作傳送到這裡的結果。可在「排程工作」中查看工作的傳送設定與最近執行。',
  running: '執行中',
  all: '全部',
  unread: '未讀',
  caughtUp: '已全部讀完',
  showAll: '顯示所有結果',
  earlierResults: (count: number) => `${count} 則較早的結果`,
  failedCount: (count: number) => `${count} 則失敗`,
  runningCount: (count: number) => `${count} 則執行中`,
  noPreview: '已完成，但沒有回覆。',
  rowActions: (name: string) => `${name} 的操作`,
  refresh: '重新整理',
  refreshing: '正在重新整理…',
  markReadFailed: '無法將結果標記為已讀',
  markAllReadFailed: '無法將所有結果標記為已讀',
  newResultsTitle: (count: number) => `${count} 則新的排程工作結果`,
  newResultsBody: '開啟收件匣查看。',
  resultGone: '此結果已不在收件匣中。'
}
