import type { InboxCopy } from './types_inbox'

export const zhHantInbox: InboxCopy = {
  fromChat: '在你的聊天中',
  messageGone: '這則訊息已不在聊天中，可能已被刪除或壓縮成摘要。',
  openFailed: '無法開啟該聊天',
  hermesEntry: 'Hermes',
  hermesEntryHint: '你的持續聊天',
  title: '收件匣',
  unreadCount: (count: number) => `${count} 則未讀`,
  loading: '正在載入收件匣…',
  loadFailed: '無法載入收件匣',
  emptyTitle: '尚無結果',
  emptyDesc:
    '來自 Hermes 和你的機器人的訊息，以及排程工作傳送到這裡的結果。可在「排程工作」中查看工作的傳送設定和最近執行。',
  running: '執行中',
  unread: '未讀',
  noPreview: '已完成，但沒有回覆。',
  refresh: '重新整理',
  refreshing: '正在重新整理…',
  markReadFailed: '無法將結果標記為已讀',
  newResultsTitle: (count: number) => `${count} 則新的排程工作結果`,
  newResultsBody: '開啟收件匣查看。'
}
