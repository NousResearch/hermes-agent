import type { InboxCopy } from './types_inbox'

export const zhHantInbox: InboxCopy = {
  title: '收件匣',
  unreadCount: (count: number) => `${count} 則未讀`,
  loading: '正在載入收件匣…',
  loadFailed: '無法載入收件匣',
  emptyTitle: '尚無結果',
  emptyDesc: '此收件匣顯示此設定檔的排程工作傳送到這裡的結果。可在「排程工作」中查看工作的傳送設定與最近執行。',
  running: '執行中',
  unread: '未讀',
  noPreview: '已完成，但沒有回覆。',
  refresh: '重新整理',
  refreshing: '正在重新整理…',
  markReadFailed: '無法將結果標記為已讀',
  newResultsTitle: (count: number) => `${count} 則新的排程工作結果`,
  newResultsBody: '開啟收件匣查看。',
  today: '今天',
  earlier: '更早',
  saveAsChat: '儲存為對話',
  openSaved: '開啟已儲存的對話',
  askFollowUp: '追問',
  openFollowUp: '開啟追問',
  keepFailed: '無法保留此結果',
  savedNotice: '已儲存為對話。此結果離開「今天」後對話仍會保留。'
}
