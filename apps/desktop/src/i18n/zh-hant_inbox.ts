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
  needsReview: '待審閱',
  markReviewed: '標記為已審閱',
  reopen: '重新開啟',
  reviewFailed: '無法儲存審閱狀態',
  archived: '已封存',
  older: '顯示較早的結果',
  olderFailed: '無法載入較早的結果',
  summary: (unread: number, needsReview: number, kept: number) =>
    `${unread} 則未讀 · ${needsReview} 則待審閱 · 共保留 ${kept} 則`,
  alertNotOpenedTitle: '無法開啟該結果',
  alertResultRemoved: '該結果已被刪除。已改為開啟其代理的收件匣。',
  alertOtherOwner: (profile: string) => `該結果屬於代理 ${profile}。切換到它後即可開啟該結果。`,
  alertUnavailable: '暫時無法檢查該結果。已改為開啟其收件匣。'
}
