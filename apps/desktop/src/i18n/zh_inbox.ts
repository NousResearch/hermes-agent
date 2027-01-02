import type { InboxCopy } from './types_inbox'

export const zhInbox: InboxCopy = {
  title: '收件箱',
  unreadCount: (count: number) => `${count} 条未读`,
  loading: '正在加载收件箱…',
  loadFailed: '无法加载收件箱',
  unsupported: '此应用连接的 Hermes 不提供收件箱。如果是旧版本，请更新后重试。',
  emptyTitle: '暂无结果',
  emptyDesc: '此收件箱显示定时任务发送到这里的结果。可在“定时任务”中查看任务的投递设置和最近运行。',
  running: '运行中',
  all: '全部',
  unread: '未读',
  caughtUp: '已全部读完',
  showAll: '显示所有结果',
  earlierResults: (count: number) => `${count} 条更早的结果`,
  failedCount: (count: number) => `${count} 条失败`,
  runningCount: (count: number) => `${count} 条运行中`,
  noPreview: '已完成，但没有回复。',
  rowActions: (name: string) => `${name} 的操作`,
  refresh: '刷新',
  refreshing: '正在刷新…',
  markReadFailed: '无法将结果标记为已读',
  markAllReadFailed: '无法将所有结果标记为已读',
  newResultsTitle: (count: number) => `${count} 条新的定时任务结果`,
  newResultsBody: '打开收件箱查看。',
  resultGone: '该结果已不在收件箱中。'
}
