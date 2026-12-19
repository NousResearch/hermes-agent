import type { InboxCopy } from './types_inbox'

export const zhInbox: InboxCopy = {
  title: '收件箱',
  unreadCount: (count: number) => `${count} 条未读`,
  loading: '正在加载收件箱…',
  loadFailed: '无法加载收件箱',
  emptyTitle: '暂无结果',
  emptyDesc: '此收件箱显示此配置档案的定时任务发送到这里的结果。可在“定时任务”中查看任务的投递设置和最近运行。',
  running: '运行中',
  unread: '未读',
  noPreview: '已完成，但没有回复。',
  refresh: '刷新',
  refreshing: '正在刷新…',
  markReadFailed: '无法将结果标记为已读',
  newResultsTitle: (count: number) => `${count} 条新的定时任务结果`,
  newResultsBody: '打开收件箱查看。',
  today: '今天',
  earlier: '更早',
  saveAsChat: '保存为对话',
  openSaved: '打开已保存的对话',
  askFollowUp: '追问',
  openFollowUp: '打开追问',
  keepFailed: '无法保留此结果',
  savedNotice: '已保存为对话。此结果离开“今天”后对话仍会保留。'
}
