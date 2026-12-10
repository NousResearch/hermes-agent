import type { InboxCopy } from './types_inbox'

export const zhInbox: InboxCopy = {
  fromChat: '在你的聊天中',
  messageGone: '这条消息已不在聊天中，可能已被删除或压缩成摘要。',
  openFailed: '无法打开该聊天',
  hermesEntry: 'Hermes',
  hermesEntryHint: '你的持续聊天',
  title: '收件箱',
  unreadCount: (count: number) => `${count} 条未读`,
  loading: '正在加载收件箱…',
  loadFailed: '无法加载收件箱',
  emptyTitle: '暂无结果',
  emptyDesc:
    '来自 Hermes 和你的机器人的消息，以及计划任务发送到这里的结果。可在“计划任务”中查看任务的投递设置和最近运行。',
  running: '运行中',
  unread: '未读',
  noPreview: '已完成，但没有回复。',
  refresh: '刷新',
  refreshing: '正在刷新…',
  markReadFailed: '无法将结果标记为已读',
  newResultsTitle: (count: number) => `${count} 条新的定时任务结果`,
  newResultsBody: '打开收件箱查看。'
}
