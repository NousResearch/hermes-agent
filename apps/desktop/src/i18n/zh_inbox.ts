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
  resultGone: '该结果已不在收件箱中。',
  waiting: {
    title: '等待你处理',
    count: (count: number) => `${count} 项等待你处理`,
    kinds: {
      approval: '审批',
      card: '受阻的卡片',
      lost_turn: '中断的回合',
      question: '问题'
    },
    blocks: {
      chat: () => '此聊天正在等待你的回答',
      nothing: () => '聊天已继续处理其他工作',
      queue: (held: number) => `此聊天已停止。等待中的消息：${held}`,
      task: (held: number) => `卡片已停止。等待中的卡片：${held}`,
      turn: () => '正在运行的回合在等待你的回答'
    },
    choices: {
      once: '允许一次',
      session: '在此聊天中允许',
      deny: '拒绝',
      discard: '放手'
    },
    untitled: '未命名聊天',
    answerLabel: '你的回答',
    openChat: '打开聊天',
    dismiss: '放弃问题',
    alreadyAnswered: (answer: string) => `已经回答过：${answer}`,
    inChat: '你之后已在此聊天中发过消息，问题已关闭。如果仍有需要，请在该聊天中回答。',
    seeChat: '此请求包含此处无法完整显示的详情。请打开聊天进行允许。',
    gone: '此项已不再等待你：已回答、已过期或聊天已不存在。',
    answerFailed: '无法发送回答'
  }
}
