import type { RelatedChatsCopy } from './types_related_chats'

export const zhRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `相关对话 · ${goalTitle}（${count}）`,
  thisChat: '当前对话',
  untitled: '未命名对话',
  unavailable: '不可用',
  unavailableHint: '此对话已被删除。链接会保留，但不会用其他对话代替打开。',
  open: title => `打开 ${title}`,
  loadFailed: '无法加载相关对话',
  briefings: {
    label: (goalTitle, count) => `简报 · ${goalTitle} (${count})`,
    resume: report => `继续阅读 ${report}`,
    openNext: '打开下一份简报',
    open: report => `打开 ${report}`,
    read: '已读',
    unread: '未读',
    unavailable: '不可用',
    openFailed: '无法打开简报',
    confirmFailed: '已显示，但无法记录为已读。',
    notMarked: reason => `${reason} 未标记任何简报为已读。`,
    fellThrough: goalTitle => `所请求的简报已不存在，已打开 ${goalTitle} 的下一份简报。`,
    viewerHint: goalTitle => `${goalTitle} 的简报`
  }
}
