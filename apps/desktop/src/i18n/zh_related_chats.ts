import type { RelatedChatsCopy } from './types_related_chats'

export const zhRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `相关对话 · ${goalTitle}（${count}）`,
  thisChat: '当前对话',
  untitled: '未命名对话',
  unavailable: '不可用',
  unavailableHint: '此对话已被删除。链接会保留，但不会用其他对话代替打开。',
  open: title => `打开 ${title}`,
  loadFailed: '无法加载相关对话'
}
