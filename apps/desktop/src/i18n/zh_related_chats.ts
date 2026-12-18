import type { RelatedChatsCopy } from './types_related_chats'

export const zhRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `相关对话 · ${goalTitle}（${count}）`,
  thisChat: '当前对话',
  untitled: '未命名对话',
  unavailable: '不可用',
  unavailableHint: '此对话已被删除。链接会保留，但不会用其他对话代替打开。',
  open: title => `打开 ${title}`,
  loadFailed: '无法加载相关对话',
  priorityLabel: groupTitle => `优先级 · ${groupTitle}`,
  priorityTopLevel: '顶层目标',
  priorityHint: '拖动或按 Alt+↑ / Alt+↓ 调整目标顺序',
  priorityRow: (goalTitle, rank, count) => `${goalTitle}，第 ${rank} / ${count} 项`,
  priorityReloaded: '顺序已在别处更改，已重新加载。请重试。',
  priorityFailed: '无法保存新顺序；显示已保存的顺序。'
}
