import type { RelatedChatsCopy } from './types_related_chats'

export const zhHantRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `相關對話 · ${goalTitle}（${count}）`,
  thisChat: '目前對話',
  untitled: '未命名對話',
  unavailable: '無法使用',
  unavailableHint: '此對話已被刪除。連結會保留，但不會以其他對話代替開啟。',
  open: title => `開啟 ${title}`,
  loadFailed: '無法載入相關對話',
  priorityLabel: groupTitle => `優先順序 · ${groupTitle}`,
  priorityTopLevel: '頂層目標',
  priorityHint: '拖曳或按 Alt+↑ / Alt+↓ 調整目標順序',
  priorityRow: (goalTitle, rank, count) => `${goalTitle}，第 ${rank} / ${count} 項`,
  priorityReloaded: '順序已在別處變更，已重新載入。請再試一次。',
  priorityFailed: '無法儲存新順序；顯示已儲存的順序。'
}
