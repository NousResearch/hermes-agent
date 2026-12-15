import type { RelatedChatsCopy } from './types_related_chats'

export const zhHantRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `相關對話 · ${goalTitle}（${count}）`,
  thisChat: '目前對話',
  untitled: '未命名對話',
  unavailable: '無法使用',
  unavailableHint: '此對話已被刪除。連結會保留，但不會以其他對話代替開啟。',
  open: title => `開啟 ${title}`,
  loadFailed: '無法載入相關對話'
}
