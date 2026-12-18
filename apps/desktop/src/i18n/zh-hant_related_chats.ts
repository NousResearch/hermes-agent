import type { RelatedChatsCopy } from './types_related_chats'

export const zhHantRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `相關對話 · ${goalTitle}（${count}）`,
  thisChat: '目前對話',
  untitled: '未命名對話',
  unavailable: '無法使用',
  unavailableHint: '此對話已被刪除。連結會保留，但不會以其他對話代替開啟。',
  open: title => `開啟 ${title}`,
  loadFailed: '無法載入相關對話',
  briefings: {
    label: (goalTitle, count) => `簡報 · ${goalTitle} (${count})`,
    resume: report => `繼續閱讀 ${report}`,
    openNext: '開啟下一份簡報',
    open: report => `開啟 ${report}`,
    read: '已讀',
    unread: '未讀',
    unavailable: '無法使用',
    openFailed: '無法開啟簡報',
    confirmFailed: '已顯示，但無法記錄為已讀。',
    notMarked: reason => `${reason} 未將任何簡報標記為已讀。`,
    fellThrough: goalTitle => `所要求的簡報已不存在，已開啟 ${goalTitle} 的下一份簡報。`,
    viewerHint: goalTitle => `${goalTitle} 的簡報`
  }
}
