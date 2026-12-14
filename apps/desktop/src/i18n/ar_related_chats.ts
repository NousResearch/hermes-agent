import type { RelatedChatsCopy } from './types_related_chats'

export const arRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `محادثات ذات صلة · ${goalTitle} (${count})`,
  thisChat: 'هذه المحادثة',
  untitled: 'محادثة بلا عنوان',
  unavailable: 'غير متاحة',
  unavailableHint: 'حُذفت هذه المحادثة. يبقى الرابط، لكن لا تُفتح محادثة أخرى مكانها.',
  open: title => `فتح ${title}`,
  loadFailed: 'تعذّر تحميل المحادثات ذات الصلة'
}
