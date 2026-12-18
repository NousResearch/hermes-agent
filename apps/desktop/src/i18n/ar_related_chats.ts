import type { RelatedChatsCopy } from './types_related_chats'

export const arRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `محادثات ذات صلة · ${goalTitle} (${count})`,
  thisChat: 'هذه المحادثة',
  untitled: 'محادثة بلا عنوان',
  unavailable: 'غير متاحة',
  unavailableHint: 'حُذفت هذه المحادثة. يبقى الرابط، لكن لا تُفتح محادثة أخرى مكانها.',
  open: title => `فتح ${title}`,
  loadFailed: 'تعذّر تحميل المحادثات ذات الصلة',
  priorityLabel: groupTitle => `الأولوية · ${groupTitle}`,
  priorityTopLevel: 'الأهداف الرئيسية',
  priorityHint: 'اسحب أو اضغط Alt+أعلى / Alt+أسفل لترتيب الأهداف',
  priorityRow: (goalTitle, rank, count) => `${goalTitle}، ${rank} من ${count}`,
  priorityReloaded: 'تغيّر الترتيب في مكان آخر فأُعيد تحميله. حاول النقل مرة أخرى.',
  priorityFailed: 'تعذّر حفظ الترتيب الجديد؛ يُعرض الترتيب المحفوظ.'
}
