import type { RelatedChatsCopy } from './types_related_chats'

export const arRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `محادثات ذات صلة · ${goalTitle} (${count})`,
  thisChat: 'هذه المحادثة',
  untitled: 'محادثة بلا عنوان',
  unavailable: 'غير متاحة',
  unavailableHint: 'حُذفت هذه المحادثة. يبقى الرابط، لكن لا تُفتح محادثة أخرى مكانها.',
  open: title => `فتح ${title}`,
  loadFailed: 'تعذّر تحميل المحادثات ذات الصلة',
  briefings: {
    label: (goalTitle, count) => `الإحاطات · ${goalTitle} (${count})`,
    resume: report => `متابعة ${report}`,
    openNext: 'فتح الإحاطة التالية',
    open: report => `فتح ${report}`,
    read: 'مقروءة',
    unread: 'غير مقروءة بعد',
    unavailable: 'غير متاحة',
    openFailed: 'تعذّر فتح الإحاطة',
    confirmFailed: 'عُرضت، لكن تعذّر تسجيلها كمقروءة.',
    notMarked: reason => `${reason} لم يُعلَّم أي شيء كمقروء.`,
    fellThrough: goalTitle => `الإحاطة المطلوبة لم تعد موجودة، لذا فُتحت الإحاطة التالية لـ ${goalTitle}.`,
    viewerHint: goalTitle => `إحاطة ${goalTitle}`
  }
}
