import type { InboxCopy } from './types_inbox'

export const arInbox: InboxCopy = {
  fromChat: 'في محادثتك',
  messageGone: 'لم تعد هذه الرسالة في المحادثة. ربما حُذفت أو لُخّصت.',
  openFailed: 'تعذّر فتح هذه المحادثة',
  hermesEntry: 'Hermes',
  hermesEntryHint: 'محادثتك المستمرة',
  title: 'صندوق الوارد',
  unreadCount: (count: number) => `${count} غير مقروءة`,
  loading: 'جارٍ تحميل صندوق الوارد…',
  loadFailed: 'تعذّر تحميل صندوق الوارد',
  emptyTitle: 'لا توجد نتائج بعد',
  emptyDesc:
    'رسائل من Hermes وروبوتاتك، والنتائج التي ترسلها مهامك المجدولة إلى هنا. راجع إعدادات التسليم وآخر التشغيلات في المهام المجدولة.',
  running: 'قيد التشغيل',
  unread: 'غير مقروءة',
  noPreview: 'انتهت دون رد.',
  refresh: 'تحديث',
  refreshing: 'جارٍ التحديث…',
  markReadFailed: 'تعذّر تعليم النتيجة كمقروءة',
  newResultsTitle: (count: number) => `${count} نتائج جديدة للمهام المجدولة`,
  newResultsBody: 'افتح صندوق الوارد لقراءتها.'
}
