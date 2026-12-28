import type { InboxCopy } from './types_inbox'

export const arInbox: InboxCopy = {
  title: 'صندوق الوارد',
  sortLabel: 'ترتيب الوارد',
  unreadOldest: 'غير المقروءة أولاً · من الأقدم',
  oldest: 'الأقدم أولاً',
  newest: 'الأحدث أولاً',
  unreadCount: (count: number) => `${count} غير مقروءة`,
  loading: 'جارٍ تحميل صندوق الوارد…',
  loadFailed: 'تعذّر تحميل صندوق الوارد',
  emptyTitle: 'لا توجد نتائج بعد',
  emptyDesc:
    'يعرض صندوق الوارد هذا النتائج التي ترسلها المهام المجدولة لهذا الملف الشخصي إلى هنا. راجع إعدادات التسليم والتشغيلات الأخيرة لأي مهمة في المهام المجدولة.',
  running: 'قيد التشغيل',
  unread: 'غير مقروءة',
  noPreview: 'انتهت دون رد.',
  refresh: 'تحديث',
  refreshing: 'جارٍ التحديث…',
  markReadFailed: 'تعذّر تعليم النتيجة كمقروءة',
  newResultsTitle: (count: number) => `${count} نتائج جديدة للمهام المجدولة`,
  newResultsBody: 'افتح صندوق الوارد لقراءتها.'
}
