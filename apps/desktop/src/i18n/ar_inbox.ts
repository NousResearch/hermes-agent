import type { InboxCopy } from './types_inbox'

export const arInbox: InboxCopy = {
  title: 'صندوق الوارد',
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
  newResultsBody: 'افتح صندوق الوارد لقراءتها.',
  needsReview: 'بحاجة إلى مراجعة',
  markReviewed: 'وضع علامة تمت المراجعة',
  reopen: 'إعادة الفتح',
  reviewFailed: 'تعذّر حفظ المراجعة',
  archived: 'مؤرشف',
  older: 'عرض النتائج الأقدم',
  olderFailed: 'تعذّر تحميل النتائج الأقدم',
  summary: (unread: number, needsReview: number, kept: number) =>
    `${unread} غير مقروءة · ${needsReview} بحاجة إلى مراجعة · ${kept} محفوظة`,
  alertNotOpenedTitle: 'تعذّر فتح هذه النتيجة',
  alertResultRemoved: 'تمت إزالة هذه النتيجة. فُتح صندوق وارد وكيلها بدلًا منها.',
  alertOtherOwner: (profile: string) => `تعود هذه النتيجة إلى الوكيل ${profile}. بدّل إليه لفتح النتيجة.`,
  alertUnavailable: 'تعذّر التحقق من النتيجة الآن. فُتح صندوق الوارد بدلًا منها.'
}
