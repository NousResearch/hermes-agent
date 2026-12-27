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
  sidebarLayout: 'تخطيط الشريط الجانبي',
  results: 'نتائج صندوق الوارد',
  selectPrompt: 'اختر نتيجة لقراءتها.',
  openChat: 'فتح المحادثة',
  viewRun: 'عرض التشغيل',
  runningNote: 'لا يزال قيد التشغيل. يمكنك متابعته والرد بعد انتهائه.',
  searchResults: 'البحث في النتائج',
  searchPlaceholder: 'البحث في النتائج',
  unreadOnly: 'غير المقروءة فقط',
  noMatches: 'لا توجد نتائج تطابق بحثك.',
  clearSearch: 'مسح البحث',
  noUnread: 'لا توجد نتائج غير مقروءة.',
  backToChats: 'العودة إلى المحادثات',
  openTable: 'فتح جدول البريد الوارد'
}
