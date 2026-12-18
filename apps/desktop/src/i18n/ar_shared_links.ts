import type { Translations } from './types'

// Settings → Sessions → Shared links: chats published with a sharing plugin.
export const arSharedLinks: Translations['settings']['sessions']['sharedLinks'] = {
  title: 'الروابط المشتركة',
  intro:
    'محادثات نشرها هذا الوكيل عبر إضافة مشاركة. «إلغاء» يحذف النسخة العامة؛ «نسيان» يزيل السجل من هذه القائمة فقط ويظل الرابط يعمل.',
  emptyTitle: 'لا توجد روابط مشتركة',
  emptyDesc: 'تظهر هنا المحادثات التي تشاركها باستخدام /share (إضافة Session Share).',
  unsupported: 'لا يستطيع Hermes هذا عرض الروابط المشتركة بعد. حدّثه لإدارتها هنا.',
  failedLoad: 'تعذّر تحميل الروابط المشتركة',
  selectAll: 'تحديد كل الروابط الفعّالة',
  revoke: 'إلغاء',
  retry: 'إعادة المحاولة',
  retryFailed: 'إعادة محاولة الفاشلة',
  check: 'تحقق',
  checkFailed: 'تعذّر التحقق من الرابط',
  forget: 'نسيان',
  forgetTitle: 'نسيان هذا السجل؟',
  forgetBody: 'هذه القائمة فقط تنساه. يبقى الرابط عامًا لكل من يملكه.',
  forgetFailed: 'تعذّر نسيان السجل',
  revokeFailed: 'تعذّر إلغاء الروابط',
  recipientCopies: 'من فتح رابطًا بالفعل ربما حفظ نسخة؛ الإلغاء لا يستطيع حذفها.',
  statusShared: 'مشترك',
  statusRevoked: 'ملغى',
  verifiedLive: 'الرابط يفتح',
  verifiedGone: 'الرابط لم يعد يفتح',
  audienceLink: 'أي شخص لديه الرابط',
  revokeConfirmTitle: n => `إلغاء ${n} من الروابط المشتركة؟`,
  revokeSelected: n => `إلغاء ${n}`,
  revokedCount: n => `تم إلغاء ${n} من الروابط.`,
  partialFailure: (failed, total) =>
    `تعذّر إلغاء ${failed} من ${total}. ما زالت مشتركة؛ أعد المحاولة عندما يصبح المزوّد متاحًا.`,
  lastError: message => `فشلت المحاولة الأخيرة: ${message}`,
  chats: n => `${n} محادثة`,
  select: id => `تحديد ${id}`
}
