import type { SpendWindowCopy } from './types_spend_window'

export const arSpendWindow: SpendWindowCopy = {
  custom: 'مخصص',
  from: 'من',
  to: 'إلى',
  provider: 'المزوّد',
  source: 'المصدر',
  allProviders: 'كل المزوّدين',
  allSources: 'كل المصادر',
  export: 'تصدير',
  exported: 'تم تصدير فترة الاستخدام',
  loading: 'جارٍ تحميل الطلبات…',
  retry: 'إعادة المحاولة',
  empty: 'لا توجد طلبات مسجّلة في هذه الفترة.',
  invalidRange: 'اختر نهاية بعد البداية، بحد أقصى 366 يومًا.',
  unsupported: 'هذا الإصدار من Hermes لا يسجّل الطلبات الفردية بعد. حدّث Hermes لاستخدام الفترات المخصصة.',
  kind: 'العمل',
  requests: 'الطلبات',
  input: 'الإدخال',
  cacheRead: 'قراءة الذاكرة المؤقتة',
  cacheWrite: 'كتابة الذاكرة المؤقتة',
  output: 'الإخراج',
  observed: 'المُفوتَر',
  estimated: 'المُقدَّر',
  kinds: { main: 'المحادثات', child: 'الوكلاء الفرعيون', auxiliary: 'مهام الخلفية', total: 'الإجمالي' },
  observedHint: 'المُفوتَر هو ما أبلغ عنه المزوّد؛ المُقدَّر يستخدم قائمة أسعار Hermes. يُحتسب كل طلب مرة واحدة.',
  attributionOff:
    'لا يُسجَّل أي نتائج أدوات حملها كل طلب (معطّل افتراضيًا؛ وتبقى البيانات على هذا الحاسوب). للتسجيل، شغّل `hermes config set privacy.local_request_attribution true` في الطرفية، ثم راجع `hermes insights`.',
  unrecorded: (replies, chats) =>
    `${replies} من الردود في ${chats} من المحادثات في هذه الفترة بلا طلب مسجّل (نشاط سابق لتسجيل Hermes للطلبات) وغير محتسبة أعلاه.`,
  unpriced: requests => `${requests} من الطلبات بلا سعر لنموذجها.`,
  partial: message => `تعذّر على بعض الوكلاء الرد: ${message}`
}
