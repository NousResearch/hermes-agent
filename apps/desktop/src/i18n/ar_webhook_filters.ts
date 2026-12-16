import type { WebhookFiltersCopy } from './types_webhook_filters'

export const arWebhookFilters: WebhookFiltersCopy = {
  title: 'عوامل التصفية',
  hint: 'لا تبدأ التشغيل إلا الأحداث المطابقة لكل عوامل التصفية. اتركها فارغة لقبول الكل.',
  slackStarter: 'رسائل Slack الرئيسية لمؤلف واحد',
  add: 'إضافة عامل تصفية',
  remove: 'إزالة عامل التصفية',
  field: 'الحقل',
  check: 'الشرط',
  value: 'القيمة',
  sample: 'حدث نموذجي',
  preview: 'اختبار على النموذج',
  previewHint: 'يشغّل فحص التصفية نفسه الذي تمر به الأحداث الحية على نموذج منقّح. لا يعمل أي سكربت أو وكيل أو أداة، ولا يُحفظ شيء.',
  previewFailed: 'تعذّرت معاينة عوامل التصفية',
  previewTimeout: 'استغرق فحص التعبير النمطي وقتًا طويلًا. جرّب نمطًا أبسط.',
  previewBusy: 'هناك معاينات أخرى قيد التشغيل. حاول مجددًا بعد قليل.',
  updateRequired: 'حدّث Hermes على هذه الواجهة الخلفية لحفظ عوامل التصفية. لم يتم إنشاء الاشتراك.',
  wouldRun: 'يطابق عوامل التصفية',
  wouldIgnore: 'لا يطابق عوامل التصفية',
  count: (n: number) => `عوامل التصفية: ${n}`,
  fields: {
    author: 'المؤلف (معرّف المستخدم)',
    channel: 'القناة',
    thread: 'السلسلة الأصل',
    type: 'نوع الحدث'
  },
  ops: {
    contains: 'يحتوي',
    equals: 'يساوي',
    exists: 'موجود',
    missing: 'غير موجود',
    not_equals: 'لا يساوي',
    regex: 'يطابق التعبير النمطي'
  },
  samples: {
    noAuthor: 'رسالة بلا مؤلف',
    reply: 'رد في سلسلة',
    root: 'رسالة رئيسية'
  },
  reasons: {
    field_present: 'لا تطابق: النموذج يحتوي هذا الحقل ويجب أن يكون غائبًا',
    group_failed: 'لا تطابق: لم تتحقق المجموعة',
    invalid: 'لا تطابق: عامل تصفية غير مكتمل',
    matched: 'مطابق',
    missing_field: 'لا تطابق: لا توجد قيمة لهذا الحقل في النموذج',
    not_previewable: 'بلا معاينة: هذا الشرط يقرأ ملفًا من القرص',
    value_mismatch: 'لا تطابق: القيمة مختلفة'
  }
}
