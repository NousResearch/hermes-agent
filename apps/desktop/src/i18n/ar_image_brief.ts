import type { ImageBriefCopy } from './types_image_brief'

export const arImageBrief: ImageBriefCopy = {
  menuItem: 'موجز الصورة…',
  title: 'موجز الصورة',
  description:
    'مسودة لما يجب أن تبدو عليه الصورة التالية. لا يُولَّد أي شيء من هنا: اطلب الصورة في المحادثة عندما تكون جاهزًا.',
  shapeLabel: 'الشكل',
  shapeNames: { landscape: 'أفقي', square: 'مربع', portrait: 'عمودي' },
  shapeUnset: 'غير محدد',
  textLabel: 'نص يُحفظ كما هو',
  textPlaceholder: 'مثال: تخفيضات الصيف',
  textHint: 'يظهر حرفيًا في الصورة.',
  referenceLabel: 'صورة مرجعية',
  referencePlaceholder: 'مسار أو رابط',
  optional: '(اختياري)',
  starterLabel: 'قالب البداية',
  starterNone: 'بدون',
  starterNames: {
    poster: 'ملصق',
    'social-post': 'منشور اجتماعي',
    infographic: 'رسم معلوماتي',
    'product-shot': 'صورة منتج',
    banner: 'لافتة'
  },
  backendLabel: 'واجهة الصور النشطة',
  backendValue: (provider, model) => (model ? `${provider} · ${model}` : provider),
  backendNone: 'لم تُضبط أي واجهة صور',
  backendShapes: shapes => `يدعم: ${shapes}`,
  providerSize: 'حجم المزوّد',
  converted: (intent, shape, size) => `لا تستطيع هذه الواجهة توليد صور بشكل «${intent}»: ستستخدم ${shape} (${size}).`,
  statusDraft: 'مسودة غير مؤكدة',
  statusConfirmed: 'مؤكد لهذه الواجهة',
  statusNeedsReconfirm: 'تغيّرت الواجهة منذ التأكيد',
  statusEdited: 'عُدِّل منذ التأكيد: أكّد مرة أخرى قبل الصورة التالية',
  changedTarget: (pinned, active) =>
    `أُكِّد لـ ${pinned}. الواجهة النشطة الآن ${active}. توليد الصور متوقف حتى تؤكد الهدف الجديد أو تمسح الموجز.`,
  unsavedHint: 'احفظ تعديلاتك قبل التأكيد.',
  save: 'حفظ المسودة',
  confirm: 'تأكيد الهدف',
  confirmChanged: 'تأكيد الهدف الجديد',
  clear: 'مسح الموجز',
  working: 'جارٍ التنفيذ…',
  loadFailed: 'تعذّر تحميل موجز الصورة من هذه الواجهة.'
}
