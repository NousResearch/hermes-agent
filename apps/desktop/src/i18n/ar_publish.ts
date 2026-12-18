import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The rendered HTML preview's Publish dialog (`preview.publish`).
export const arPublish: TranslationOverride<Translations['preview']['publish']> = {
  button: 'نشر',
  tip: 'نشر هذا التطبيق لجمهور محدد',
  title: 'نشر هذا التطبيق',
  description:
    'اختر من يمكنه فتحه. لا يمكن اختيار إلا الجماهير التي يفرضها مضيف مثبّت؛ وإلا يبقى معاينة خاصة على هذا الحاسوب.',
  loading: 'جار التحقق من مضيفي النشر المثبّتين…',
  loadFailed: r => `تعذّر التحقق من النشر: ${r}`,
  noHost: 'لا يوجد مضيف نشر مثبّت، لذا لا يغادر شيء هذا الحاسوب. يبقى معاينة خاصة هنا.',
  audienceLegend: 'من يمكنه فتحه',
  audiences: { only_me: 'أنا فقط', named_people: 'أشخاص محددون', organization: 'مؤسستي', public: 'أي شخص لديه الرابط' },
  enforcedBy: h => `يفرضه ${h}`,
  notEnforced: 'لا يفرض أي مضيف مثبّت هذا الجمهور',
  hostLegend: 'المضيف',
  viewersLabel: 'الأشخاص الذين يمكنهم فتحه',
  viewersPlaceholder: 'name@example.com, other@example.com',
  disclosure: (f, s, d, h) => `يرفع ${f} ملف(ات)، ${s}، من ${d} إلى ${h}.`,
  publish: 'نشر',
  releaseUpdate: 'نشر التحديث على الرابط نفسه',
  working: 'جار التنفيذ…',
  checkStatus: 'التحقق من الحالة',
  withdraw: 'سحب',
  liveBadge: 'منشور',
  draftBadge: 'تغييرات غير منشورة',
  withdrawnBadge: 'مسحوب',
  recordLine: (h, r, a) => `${h} · المراجعة ${r} · ${a}`,
  viewersLine: v => `تمت مشاركته مع ${v}`,
  draftNote: r => `عُدّل بعد النشر: لا يزال الرابط يقدّم المراجعة ${r}.`,
  withdrawnNote: 'أكد المضيف أنه لم يعد يُقدَّم. ملفاتك لم تتغير.',
  lastError: m => `فشلت المحاولة الأخيرة: ${m}`
}
