import type { ReviewCompareCopy } from './types_review_compare'

export const arReviewCompare: ReviewCompareCopy = {
  menu: 'مقارنة…',
  pastTurns: 'الأدوار السابقة',
  noTurns: 'لم تُسجَّل أي أدوار في هذا المجلد بعد',
  turnNotRecorded: prompt => `${prompt} (غير مسجَّل)`,
  untitledTurn: 'دور بلا طلب',
  chooseBase: 'فرع أو وسم أو إيداع…',
  refLabel: 'المقارنة مع',
  refPlaceholder: 'release/1.2 أو v2.0 أو إيداع',
  modeMergeBase: 'حيث تفرّع هذا الفرع منه',
  modeCommit: 'هذا الإيداع نفسه',
  compare: 'مقارنة',
  cancel: 'إلغاء',
  errorInvalid: 'أدخل اسم فرع أو وسم أو إيداع.',
  errorUnknown: ref => `لا يوجد فرع أو وسم أو إيداع باسم ${ref}.`,
  errorUnrelated: ref => `لا يشترك ${ref} في أي تاريخ مع هذا الفرع.`,
  pinnedTurn: prompt => `الدور: ${prompt}`,
  pinnedTarget: (ref, sha) => `منذ ${ref} (${sha})`,
  range: (base, head) => `${base} → ${head}`,
  readOnly: 'للقراءة فقط',
  committedDuringTurn: 'يتضمن إيداعات أُجريت خلال هذا الدور.',
  changedBeforeTurn: 'تغيّرت ملفات خارج الوكيل قبل بدء هذا الدور؛ هذه التعديلات غير معروضة.',
  movedSameBase: (ref, target) => `انتقل ${ref} إلى ${target}؛ أساس المقارنة لم يتغير.`,
  movedNewBase: (ref, sha) => `انتقل ${ref}؛ سيصبح أساسه الآن ${sha}. لا يزال الأساس المثبَّت معروضًا.`,
  refGone: ref => `لم يعد ${ref} قابلًا للتحديد. لا يزال الأساس المثبَّت معروضًا.`,
  useNewBase: 'استخدام الأساس الجديد',
  unavailable: 'هذا النطاق لم يعد متاحًا: نظّف git لقطته. لا يُعرض أي شيء آخر مكانه.',
  clear: 'مسح المقارنة',
  askReview: 'اطلب من الوكيل المراجعة',
  askReviewPrompt: (repo, base, head, what) =>
    `راجع ${what} في ${repo}: التغييرات من ${base} إلى ${head} (git diff ${base} ${head}). للقراءة فقط: لا تعدّل أي ملف. المعايير: `
}
