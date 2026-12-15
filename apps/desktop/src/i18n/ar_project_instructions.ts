// The project instructions dialog's copy (ar), composed into sidebar.projects.instructions.
import type { ProjectInstructionsTranslations } from './types_project_instructions'

export const arProjectInstructions: ProjectInstructionsTranslations = {
  menu: 'تعليمات المشروع…',
  title: 'تعليمات المشروع',
  description:
    'القواعد التي تحمّلها كل محادثة جديدة في هذا المشروع، لكل مجلد. ينطبق الحفظ على المحادثات الجديدة؛ وتحتفظ المحادثات المفتوحة بتعليماتها.',
  loading: 'جارٍ قراءة التعليمات…',
  loadFailed: 'تعذّرت قراءة تعليمات المشروع',
  conflict: 'تحمّل هذه المجلدات قواعد مختلفة. تتبع المحادثة الجديدة المجلد الذي تبدأ فيه.',
  primary: 'تبدأ المحادثات الجديدة هنا',
  missingFolder: 'المجلد غير موجود',
  noRules: 'لا توجد ملفات تعليمات. تبدأ المحادثة الجديدة هنا بلا قواعد للمشروع.',
  status: {
    loaded: 'محمّل',
    truncated: 'محمّل، مقتطع إلى حد الحجم',
    flagged: 'محمّل، وضع عليه فحص الأمان علامة',
    shadowed: 'غير محمّل: يفوز ملف ذو أولوية أعلى',
    blocked: 'غير محمّل: حظره فحص الأمان',
    empty: 'غير محمّل: فارغ',
    unreadable: 'غير محمّل: تعذّرت قراءته',
    skipped: 'غير محمّل: خارج المشروع',
    suppressed: 'غير محمّل: مجلد تثبيت Hermes'
  },
  tokens: count => `~${count.toLocaleString()} رمز`,
  fileLabel: name => `${name} في هذا المجلد`,
  editHint: 'ملف .hermes.md هنا له الأولوية على AGENTS.md وCLAUDE.md و.cursorrules.',
  editPlaceholder: 'قواعد يجب أن تتبعها كل محادثة جديدة في هذا المجلد…',
  notCreated: 'لم يُنشأ بعد. الحفظ ينشئه.',
  saved: 'تم الحفظ. تستخدمه المحادثات الجديدة في هذا المجلد.',
  saveFailed: 'تعذّر حفظ تعليمات المشروع',
  stale: 'تغيّر هذا الملف على القرص بعد فتحه، لذلك لم يُحفظ تعديلك. أعد التحميل لرؤية الملف الحالي.',
  reload: 'إعادة التحميل',
  linked: 'هذا الملف رابط. عدّل الملف الذي يشير إليه بدلًا من ذلك.',
  managed: 'تعليمات المشروع مُدارة لهذا الوكيل ولا يمكن عرضها أو تعديلها هنا.'
}
