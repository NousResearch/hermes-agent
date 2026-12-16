import type { MemoryLayersTranslations } from './types_memory_layers'

export const arMemoryLayers: MemoryLayersTranslations = {
  activeProvider: 'مزوّد الذاكرة النشط',
  selectedProvider: 'مزوّد الذاكرة المحدد',
  selectedDesc: current => `غير نشط بعد: تواصل الجلسات استخدام ${current} حتى يُحفظ هذا الاختيار.`,
  builtinMemory: 'الذاكرة المدمجة فقط',
  noProvider: 'لا يوجد — الذاكرة المدمجة فقط',
  noProviderDesc:
    'يستخدم Hermes الطبقة المدمجة أدناه فقط. اختر مزوّدًا خارجيًا من الإعدادات › الذاكرة والسياق لإضافة واحد.',
  providerDesc: name => `يضيف ${name} استرجاعه الخاص إلى كل جلسة، فوق الطبقة المدمجة.`,
  providerNotReadyDesc: name =>
    `${name} هو المزوّد المحفوظ لكنه لا يضيف أي استرجاع حتى يصبح جاهزًا. تعمل الطبقة المدمجة في كل الأحوال.`,
  providerUnknownDesc: name => `${name} هو المزوّد المحفوظ؛ تعذّر على Hermes معرفة ما إذا كان جاهزًا.`,
  statusUnavailable: 'حالة الذاكرة غير متاحة',
  statusUnavailableDesc: 'تعذّرت قراءة مزوّد الذاكرة النشط وما إذا كان جاهزًا.',
  retry: 'إعادة المحاولة',
  status: {
    ready: 'جاهز',
    needs_config: 'يحتاج إلى إعداد',
    unavailable: 'غير متاح',
    missing: 'غير مثبّت'
  },
  builtinLayer: 'الطبقة المدمجة',
  onByDefault: 'مفعّلة افتراضيًا',
  on: 'مفعّلة',
  off: 'معطّلة',
  onlyFile: file => `${file} فقط`,
  builtinDesc:
    'MEMORY.md وUSER.md هما ذاكرة Hermes الخاصة، مستقلتان عن أي مزوّد خارجي. يُحمَّل كلاهما في الجلسات افتراضيًا؛ ويعطّل مفتاحا الذاكرة وملف المستخدم في الإعدادات › الذاكرة والسياق كلًّا منهما. يضيف المزوّد إلى هذه الطبقة ولا يستبدلها أبدًا.',
  details: {
    title: 'التفاصيل المحفوظة',
    desc: n => `ابحث في ${n} من التفاصيل المحفوظة في Journey: حقائق الملف الشخصي وملاحظات البيئة والإدخالات ذات التواريخ غير المؤكدة.`,
    descEmpty: 'ابحث فيما حفظه Hermes عنك وعن بيئتك، وهي الإدخالات نفسها التي يعرضها Journey.',
    open: 'بحث',
    dialogTitle: 'التفاصيل المحفوظة',
    dialogDesc: 'حقائق الملف الشخصي (USER.md) وملاحظات البيئة (MEMORY.md) لهذا الملف الشخصي. يشمل البحث النص الكامل لكل إدخال، لا المعاينة فقط.',
    searchPlaceholder: 'ابحث في التفاصيل المحفوظة',
    filters: {
      all: 'الكل',
      profile: 'حقائق الملف الشخصي',
      environment: 'ملاحظات البيئة',
      unverified: 'تواريخ غير مؤكدة',
    },
    loading: 'جارٍ تحميل التفاصيل المحفوظة…',
    loadFailed: 'تعذّر تحميل التفاصيل المحفوظة.',
    retry: 'إعادة المحاولة',
    empty: 'لم يُحفظ شيء لهذا الملف الشخصي بعد.',
    noMatches: 'لا توجد إدخالات مطابقة.',
    clearSearch: 'مسح البحث والتصفية',
    matchFurther: 'تطابق لاحق في النص:',
    sourceLabel: { profile: 'حقيقة من الملف الشخصي', memory: 'ملاحظة بيئة' },
    dateUnverified: 'تاريخ غير مؤكد',
    dateUnverifiedDesc: 'هذا التاريخ هو آخر حفظ لملف الذاكرة، وليس وقت تعلّم Hermes لهذا الإدخال.',
    dateUnknown: 'تاريخ غير معروف',
    savedOn: date => `حُفظ الملف في ${date}`,
    back: 'العودة إلى النتائج',
    edit: 'تعديل',
    cancel: 'إلغاء',
    save: 'حفظ',
    saving: 'جارٍ الحفظ…',
    loadingEntry: 'جارٍ تحميل الإدخال…',
    entryFailed: 'تعذّر تحميل الإدخال كاملًا؛ تُعرض المعاينة المحفوظة.'
  }
}
