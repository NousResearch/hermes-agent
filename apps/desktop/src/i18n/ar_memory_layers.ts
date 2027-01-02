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
    'MEMORY.md وUSER.md هما ذاكرة Hermes الخاصة، مستقلة عن أي مزوّد خارجي. يُحمَّل كلاهما في الجلسات افتراضيًا؛ ويعطّل مفتاحا الذاكرة وملف المستخدم في الإعدادات › الذاكرة والسياق كلًّا منهما. يضيف المزوّد إلى هذه الطبقة ولا يستبدلها أبدًا.',
  pendingMemory: {
    title: 'تغييرات الذاكرة المعلّقة',
    description: 'راجع التغييرات التي يريد Hermes حفظها في الذاكرة قبل تطبيقها.',
    loading: 'جارٍ تحميل تغييرات الذاكرة المعلّقة…',
    emptyTitle: 'لا توجد تغييرات ذاكرة معلّقة',
    emptyDescription: 'لا شيء ينتظر المراجعة. تظهر كتابات الذاكرة الجديدة هنا عند تفعيل الموافقة.',
    originBackground: 'مراجعة خلفية',
    originForeground: 'تعديل مقترح',
    originUnknown: 'تغيير في الذاكرة',
    targetMemory: 'ذاكرة الوكيل (MEMORY.md)',
    targetUser: 'ملفك الشخصي (USER.md)',
    actionEdit: 'تعديل',
    actionAdd: 'إضافة',
    actionRemove: 'حذف',
    before: 'قبل',
    after: 'بعد',
    stale: 'قديم',
    unpinned: 'تعذّر التحقق',
    staleWhy: 'تغيّر الإدخال بعد اقتراح هذا التعديل، لذا لا يمكن تطبيقه كما هو. تجاهله واطلب من Hermes المحاولة مجددًا.',
    unpinnedWhy: 'لا يستطيع Hermes العثور على الإدخال الذي بُني عليه هذا التغيير. تجاهله واطلب من Hermes المحاولة مجددًا.',
    approve: 'موافقة',
    discard: 'تجاهل',
    approveAll: 'الموافقة على الكل',
    discardAll: 'تجاهل الكل',
    done: 'تم',
    retry: 'إعادة المحاولة',
    approvalGateOn: 'بوابة الموافقة: مفعّلة',
    approvalGateOff: 'بوابة الموافقة: متوقفة',
    loadFailed: 'تعذّر تحميل تغييرات الذاكرة المعلّقة.',
    approveFailed: 'تعذّرت الموافقة على هذا التغيير.',
    discardFailed: 'تعذّر تجاهل هذا التغيير.',
    partialFailure: count =>
      count === 1
        ? 'تعذّر تطبيق تغيير واحد وبقي في القائمة.'
        : `تعذّر تطبيق ${count} تغييرات وبقيت في القائمة.`,
    pendingRowDesc: count => (count === 1 ? 'تغيير واحد ينتظر المراجعة.' : `${count} تغييرات تنتظر المراجعة.`),
    pendingRowAction: 'مراجعة',
    reviewChanges: 'مراجعة التغييرات'
  }
}
