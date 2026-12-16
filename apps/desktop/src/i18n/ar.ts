import { arArtifacts } from './ar_artifacts'
import { arAssistant } from './ar_assistant'
import { arBoot } from './ar_boot'
import { arCapabilities } from './ar_capabilities'
import { arChat } from './ar_chat'
import { arChrome } from './ar_chrome'
import { arCommandCenter } from './ar_command_center'
import { arCommon } from './ar_common'
import { arConnectors } from './ar_connectors'
import { arDiagnostics } from './ar_diagnostics'
import { arFirstRun } from './ar_first_run'
import { arInbox } from './ar_inbox'
import { arSettings } from './ar_settings'
import { defineLocale, type TranslationOverrides } from './define-locale'
import { portalComposerCopy } from './portal-composer-copy'
import { simplifiedAgentsCopy } from './simplified-agents'

export const arOverrides = {
  citationLink: {
    source: 'المصدر',
    quoted: 'اقتباس من قائمة المصادر'
  },
  reportReader: {
    outline: 'المخطط',
    evidence: 'المصادر المذكورة هنا',
    noEvidence: 'لا يستشهد هذا القسم بأي مصدر من القائمة.',
    citedIn: 'مذكور في',
    goToParagraph: 'انتقل إلى الفقرة',
    fetched: 'قُرئ في هذه المحادثة:',
    notFetched: 'لا توجد في هذه المحادثة قراءة لهذا العنوان.',
    chatNotLoaded: 'افتح محادثة هذا التقرير لرؤية قراءاتها لهذا العنوان.',
    read: 'تمت القراءة',
    failed: 'فشل',
    pending: 'جارٍ التحميل',
    unknown: 'النتيجة غير معروضة',
    quoteFound: 'الاقتباس موجود في الصفحة'
  },
  githubPrLink: {
    stateMerged: 'مدموج',
    stateOpen: 'مفتوح',
    stateDraft: 'مسودة',
    stateClosed: 'مغلق',
    branch: 'الفرع',
    privateRepo: 'مستودع خاص'
  },
  linearIssueLink: {
    stateTriage: 'الفرز',
    stateBacklog: 'قائمة الانتظار',
    stateUnstarted: 'للتنفيذ',
    stateStarted: 'قيد التنفيذ',
    stateCompleted: 'مكتمل',
    stateCanceled: 'ملغى',
    priorityUrgent: 'عاجل',
    priorityHigh: 'عالية',
    priorityMedium: 'متوسطة',
    priorityLow: 'منخفضة',
    priority: 'الأولوية',
    assignee: 'المكلّف',
    labels: 'التصنيفات'
  },
  simplifiedAgents: simplifiedAgentsCopy['ar'],
  gatewayGroupOpen: {
    opening: 'جارٍ فتح محادثة المجموعة…',
    lookupFailed: "تعذّر العثور على هذه المجموعة على البوابة. حاول مجددًا.",
    missing: 'لم تعد محادثة المجموعة هذه موجودة.'
  },

  chatAgentChip: {
    hideAgentName: 'إخفاء اسم الوكيل',
    showAgentName: 'إظهار اسم الوكيل'
  },

  catalog: {
    searchCategories: 'البحث في الفئات',
    noCategoryMatches: (query: string) => `لا توجد فئات تطابق «${query}».`,
    clearSearch: 'مسح البحث',
    showAllCategories: (count: number) => `عرض الكل (${count})`,
    add: 'إضافة',
    added: 'تمت الإضافة',
    discover: 'اكتشف',
    featured: 'مميزة',
    explorePlugins: 'استكشف الإضافات',
    exploreSkills: 'استكشف المهارات',
    mostStarred: 'الأكثر حصولًا على نجوم',
    newest: 'الأحدث',
    recentlyUpdated: 'المحدثة مؤخرًا',
    mostUsed: 'الأكثر استخدامًا',
    relevance: 'الصلة',
    updateAvailable: 'تحديث',
    updatesAvailable: (count: number) => `التحديثات · ${count}`,
    alphabetical: 'الاسم',
    sortBy: 'ترتيب حسب',
    seeAll: 'عرض الكل',
    related: 'عناصر مشابهة',
    tags: 'الوسوم',
    screenshots: 'لقطات الشاشة',
    listView: 'عرض القائمة',
    cardView: 'عرض البطاقات',
    installTitle: (name: string) => `تثبيت «${name}»؟`,
    installDescription: 'ستتوفر هذه المهارة في الجلسات الجديدة. ثبّت من المصادر التي تثق بها فقط.',
    installTo: 'التثبيت في',
    thisComputer: 'هذا الكمبيوتر',
    installing: 'جارٍ التثبيت…',
    installComplete: (name: string) => `تم تثبيت «${name}»`,
    destinationChanged: 'تغيرت وجهة التثبيت. أغلق هذا الحوار وافتح رابط التثبيت مجددًا.',
    install: 'تثبيت',
    installed: 'المثبتة',
    searchSkills: 'البحث في المهارات',
    searchPlugins: 'البحث في الإضافات',
    allSources: 'كل المصادر',
    allCategories: 'كل الفئات',
    about: 'نبذة',
    author: 'المؤلف',
    source: 'المصدر',
    category: 'الفئة',
    version: 'الإصدار',
    platforms: 'المنصات',
    requires: 'المتطلبات',
    tools: 'الأدوات',
    hooks: 'الخطافات',
    middleware: 'البرمجيات الوسيطة',
    commands: 'الأوامر',
    license: 'الترخيص',
    addedDate: 'تاريخ الإضافة',
    updatedDate: 'تاريخ التحديث',
    repository: 'المستودع',
    documentation: 'التوثيق',
    noResults: 'لا توجد نتائج مطابقة',
    tryAnother: 'جرّب بحثًا آخر أو امسح عوامل التصفية.',
    clearFilters: 'مسح عوامل التصفية',
    filters: 'عوامل التصفية',
    loadFailed: 'تعذر تحميل الكتالوج',
    retry: 'حاول مرة أخرى',
    more: 'عرض المزيد',
    pinned: 'التزام تمت مراجعته',
    snapshotHint: 'من كتالوج Hermes. لا يتصل التصفح بمستودعات المصدر مطلقًا.',
    installHint: 'راجع المصدر قبل التثبيت. تسري التغييرات على الجلسات الجديدة.',
    results: (count: number) => `النتائج: ${count.toLocaleString('ar')}`,
    back: 'العودة إلى النتائج',
    provider: {
      review: (action: string) => `مراجعة ${action}`,
      confirm: (action: string) => `تأكيد ${action}`,
      actions: { install: 'التثبيت', update: 'التحديث', uninstall: 'إلغاء التثبيت' },
      managed: 'مثبّت من هذا المصدر. تتم مراجعة التحديث والإزالة أولًا؛ ويحدد المصدر كيفية التعامل مع التعديلات المحلية.',
      loading: 'جارٍ تحميل المصدر…',
      empty: 'لا توجد مهارات مطابقة في هذا المصدر.',
      signIn: 'سجّل الدخول عبر الإضافة المزوِّدة لتصفّح هذا المصدر.',
      unavailable: 'هذا المصدر غير متاح. مهاراتك المحلية لم تتغير.',
      incomplete: 'المراجعة غير مكتملة أو أن سياسة المزوِّد لا تسمح بالتأكيد.',
      changed: 'هذه المراجعة لم تعد حديثة. أغلقها واطلب مراجعة جديدة.',
      unknown: 'النتيجة غير معروفة بعد. استعد التأكيد الأصلي قبل بدء إجراء آخر.',
      recover: 'استعادة العملية الأصلية',
      setup: 'إرشادات إعداد فقط. التأكيد لا ينفّذ هذه التعليمات.',
      more: (source: string) => `تحميل المزيد من ${source}`,
      scanVerdict: 'نتيجة الفحص',
      verdicts: { safe: 'آمن', caution: 'تحذير', dangerous: 'خطير', unknown: 'غير معروف' },
      preview: 'معاينة المهارة',
      status: {
        not_installed: 'غير مثبّتة', installed: 'مثبّتة', removed: 'أُزيلت خارج هذا المصدر',
        unmanaged_local: 'نسخة محلية غير مُدارة', pending: 'العملية معلّقة', unavailable: 'المصدر غير متاح',
        unknown: 'النتيجة غير معروفة', completed: 'اكتملت', failed: 'رُفضت العملية'
      }
    }
  },
  connectors: {
    directory: {
      suggested: 'مقترحة',
      allApps: 'كل التطبيقات',
      receiptConnected: apps => `متصلة: ${apps}`,
      receiptNone: 'لم يتم ربط تطبيقات جديدة',
      receiptTimedOut: 'أُغلقت بعد 10 دقائق',
      finishInBrowser: 'أكمل في المتصفح',
      signInFailed: 'تعذّر الاتصال. انقر لإعادة المحاولة'
    }
  },
  sharedMetrics: arCommon.sharedMetrics,
  inbox: arInbox,
  firstRun: arFirstRun,
  externalOpenFailed: arChrome.externalOpenFailed,
  sessionImport: arConnectors.sessionImport,
  sendDiagnostics: arDiagnostics.sendDiagnostics,
  common: arCommon.common,
  fileMenu: arChrome.fileMenu,
  boot: arBoot.boot,
  notifications: arDiagnostics.notifications,
  remoteDisplayBanner: arBoot.remoteDisplayBanner,
  previewDraft: arBoot.previewDraft,
  butterbar: arBoot.butterbar,
  promptNotices: arBoot.promptNotices,
  keepAwakeOffer: arBoot.keepAwakeOffer,
  freePlanLimit: arCommon.freePlanLimit,
  titlebar: arChrome.titlebar,
  keybinds: arChrome.keybinds,
  language: arSettings.language,
  settings: arSettings.settings,
  skills: arCapabilities.skills,
  agents: arCapabilities.agents,
  commandCenter: arCommandCenter.commandCenter,
  messaging: arCommandCenter.messaging,
  profiles: arCommandCenter.profiles,
  modelAssignment: arSettings.modelAssignment,
  cron: arCommandCenter.cron,
  artifacts: arArtifacts.artifacts,
  artifactCard: arArtifacts.artifactCard,
  artifactPreview: arArtifacts.artifactPreview,
  sidebar: arChrome.sidebar,
  composer: {
    imageAttachmentLimit: limit => `يمكن أن تتضمن الرسالة ما يصل إلى ${limit} صور. أزِل الصور الزائدة وأرسل مرة أخرى.`,
    ...portalComposerCopy.ar,
    ...arChat.composer,
    redirect: 'إعادة توجيه التشغيل الحالي',
    queueLostNote: 'فُقد الدور أثناء إعادة التشغيل',
    workerChecking: 'جارٍ التحقق من التشغيل السابق',
    workerPaused: 'تم إيقاف المحادثة مؤقتًا. قد يكون التشغيل السابق مستمرًا.',
    workerStillPaused: 'لا تزال المحادثة متوقفة مؤقتًا. قد يكون التشغيل السابق مستمرًا.',
    workerCheckAgain: 'التحقق مجددًا',
    workerInspect: 'عرض التقدم',
    workerLeavePaused: 'الإبقاء على الإيقاف المؤقت',
    workerCheckFailed: 'تعذر التحقق من التشغيل السابق. لا تزال المحادثة متوقفة مؤقتًا.',
    workerNoProgress: 'لم يتم حفظ أي تقدم بعد.',
    workerReadFailed: 'تعذرت قراءة التقدم المحفوظ.',
    restoreImageDraft: 'استعادة مسودة الصورة',
    queueCancelFailed: 'تعذّر إزالة الدور المنتظر',
    steerAnsweredTitle: 'وصل التصحيح إلى الوكيل',
    steerAnsweredBody: 'انقطع الاتصال، لكن Hermes يُظهر أن الوكيل تلقّى تصحيحك وردّ بعده قبل انتهاء الدور. لم يُرسَل مرة أخرى — راجع الرد لتعرف إن كان قد أثّر.',
    steerUnansweredTitle: 'أُرسل التصحيح دون رد',
    steerUnansweredBody: 'أُرسل تصحيحك، لكن الدور انتهى قبل أن يردّ الوكيل عليه. لم يُرسَل مرة أخرى — تحقّق مما إذا كان قد أثّر قبل تكراره.',
    steerUnknownTitle: 'تعذّر تأكيد التصحيح',
    steerUnknownBody: 'انقطع الاتصال قبل أن يؤكد Hermes تصحيحك، ولا يمكن التحقق من وصوله. لم يُرسَل مرة أخرى — راجع المحادثة قبل تكراره.',
    steerRanSeparatelyTitle: 'أُرسل كرسالة مستقلة',
    steerRanSeparatelyBody: 'انقطع الاتصال قبل أن يوجّه Hermes تصحيحك إلى الدور الجاري، لذا شغّلته قائمة الانتظار كدور مستقل. لقد وصل ولن يُرسَل مرة أخرى — الرد موجود في المحادثة.',
    steerRanSeparatelyFailedTitle: 'أُرسل كرسالة مستقلة، لكنه فشل',
    steerRanSeparatelyFailedBody: 'انقطع الاتصال قبل أن يوجّه Hermes تصحيحك إلى الدور الجاري، لذا شغّلته قائمة الانتظار كدور مستقل، وانتهى ذلك الدور بخطأ. لقد وصل ولن يُرسَل مرة أخرى — راجع الخطأ في المحادثة.',
    queueLostDiscard: 'تجاهل',
    queueLostDiscardTip: 'أعادت البوابة التشغيل أثناء هذا الدور ولا يمكن إكماله. تجاهله لتستمر الأدوار المنتظرة خلفه.'
  },
  statusStack: arChat.statusStack,
  updates: arBoot.updates,
  install: arBoot.install,
  onboarding: arBoot.onboarding,
  modelPicker: arSettings.modelPicker,
  modelVisibility: arSettings.modelVisibility,
  shell: arChrome.shell,
  rightSidebar: arChrome.rightSidebar,
  preview: arArtifacts.preview,
  interfaceMode: arSettings.interfaceMode,
  zones: arChrome.zones,
  contextMenu: arChrome.contextMenu,
  assistant: arAssistant.assistant,
  prompts: arChat.prompts,
  desktop: arChat.desktop,
  errors: arDiagnostics.errors,
  tips: arChat.tips,
  ui: arCommon.ui,
  pageDescriptions: {
    library: 'الصور والملفات والروابط التي أنشأها وكلاؤك أو حفظوها، في مكان واحد.',
    agent: 'ما يستطيع هذا الوكيل فعله، وما يعرفه، ومتى يعمل من تلقاء نفسه.',
    providers: 'خدمات الذكاء الاصطناعي التي تعمل عليها وكلاؤك. سجّل الدخول بحساب أو أضف مفتاحًا.',
    toolsKeys: 'مفاتيح تتيح لوكلائك استخدام أدوات خارجية، مثل البحث على الويب أو الصوت.',
    mainModel: 'النموذج الذي تبدأ به المحادثات الجديدة، ومدى عمق تفكيره.',
    behavior: 'كيف يتحدث إليك وكلاؤك وما يعرضونه في المحادثة.',
    projectsDiscovery: 'حيث يعمل وكلاؤك على هذا الكمبيوتر، والمجلدات التي يفحصها Hermes بحثًا عن المشاريع.'
  },
  freeTier: {
    offer: {
      heading: 'واصل مع Hermes',
      body: 'أنت تستخدم الحصة المجانية. إذا واصلت استخدام Hermes فستبدأ بمواجهة حدود الاستخدام. سجّل الدخول بحساب Nous مجاني للحصول على حصة أكبر.',
      signIn: 'تسجيل الدخول',
      notNow: 'ليس الآن'
    }
  }
} satisfies TranslationOverrides

export const ar = defineLocale(arOverrides)
