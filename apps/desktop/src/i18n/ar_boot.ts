import { arDesktopCommands } from './ar_desktop_commands'
import { arSessionCommands } from './ar_session_commands'
import { arUpdateWait } from './ar_update_wait'
import type { TranslationOverrides } from './define-locale'

export const arBoot = {
  boot: {
    ready: 'Hermes Desktop جاهز',
    loadingDesktopHeadline: 'جارٍ تحميل تطبيق سطح المكتب...',
    loadingSubtitle: 'سيُفتح هنا بمجرد أن يصبح وكيلك جاهزًا. قد يستغرق هذا لحظة.',
    desktopBootFailedWithMessage: message => `فشل تشغيل سطح المكتب: ${message}`,
    steps: {
      connectingGateway: 'جار الاتصال ببوابة سطح المكتب',
      loadingSettings: 'جار تحميل إعدادات Hermes',
      loadingSessions: 'جار تحميل الجلسات الأخيرة',
      retryingRemoteBackend: 'جارٍ إعادة الاتصال بخادم Hermes البعيد…',
      startingDesktopConnection: 'جار بدء اتصال سطح المكتب',
      startingHermesDesktop: 'جار تشغيل Hermes Desktop...'
    },
    // نصوص تشغيل Webapp: تبويب المتصفح لا يسمّي تطبيق سطح المكتب (lib/boot-copy).
    webapp: {
      ready: 'Hermes جاهز',
      loadingHeadline: 'جارٍ تحميل تطبيق الويب...',
      steps: {
        startingConnection: 'جار بدء الاتصال',
        startingHermes: 'جار بدء Hermes...'
      }
    },
    errors: {
      backgroundExited: 'خرجت عملية Hermes الخلفية.',
      backgroundExitedDuringStartup: 'خرجت عملية Hermes الخلفية أثناء بدء التشغيل.',
      backendStopped: 'توقف الخلفية',
      desktopBootFailed: 'فشل تشغيل سطح المكتب',
      gatewayConnectionLost: 'انقطع الاتصال بالبوابة',
      gatewayConnectionLostDetail:
        'Still retrying in the background. You can keep reading and drafting — open Gateway settings if this persists.',
      machineUpdating: machine => `يجري تحديث Hermes على ${machine}`,
      machineUpdatingDetail: 'ستفتح محادثاته من جديد عند انتهاء التحديث. يعيد Hermes الاتصال تلقائيًا.',
      gatewayStopped: machine => (machine ? `Hermes متوقف على ${machine}` : 'Hermes متوقف على ذلك الجهاز'),
      gatewayStoppedDetail: 'أوقفه أحدهم هناك، لذلك لن يعمل من جديد تلقائيًا. شغّله عندما تحتاج إلى محادثاته.',
      startStoppedGateway: 'تشغيل Hermes',
      gatewaySignInRequired: 'تسجيل الدخول للبوابة مطلوب',
      machineSignedOut: machine => `تم تسجيل خروجك من ${machine}`,
      ipcBridgeUnavailable: 'جسر IPC لسطح المكتب غير متاح.'
    },
    causes: {
      savedState: 'لا يستطيع هذا الإصدار من Hermes قراءة جزء من عملك المحفوظ، لذلك لم يبدأ التشغيل.'
    },
    failure: {
      title: 'تعذر تشغيل Hermes',
      description: 'لم تعمل البوابة الخلفية. جرب إحدى خطوات الاسترداد أدناه. لن يحذف ذلك محادثاتك أو إعداداتك.',
      remoteTitle: 'تسجيل الدخول للبوابة البعيدة مطلوب',
      remoteDescription: 'انتهت جلسة البوابة البعيدة. سجل الدخول مرة أخرى لإعادة الاتصال.',
      retry: 'إعادة المحاولة',
      repairInstall: 'إصلاح التثبيت',
      useLocalGateway: 'استخدام البوابة المحلية',
      cloudDownTitle: 'عامل Nous Cloud معطّل',
      cloudDownDescription:
        'يعيد عامل السحابة المُدار من Nous الذي يتصل به هذا البوابة خطأً من الخادم. لا يمكن إعادة تشغيله من هنا — تحقق من حالته، أو بدّل إلى البوابة المحلية، أو احصل على الدعم.',
      cloudDownHint: 'تفتح الأزرار أدناه بوابة Nous (حالة المثيل وعناصر التحكم) أو Discord للحصول على الدعم.',
      cloudDownCheckPortal: 'التحقق من حالة البوابة',
      cloudDownDiscord: 'الحصول على مساعدة عبر Discord',
      openLogs: 'فتح السجلات',
      repairHint: 'يعيد الإصلاح تشغيل المثبت وقد يستغرق بضع دقائق على جهاز جديد.',
      savedStateGuide: 'فتح دليل الاسترداد',
      savedStateHint:
        'إذا انتقلت مؤخرًا إلى إصدار أقدم من Hermes، فأعد تثبيت الإصدار الأحدث. وإلا فاتبع الدليل لاستعادة محادثاتك من قبل التحديث.',
      remoteSignInHint: signInLabel =>
        `يسجّل الخروج من جلسة المتصفح البعيدة المحفوظة، ثم يفتح ${signInLabel}. استخدم البوابة المحلية للتبديل إلى الخلفية المضمنة.`,
      signOutAndSignIn: 'تسجيل الخروج وإعادة تسجيل الدخول',
      hideRecentLogs: 'إخفاء السجلات الأخيرة',
      showRecentLogs: 'إظهار السجلات الأخيرة',
      signedInTitle: 'تم تسجيل الدخول',
      signedInMessage: 'جار إعادة الاتصال بالبوابة البعيدة...',
      signInIncompleteTitle: 'تسجيل الدخول غير مكتمل',
      signInIncompleteMessage: 'أغلقت نافذة تسجيل الدخول قبل اكتمال المصادقة.',
      signInFailed: 'فشل تسجيل الدخول',
      signInToRemoteGateway: 'تسجيل الدخول للبوابة البعيدة',
      signInWithProvider: provider => `تسجيل الدخول عبر ${provider}`,
      identityProvider: 'مزود الهوية'
    }
  },
  keepAwakeOffer: {
    title: 'دخل جهاز الكمبيوتر في وضع السكون أثناء عمل Hermes',
    message:
      'يمكن لـ Hermes إبقاء جهازك مستيقظًا أثناء تشغيل مهمة. ستنطفئ الشاشة كالمعتاد، وقد يدخل الجهاز في وضع السكون عند العمل بالبطارية.',
    action: 'إبقاء الجهاز مستيقظًا أثناء العمل'
  },
  remoteDisplayBanner: {
    message: reason => `العرض البرمجي نشط — تم اكتشاف شاشة بعيدة (${reason}). تم تعطيل تسريع GPU لمنع الوميض.`
  },
  previewDraft: {
    discardTitle: 'تجاهل التغييرات غير المحفوظة؟',
    discardBody: label => `يحتوي ${label} على تعديلات لم تُحفظ. لا يمكن التراجع عن تجاهلها.`,
    discardConfirm: 'تجاهل التغييرات'
  },
  butterbar: {
    goTo: (index, total) => `عرض الإشعار ${index} من ${total}`,
    legal: {
      before: 'يخضع استخدام Hermes Agent لـ',
      terms: 'شروط الخدمة',
      between: ' و',
      privacy: 'سياسة الخصوصية',
      after: ' الخاصة بنا.'
    }
  },
  promptNotices: {
    legacySendUnconfirmed:
      'تعذّر على هذا الخادم تأكيد الإرسال السابق لهذه الرسالة، لذا ربما تم تنفيذها بالفعل. راجع المحادثة قبل إرسالها مرة أخرى.',
    restoredDraftAttachmentsDropped: 'لم تتم استعادة مرفقات رسالتك غير المرسلة. أرفقها مرة أخرى قبل إرسالها.',
    mcpReloadDeferred:
      'هذه المحادثة مشغولة: يُطبَّق تغيير MCP بعد انتهاء دورها وإعادة تحميل MCP مجددًا، أو عند إعادة فتح المحادثة',
    mcpReloadUnavailable: servers => `تعذّر الاتصال: ${servers}`,
    compactedTurnUnavailable: 'تم تلخيص هذه الرسالة عند ضغط المحادثة، لذا لم يعد بالإمكان استعادتها أو تحريرها.',
    staleTurnUnavailable: 'لم تعد هذه الرسالة موجودة في سجل هذه المحادثة.',
    reviewTrashed: count =>
      count === 1
        ? 'تم نقل ملف جديد واحد إلى سلة المهملات. يمكنك استعادته من هناك.'
        : `تم نقل ${count} ملفات جديدة إلى سلة المهملات. يمكنك استعادتها من هناك.`,
    sessionCommands: arSessionCommands,
    desktopCommands: arDesktopCommands
  },
  updates: {
    discontinuedTitle: 'لم يعد إصدار Hermes هذا مدعومًا',
    discontinuedBody: 'لم يعد إصدار Hermes هذا مدعومًا وقد يتوقف عن العمل — ألغِ تثبيته. ستبقى بياناتك على القرص.',
    channels: { stable: 'مستقر', canary: 'تجريبي' },
    bundleSwapPending: 'أعد التشغيل لإكمال التحديث',
    bundleSwapPendingDesc:
      'تم تثبيت التطبيق المحدَّث بالفعل — يكفي إعادة تشغيل Hermes لتحميله. لن تتأثر المحادثات أو الإعدادات.',
    bundleSwapPendingAction: 'إعادة تشغيل Hermes',
    stages: {
      idle: 'جار التحضير...',
      prepare: 'جار التحضير...',
      fetch: 'جار التنزيل...',
      pull: 'أوشكنا على الانتهاء...',
      pydeps: 'جار الإنهاء...',
      update: 'جار تحديث Hermes...',
      rebuild: 'جار إعادة بناء تطبيق سطح المكتب...',
      restart: 'جار إعادة تشغيل Hermes...',
      done: 'اكتمل التحديث',
      manual: 'التحديث من الطرفية',
      guiSkew: 'تحديث تطبيق سطح المكتب',
      error: 'تم إيقاف التحديث مؤقتا'
    },
    checking: 'جار البحث عن تحديثات...',
    checkFailedTitle: 'تعذّر التحقق من التحديثات',
    tryAgain: 'إعادة المحاولة',
    notAvailableTitle: 'التحديث غير متاح',
    unsupportedMessage: 'لا يمكن لهذا الإصدار من Hermes تحديث نفسه من داخل التطبيق.',
    appName: 'Hermes Desktop',
    version: value => `الإصدار ${value}`,
    versionUnavailable: 'الإصدار غير متاح',
    bundleOutOfSync: 'إصدار التطبيق قديم',
    bundleOutOfSyncDesc:
      'تم تحديث وقت تشغيل Hermes، لكن تطبيق سطح المكتب نفسه لا يزال إصدارًا قديمًا — لن تظهر ميزات الواجهة الجديدة (مثل Bot Mode) حتى يتم تحديث التطبيق. شغّل التحديث أدناه لإعادة بناء التطبيق. إذا لم يختفِ هذا التحذير، فأعد التثبيت من أحدث مثبّت لسطح المكتب.',
    bundleOutOfSyncAction: 'الحصول على المثبّت',
    checkNow: 'التحقق الآن',
    checkingShort: 'جار التحقق...',
    seeWhatsNew: 'عرض الجديد',
    releaseNotes: 'ملاحظات الإصدار',
    onLatest: 'أنت على أحدث إصدار',
    installing: 'جار التثبيت...',
    cantReach: 'تعذر الوصول لخدمة التحديث',
    tapCheck: 'اضغط للتحقق من التحديثات.',
    updateReady: count => `${count} تحديث متاح`,
    updateReadyUnknown: 'تحديث جديد جاهز.',
    lastChecked: age => `آخر تحقق ${age}`,
    justNowSuffix: 'الآن',
    never: 'أبدا',
    justNow: 'الآن',
    minAgo: count => `قبل ${count} دقيقة`,
    hoursAgo: count => `قبل ${count} ساعة`,
    daysAgo: count => `قبل ${count} يوم`,
    versionDetailsTitle: 'تفاصيل الإصدار',
    versionDetailsBody: 'هذا التثبيت مُدار خارج التطبيق. حدّثه بالطريقة نفسها التي استخدمتها لتثبيته.',
    versionDetailsVersion: 'الإصدار',
    versionDetailsClient: 'هذا الجهاز',
    versionDetailsBackend: 'الخادم المتصل',
    versionDetailsCommit: 'الالتزام',
    versionDetailsBuildOrigin: 'مصدر البناء',
    versionDetailsDistribution: 'التوزيع',
    versionDetailsDistributionDesktop: 'تطبيق سطح المكتب',
    versionDetailsDistributionDesktopMsix: 'تطبيق سطح المكتب (MSIX)',
    versionDetailsDistributionDesktopInstaller: 'تطبيق سطح المكتب (المُثبِّت)',
    versionDetailsDistributionSourceInstaller: 'المصدر (سكربت التثبيت)',
    versionDetailsDistributionSourceInstallerDesktop: 'المصدر (سكربت التثبيت) + hermes desktop',
    versionDetailsDistributionSource: 'المصدر',
    versionDetailsDistributionSourceDesktop: 'المصدر + hermes desktop',
    versionDetailsDistributionStore: 'Microsoft Store',
    versionDetailsRuntimeEmbedded: 'وقت تشغيل مضمّن',
    versionDetailsRuntimeExternal: 'خارجي (يستخدم وقت تشغيل الجهاز)',
    versionDetailsRuntime: 'وقت التشغيل',
    versionDetailsInstallId: 'معرّف التثبيت',
    versionDetailsUncommittedChanges: '(+ تغييرات غير ملتزمة)',
    connectionRetry: 'تحقق من اتصالك وأعد المحاولة.',
    gitUnusable: 'لم يتمكن Hermes من تشغيل Git على هذا الجهاز، لذا لم يتمكن من التحقق من التحديثات.',
    latestBody: 'أنت تستخدم أحدث إصدار.',
    latestBodyBackend: 'الواجهة الخلفية تعمل بأحدث إصدار.',
    latestBodyBackendTrack: (track: string) => `الواجهة الخلفية تعمل بأحدث إصدار (${track}).`,
    latestBodyBackendAhead: (track: string) => `الواجهة الخلفية متقدمة على أحدث إصدار (${track}).`,
    allSetTitle: 'كل شيء جاهز',
    availableTitle: 'يتوفر تحديث جديد',
    availableBody: 'إصدار جديد من Hermes جاهز للتثبيت.',
    availableTitleBackend: 'يتوفر تحديث للواجهة الخلفية',
    availableBodyBackend: 'إصدار أحدث من واجهة Hermes الخلفية المتصلة جاهز للتثبيت.',
    availableBodyNoChangelog: 'إصدار أحدث جاهز. ملاحظات الإصدار غير متاحة لنوع التثبيت هذا.',
    availableBodyRelease: (tag: string) => `Hermes ${tag} جاهز للتثبيت.`,
    updateNow: 'التحديث الآن',
    restartToUpdate: 'أعد التشغيل للتحديث',
    updateStagedReady: 'التحديث جاهز — أعد التشغيل للتطبيق',
    updatePreparingBackground: 'جارٍ تحضير التحديث في الخلفية…',
    maybeLater: 'ربما لاحقا',
    moreChanges: count => `+ ${count} تغيير${count === 1 ? '' : 'ات'} إضافي مُضمَّن.`,
    copyFullLog: 'نسخ سجل التغييرات الكامل',
    manualTitle: 'التحديث من الطرفية',
    manualUnavailableTitle: 'لا يمكن التحديث من هنا',
    manualBody: 'لقد ثبّتت Hermes من سطر الأوامر، لذا تُجرى التحديثات من هناك أيضا. الصق هذا في طرفيتك:',
    manualBodyBackend: 'تتم إدارة خادم Hermes خارج هذا التطبيق. نفّذ هذا الأمر على الخادم الذي يستضيفه:',
    manualPickedUp: 'سيلتقط Hermes الإصدار الجديد في المرة التالية التي تشغّله فيها.',
    manualPickedUpBackend: 'سيحمّل الخادم الإصدار الجديد بعد اكتمال التحديث.',
    guiSkewTitle: 'تحديث تطبيق سطح المكتب',
    guiSkewBody:
      'تم تحديث الواجهة الخلفية، لكن حزمة تطبيق سطح المكتب هذه لم تتغير. حدّث أو أعد تثبيت تطبيق Hermes لسطح المكتب (ملف AppImage / ‎.deb / ‎.rpm) لمطابقته.',
    copy: 'نسخ',
    copied: 'تم النسخ',
    done: 'تم',
    applyingBody:
      'يتولّى مُحدِّث Hermes المهمة في نافذته الخاصة ويعيد فتح Hermes تلقائيا عند الانتهاء. الرجاء عدم إعادة فتح Hermes بنفسك أثناء التحديث.',
    applyingBodyBackend:
      'تطبّق الواجهة الخلفية البعيدة التحديث وستعيد التشغيل. يعيد Hermes الاتصال تلقائيا عند عودتها.',
    applyingClose: 'ستُغلق هذه النافذة أثناء تشغيل التحديث، ثم يعيد Hermes فتح نفسه تلقائيا.',
    errorTitle: 'لم يكتمل التحديث',
    errorBody: 'لا داعي للقلق — لم يُفقد شيء. يمكنك إعادة المحاولة الآن.',
    blockerTitle: 'إغلاق المعاينات المحلية لتحديث Hermes؟',
    blockerBody: 'يحتاج Hermes إلى إيقاف هذه المعاينات المحلية قبل التحديث. لن يؤدي ذلك إلى تعديل ملفاتك أو حذفها.',
    foreignBlockerTitle: 'أغلق العمليات الأخرى لتحديث Hermes',
    foreignBlockerBody:
      'لا يمكن لـ Hermes إغلاق هذه العمليات تلقائيًا بأمان. أغلق التطبيق أو الطرفية أو الخدمة التي تشغّل كل عملية، ثم حاول التحديث مرة أخرى.',
    mixedBlockerBody:
      'يمكن لـ Hermes إغلاق المعاينات المحلية المدرجة أدناه. يجب إغلاق العمليات الأخرى يدويًا قبل متابعة التحديث.',
    closePreviewsAndUpdate: 'إغلاق المعاينات والتحديث',
    closePreviewsAndCheckAgain: 'إغلاق المعاينات والتحقق مجددًا',
    localPreview: 'معاينة محلية',
    portLabel: port => `المنفذ ${port}`,
    pidLabel: pid => `معرّف العملية ${pid}`,
    technicalDetails: 'التفاصيل التقنية',
    notNow: 'ليس الآن',
    clientAlsoBehindTitle: 'تطبيق سطح المكتب متأخر',
    clientAlsoBehindMessage:
      'الخادم الخلفي محدث، لكن تطبيق سطح المكتب هذا لا يزال على إصدار أقدم. حدّثه للحصول على أحدث الإصلاحات.',
    clientAlsoBehindAction: 'تحديث تطبيق سطح المكتب',
    everythingDispatched: 'تم إرسال التحديث',
    everythingSkipped: 'تم التخطي',
    everythingRowFailed: 'فشل التحديث',
    everythingFanoutFailedTitle: 'تعذر تحديث المثيلات الأخرى',
    changeLogNew: 'جديد',
    changeLogFixed: 'إصلاحات',
    changeLogFaster: 'أسرع',
    changeLogImproved: 'تحسينات',
    changeLogOther: 'تحسينات أخرى',
    changeLogFallbackLabel: 'في هذا التحديث',
    changeLogFallbackItem: 'تحسينات وإصلاحات',
    wait: arUpdateWait,
    applyStatus: {
      preparing: 'جار تحديث الواجهة الخلفية...',
      pulling: 'جار تحديث الواجهة الخلفية...',
      restarting: 'تعيد الواجهة الخلفية التشغيل لتحميل التحديث...',
      notAvailable: 'التحديث غير متاح لهذه الواجهة الخلفية.',
      failed: 'فشل تحديث الواجهة الخلفية.',
      noReturn: 'لم تعد الواجهة الخلفية إلى الاتصال. قد لا يكون التحديث قد اكتمل — تحقق من مضيف الواجهة الخلفية.'
    }
  },
  install: {
    stageStates: {
      pending: 'قيد الانتظار',
      running: 'جار التثبيت',
      succeeded: 'تم',
      skipped: 'تم التخطي',
      failed: 'فشل'
    },
    oneTimeTitle: 'يحتاج Hermes إلى تثبيت لمرة واحدة',
    unsupportedDesc: platform =>
      `التثبيت التلقائي عند أول تشغيل غير متاح على ${platform} بعد. افتح الطرفية وشغّل الأمر أدناه، ثم أعد تشغيل هذا التطبيق. ستتخطى عمليات التشغيل اللاحقة هذه الخطوة.`,
    installCommand: 'أمر التثبيت',
    copyCommand: 'نسخ الأمر',
    viewDocs: 'عرض مستندات التثبيت',
    installTo: 'سيتم التثبيت في',
    retryAfterRun: 'لقد شغّلته -- إعادة المحاولة',
    chooseCloudAgents: 'اختر الوكلاء الذين تريد الاتصال بهم. سيفتح أول وكيل تختاره الآن.',
    runLocally: 'تشغيل Hermes محليًا',
    fullDesktopDownload: 'افتح صفحة تنزيل تطبيق سطح المكتب الكامل.',
    remoteAccessOff: 'وصول الوكلاء البعيدين إلى هذا الكمبيوتر معطّل افتراضيًا.',
    changeCloudAccount: 'استخدام حساب أو فريق آخر',
    failedTitle: 'فشل التثبيت',
    settingUpTitle: 'جار إعداد وكيل Hermes',
    finishingTitle: 'جار الإنهاء',
    failedDesc:
      'فشلت إحدى خطوات التثبيت. على Windows، قد يحدث هذا إذا كان هناك نسخة أخرى من Hermes CLI أو تطبيق سطح المكتب قيد التشغيل. أوقف أي نسخ Hermes قيد التشغيل، ثم أعد المحاولة. تحقق من التفاصيل أدناه أو من سجل سطح المكتب للحصول على النص الكامل.',
    activeDesc:
      'هذا إعداد لمرة واحدة. يقوم مثبّت Hermes بتنزيل التبعيات وتهيئة جهازك. ستتخطى عمليات التشغيل اللاحقة هذه الخطوة.',
    progress: (completed, total) => `اكتملت ${completed} من ${total} خطوة`,
    currentStage: stage => ` -- الآن: ${stage}`,
    fetchingManifest: 'جار جلب بيان المثبّت...',
    error: 'خطأ',
    hideOutput: 'إخفاء مخرجات المثبّت',
    showOutput: 'إظهار مخرجات المثبّت',
    lines: count => `${count} سطر`,
    noOutput: 'لا توجد مخرجات بعد.',
    cancelling: 'جار الإلغاء...',
    cancelInstall: 'إلغاء التثبيت',
    transcriptSaved: 'تم حفظ النص الكامل في',
    copiedOutput: 'تم النسخ!',
    copyOutput: 'نسخ المخرجات',
    reloadRetry: 'إعادة التحميل وإعادة المحاولة'
  },
  onboarding: {
    headerTitle: 'لنُعِدّ لك Hermes Agent',
    headerDesc: 'اربط مزوّد نماذج لبدء المحادثة. معظم الخيارات تتطلب نقرة واحدة.',
    preparingInstall: 'يُكمل Hermes التثبيت. عادة ما يستغرق ذلك أقل من دقيقة في أول تشغيل.',
    starting: 'جار بدء Hermes...',
    setupSlowTitle: 'يستغرق الإعداد وقتا أطول من المعتاد.',
    setupSlowBody: 'لا يزال Hermes قيد البدء في الخلفية.',
    continueWithoutSetup: 'المتابعة دون إعداد',
    lookingUpProviders: 'جار البحث عن المزوّدين...',
    collapse: 'طي',
    otherProviders: 'مزودون آخرون',
    haveApiKey: 'لديك مفتاح API',
    chooseLater: 'سأختار مزوّدا لاحقا',
    recommended: 'موصى به',
    otherProvider: {
      title: provider => `لا يمكن استخدام ${provider} حالياً`,
      message: other => `لا يزال ${other} متصلاً. اختر أحد نماذجه لمتابعة الدردشة.`,
      chooseModel: 'اختيار نموذج'
    },
    connected: 'متصل',
    featuredPitch: 'اشتراك واحد، أكثر من 300 نموذج متقدم — الطريقة الموصى بها لتشغيل Hermes',
    fireworksPitch: 'نماذج مفتوحة سريعة مع استضافة Fireworks.',
    openRouterPitch: 'مفتاح واحد لمئات النماذج — خيار افتراضي جيد',
    apiKeyOptions: {
      openrouter: {
        short: 'مفتاح واحد، نماذج كثيرة',
        description: 'يستضيف مئات النماذج خلف مفتاح واحد. خيار افتراضي جيد للتثبيتات الجديدة.'
      },
      openai: {
        short: 'نماذج من فئة GPT',
        description: 'وصول مباشر إلى نماذج OpenAI.'
      },
      gemini: {
        short: 'نماذج Gemini',
        description: 'وصول مباشر إلى نماذج Google Gemini.'
      },
      xai: {
        short: 'نماذج Grok',
        description: 'وصول مباشر إلى نماذج xAI Grok.'
      },
      local: {
        short: 'مستضاف ذاتيا',
        description:
          'وجّه Hermes إلى نقطة نهاية محلية أو مستضافة ذاتيا متوافقة مع OpenAI (vLLM، llama.cpp، Ollama، إلخ).'
      }
    },
    backToSignIn: 'العودة إلى تسجيل الدخول',
    getKey: 'الحصول على مفتاح',
    replaceCurrent: 'استبدال القيمة الحالية',
    pasteApiKey: 'ألصق مفتاح API',
    localApiKeyPlaceholder: 'مفتاح API (اختياري — فقط إذا كانت نقطة النهاية تتطلبه)',
    couldNotSave: 'تعذر حفظ بيانات الاعتماد.',
    connecting: 'جار الاتصال',
    update: 'تحديث',
    flowSubtitles: {
      pkce: 'يفتح المتصفح لتسجيل الدخول ثم يتابع هنا',
      device_code: 'يفتح صفحة تحقق في المتصفح — يتصل Hermes تلقائياً',
      external: 'سجل الدخول مرة واحدة في الطرفية ثم عد إلى المحادثة'
    },
    startingSignIn: provider => `جار بدء تسجيل الدخول لـ ${provider}...`,
    verifyingCode: provider => `جار التحقق من الرمز عبر ${provider}...`,
    connectedProvider: provider => `تم ربط ${provider}`,
    connectedPicking: provider => `تم ربط ${provider}. جار اختيار نموذج افتراضي...`,
    signInFailed: 'فشل تسجيل الدخول. حاول مرة أخرى.',
    signInExpired:
      'انتهت مهلة انتظار التفويض. السبب الأكثر شيوعًا هو تعطّل صفحة تسجيل الدخول في تبويب المتصفح (مشكلة من جهة الخادم) — أكمل تسجيل الدخول هناك ثم أعد المحاولة. إذا استمر الفشل، استخدم مفتاح API أو واجهة سطر الأوامر بدلاً من ذلك.',
    pickDifferentProvider: 'اختر مزوداً آخر',
    signInWith: provider => `تسجيل الدخول عبر ${provider}`,
    openedBrowser: provider => `فتحنا ${provider} في المتصفح.`,
    authorizeThere: 'صرّح لـ Hermes هناك.',
    copyAuthCode: 'إذا لم يعد المتصفح إلى هنا تلقائيًا، فانسخ رمز التفويض أو عنوان URL الكامل لإعادة التوجيه من شريط عنوان المتصفح وألصقه أدناه.',
    pasteAuthCode: 'ألصق رمز التفويض أو عنوان URL لإعادة التوجيه',
    reopenAuthPage: 'إعادة فتح صفحة التفويض',
    waitingAuthorize: 'بانتظار التفويض...',
    runOnMachine: machine => `شغّله على ${machine}، وليس على هذا الكمبيوتر.`,
    externalPending: provider =>
      `${provider} يسجل الدخول عبر أداة سطر الأوامر الخاصة به. شغّل هذا الأمر في الطرفية، ثم عد واختر "سجلت الدخول":`,
    qwenOAuthDiscontinued:
      'تم إيقاف تسجيل الدخول إلى Qwen عبر OAuth. شغّل هذا الأمر في الطرفية، واختر موفّر Qwen يستخدم مفتاح API، ثم عد واختر "سجلت الدخول":',
    signedIn: 'سجلت الدخول',
    deviceCodeOpened: provider => `فتحنا ${provider} في المتصفح. أدخل هذا الرمز هناك:`,
    reopenVerification: 'إعادة فتح صفحة التحقق',
    copy: 'نسخ',
    defaultModel: 'النموذج الافتراضي',
    defaultReadyDesc: 'يمكنك تغيير النموذج الافتراضي الآن أو في أي وقت من محرر الرسائل.',
    defaultUnchangedDesc: 'لم يتم تغيير النموذج الافتراضي. النماذج الجديدة جاهزة في منتقي النماذج.',
    freeTier: 'الطبقة المجانية',
    pro: 'مدفوع',
    free: 'مجاني',
    price: (input, output) => `${input} إدخال / ${output} إخراج لكل مليون رمز`,
    change: 'تغيير',
    startChatting: 'ابدأ',
    docs: provider => `وثائق ${provider}`,
    cliSignIn: {
      intro: 'يفتح متصفحك صفحة تسجيل الدخول. وافق هناك وسيتولى Hermes الباقي.',
      runYourself: 'تفضّل الطرفية؟ شغّل الأمر بنفسك',
      starting: 'جار فتح صفحة تسجيل الدخول…',
      opened:
        'صفحة تسجيل الدخول مفتوحة في متصفحك. وافق هناك وسيكتمل الأمر تلقائيا. وإذا عرضت الصفحة رمزا بدلا من ذلك، فالصقه أدناه.',
      startButton: 'فتح صفحة تسجيل الدخول',
      rowSubtitle: 'سجّل الدخول عبر متصفحك',
      codeLabel: 'الرمز من صفحة تسجيل الدخول',
      codePlaceholder: 'الصق الرمز',
      reopen: 'إعادة فتح صفحة تسجيل الدخول',
      waiting: 'بانتظار إكمالك في المتصفح…',
      accountAddedTitle: 'تمت إضافة الحساب',
      signedInAgainTitle: 'تم تسجيل الدخول',
      accountAdded: provider => `أُضيف حساب ${provider} آخر. ينتقل Hermes إلى الحساب التالي عندما يبلغ أحدها حد خطته.`,
      signedInAgain: provider => `تم تسجيل الدخول إلى حساب ${provider} مجددا.`,
      accountsTitle: 'الحسابات',
      accountsIntro: 'يستخدم Hermes حسابا واحدا في كل مرة وينتقل إلى التالي عندما يبلغ حد خطته.',
      addAccount: provider => `إضافة حساب ${provider} آخر`,
      stateActive: 'قيد الاستخدام',
      stateReady: 'جاهز',
      stateSignedOut: 'تم تسجيل الخروج',
      stateRateLimited: time => `بلغ حد الخطة · يعود في ${time}`,
      signInAgain: 'تسجيل الدخول مجددا',
      remove: label => `إزالة ${label}`,
      removeDetail: 'سيتوقف Hermes عن استخدام هذا الحساب وينسى تسجيل دخوله على هذا الكمبيوتر. لن يتغير الحساب نفسه.'
    }
  }
} satisfies Pick<
  TranslationOverrides,
  | 'boot'
  | 'remoteDisplayBanner'
  | 'previewDraft'
  | 'butterbar'
  | 'promptNotices'
  | 'keepAwakeOffer'
  | 'updates'
  | 'install'
  | 'onboarding'
>
