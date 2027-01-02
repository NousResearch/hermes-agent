import type { TranslationOverrides } from './define-locale'

export const arDiagnostics = {
  sendDiagnostics: {
    title: 'إرسال التشخيصات إلى Nous',
    privacyNotice:
      'سيؤدي هذا إلى رفع حزمة تصحيح إلى التخزين الداخلي لدى Nous (ليست لصيقة عامة). تتضمن معلومات النظام (نظام التشغيل، الإصدارات، المزوّد، وأنواع مفاتيح API المُهيأة — وليس المفاتيح نفسها أبداً) والسجلات الكاملة للوكيل والبوابة وسطح المكتب (حتى 512 كيلوبايت لكل منها، ومن المرجح أن تحتوي على محتوى المحادثات ومخرجات الأدوات ومسارات الملفات). تُحجب الأسرار قبل الرفع. لا يمكن الاطلاع عليها إلا لموظفي Nous ومشرفي Discord المعتمدين، وتُحذف تلقائياً بعد 14 يوماً.',
    upload: 'رفع',
    uploading: 'جارٍ الرفع…',
    cancel: 'إلغاء',
    close: 'إغلاق',
    copyLink: 'نسخ الرابط',
    uploadIdFallback: id => `لم يتم إرجاع رابط عرض — اذكر معرّف الرفع ${id} للدعم`,
    doneTitle: 'تم إرسال التشخيصات',
    doneDescription: 'تم رفع الحزمة بشكل خاص. شارك الرابط أدناه في محادثة الدعم لكي يتمكن الفريق من رؤية سجلاتك.',
    failedTitle: 'فشل الرفع',
    failedHint:
      'يمكنك أيضاً تشغيل `hermes debug share --nous` من الطرفية، أو `hermes debug share --local` لعرض التقرير دون رفعه.',
    handoffLead: 'تابع النقاش في:',
    links: {
      github: 'GitHub Issues',
      portal: 'دعم بوابة Nous',
      discord: 'Discord'
    }
  },
  notifications: {
    region: 'الإشعارات',
    providerAuth: {
      signInExpired: provider => `انتهت صلاحية تسجيل الدخول إلى ${provider}. سجّل الدخول مرة أخرى.`
    },
    hide: 'إخفاء',
    show: 'إظهار',
    more: count => `${count} إشعار إضافي`,
    clearAll: 'مسح الكل',
    dismiss: 'إغلاق الإشعار',
    details: 'التفاصيل',
    copyDetail: 'نسخ التفاصيل',
    copyDetailFailed: 'تعذر نسخ تفاصيل الإشعار',
    backendOutOfDateTitle: 'الخلفية قديمة',
    backendOutOfDateMessage: 'خلفية Hermes أقدم من إصدار سطح المكتب الحالي وقد لا تعمل كما يجب. حدثهما ليتوافقا.',
    desktopOutOfDateTitle: 'التطبيق قديم',
    desktopOutOfDateMessage: 'تطبيق Hermes أقدم من الخلفية المتصل بها وقد لا يعمل كما يجب. حدّث التطبيق ليتوافقا.',
    updateDesktopApp: 'تحديث التطبيق',
    updateHermes: 'تحديث Hermes',
    updateReadyTitle: 'التحديث جاهز',
    updateReadyMessage: count => `${count} تغيير جديد متاح.`,
    updateReadyMessageUnknown: 'يتوفر تحديث جديد.',
    seeWhatsNew: 'عرض الجديد',
    mcp: {
      needsAuthTitle: 'خادم MCP يحتاج إلى إعادة المصادقة',
      needsAuthMessage: name => `يحتاج ${name} MCP إلى إعادة المصادقة.`,
      errorTitle: 'تعذر الوصول إلى خادم MCP',
      errorMessage: name => `فشل فحص سلامة ${name} MCP.`,
      signIn: 'تسجيل الدخول',
      view: 'عرض',
      disable: 'تعطيل',
      disabledMessage: name => `تم تعطيل ${name} MCP. يمكنك إعادة تفعيله في أي وقت من الإمكانات → MCP.`,
      disableFailed: name => `تعذّر تعطيل ${name} MCP.`
    },
    configIssues: {
      title: 'مشكلات في config.yaml',
      message: (count: number) =>
        `عثر Hermes على ${count} من المشكلات في config.yaml. قد يتم تجاهل هذه الإعدادات حتى يتم إصلاحها.`
    },
    errors: {
      elevenLabsNeedsKey: 'يتطلب ElevenLabs STT المفتاح ELEVENLABS_API_KEY.',
      noSttProvider: 'لا يوجد مزود جاهز لتحويل الكلام إلى نص لهذا الوكيل. اختر واحدًا من الإعدادات ← الصوت.',
      elevenLabsRejectedKey: 'رفض ElevenLabs مفتاح API (401).',
      diskFull: 'القرص ممتلئ — حرّر مساحة ثم أعد المحاولة.',
      methodNotAllowed: 'رفضت خلفية سطح المكتب هذا الطلب (405 Method Not Allowed). جرب إعادة تشغيل Hermes Desktop.',
      microphonePermission: 'تم رفض إذن الميكروفون.',
      tooLarge: 'رسالة الخطأ أكبر من أن تُعرض.',
      errorPage: (status: null | number) =>
        status === null ? 'أعاد الخادم خطأً. حاول مرة أخرى.' : `أعاد الخادم خطأً (${status}). حاول مرة أخرى.`,
      openaiRejectedApiKey: 'رفض OpenAI مفتاح API.',
      openaiTtsNeedsKey: 'يتطلب OpenAI TTS المفتاح VOICE_TOOLS_OPENAI_KEY أو OPENAI_API_KEY.',
      codeSkewRestartRequired: 'بعد التحديث ما زال هذا الخلفية يشغّل كودا قديما. أعد تشغيله لتحميل الكود الجديد.',
      gatewayNoReply: 'يستغرق Hermes وقتًا طويلًا للرد. ربما يكون مشغولًا؛ حاول مرة أخرى بعد قليل.',
      gatewayDisconnected: 'انقطع الاتصال بـ Hermes. سيعيد الاتصال تلقائيًا؛ حاول مرة أخرى بعد قليل.',
      gatewayConnectionChanged: 'أعاد Hermes الاتصال أثناء تنفيذ هذا. حاول مرة أخرى.',
      gatewayNotConnected: 'Hermes غير متصل بعد. حاول مرة أخرى بعد قليل.',
      gatewayUnreachable: 'تعذّر الوصول إلى Hermes. تأكد من أنه يعمل، ثم حاول مرة أخرى.',
      gatewayRestarting: 'يُعاد تشغيل Hermes. حاول مرة أخرى بعد قليل.'
    },
    voice: {
      configureSpeechToText: 'اضبط تحويل الكلام إلى نص لاستخدام وضع الصوت.',
      couldNotStartSession: 'تعذر بدء جلسة الصوت',
      autoFallback: (engine, vendor, next) =>
        `لم يبدأ ${engine} بحسابك في ${vendor}، لذا يستخدم الوضع التلقائي ${next} لهذه المكالمة.`,
      authFallbackQuota: (engine, account, vendor) =>
        `نفدت حصة الصوت في ${account}، لذا تعمل مكالمة ${engine} هذه عبر مفتاح ${vendor} API (يُحتسب بالدقيقة).`,
      authFallbackRefused: (engine, account, vendor) =>
        `رفضت خطة ${account} تشغيل ${engine}، لذا تعمل هذه المكالمة عبر مفتاح ${vendor} API (يُحتسب بالدقيقة).`,
      authFallbackToNous: (engine, account, vendor, fromKey) =>
        fromKey
          ? `تعذّر على مفتاح API من ${vendor} استقبال مكالمة ${engine} هذه، لذا تعمل عبر أرصدة Nous (تُحتسب بالثانية).`
          : `تعذّر على خطة ${account} استقبال مكالمة ${engine} هذه، لذا تعمل عبر أرصدة Nous (تُحتسب بالثانية).`,
      subscriptionRefused: (engine, account, vendor, hasKey) =>
        hasKey
          ? `تعذّر بدء ${engine} بخطة ${account}: نفدت حصة الصوت أو لا تشمل الخطة الصوت. حوّل ${engine} إلى مفتاح ${vendor} API لمتابعة الحديث.`
          : `تعذّر بدء ${engine} بخطة ${account}: نفدت حصة الصوت أو لا تشمل الخطة الصوت. أضف مفتاح ${vendor} API لمتابعة الحديث.`,
      useApiKey: vendor => `استخدام مفتاح ${vendor} API`,
      microphoneAccessDenied: 'تم رفض الوصول إلى الميكروفون.',
      microphoneConstraintsUnsupported: 'قيود الميكروفون غير مدعومة على هذا الجهاز.',
      microphoneFailed: 'فشل الميكروفون',
      microphoneInUse: 'الميكروفون مستخدم من تطبيق آخر.',
      microphoneNeedsHttps:
        'يحتاج الميكروفون إلى اتصال آمن. افتح Webapp عبر HTTPS، أو عبر نفق SSH إلى 127.0.0.1، لاستخدامه.',
      microphonePermissionDenied: 'تم رفض إذن الميكروفون.',
      microphoneBlockedByWindows:
        'يحظر Windows الميكروفون. شغّل Hermes Agent (أو تطبيقات سطح المكتب) من إعدادات Windows > الخصوصية والأمان > الميكروفون، ثم أعد المحاولة.',
      microphoneStartFailed: 'تعذر بدء تسجيل الميكروفون.',
      microphoneUnsupported: 'هذا المتصفح لا يدعم تسجيل الميكروفون.',
      noMicrophone: 'لم يتم العثور على ميكروفون.',
      chosenMicrophoneMissing: name => `الميكروفون «${name}» غير متصل. يُستخدم الميكروفون الافتراضي.`,
      noSpeechDetected: 'لم يتم اكتشاف كلام',
      playbackFailed: 'فشل تشغيل الصوت',
      ackCode: 'أعمل على ذلك.',
      ackDefault: 'لحظة واحدة.',
      ackSteer: 'حسنًا، سأضيف ذلك.',
      ackWeb: 'سأتحقق من ذلك الآن.',
      promptApproval: what => `يريد Hermes ${what}. هل يتابع؟ قل نعم أو لا.`,
      promptChoices: list => `خياراتك: ${list}.`,
      promptNotChosen: 'لم أختر أي شيء.',
      fullAnswerInChat: 'الإجابة الكاملة في المحادثة.',
      progressCode: 'ما زلت أعمل، أراجع التفاصيل الآن.',
      progressCodeLater: 'ما زلت أعمل، أجمع كل شيء معًا.',
      progressDefault: 'ما زلت أعمل على ذلك.',
      progressDefaultLater: 'ما زلت أعمل، هذا يستغرق بعض الوقت.',
      progressRead: 'ما زلت أبحث، أقرأ التفاصيل الآن.',
      progressReadLater: 'ما زلت أقرأ، أستخلص المهم.',
      progressSearch: 'ما زلت أبحث، أراجع المصادر الآن.',
      progressSearchLater: 'ما زلت أبحث، أقارن ما وجدته.',
      speechFailed: p => `تعذّر نطق الردود: فشل ${p}. تبقى الردود في المحادثة؛ راجع الإعدادات > الصوت.`,
      speechKeyRejected: p => `تعذّر نطق الردود: رفض ${p} المفتاح. أصلحه من الإعدادات > الصوت.`,
      speechProviderUnknown: 'مزوّد الصوت',
      speechUnavailable: 'تعذّر نطق الردود: لم يُعدّ صوت لهذا الوكيل. تبقى الردود في المحادثة.',
      recordingFailed: 'فشل التسجيل',
      sayStopToEnd: phrase => `قل "${phrase}" لإنهاء المحادثة الصوتية.`,
      transcriptionFailed: 'فشل التفريغ النصي',
      transcriptionUnavailable: 'التفريغ النصي غير متاح.',
      tryRecordingAgain: 'حاول التسجيل مرة أخرى.',
      unavailable: 'الصوت غير متاح',
      liveEnded: 'انتهت جلسة الصوت المباشر',
      liveEndedConnectionLost: 'فقدت جلسة الصوت المباشر اتصالها.',
      liveEndedClosed: 'أغلقت الخدمة جلسة الصوت المباشر.',
      liveEndedSessionLimit: 'بلغت المكالمة الصوتية المباشرة حد الخدمة البالغ 10 دقائق.',
      liveCallAgain: 'اتصل مجددًا',
      liveError: 'الصوت المباشر',
      liveDelegationFailed: 'تعذّر تسليم الطلب إلى Hermes',
      liveUnavailable: reason => `المحادثة الصوتية المباشرة غير متاحة: ${reason}. يُستخدم تحويل الكلام إلى نص بدلًا منها.`
    },
    native: {
      approvalTitle: 'مطلوب موافقة',
      approvalTitleNamed: session => `مطلوب موافقة — ${session}`,
      approveAction: 'موافقة',
      rejectAction: 'رفض',
      accessTitle: 'مطلوب الوصول إلى مجلد',
      accessTitleNamed: session => `مطلوب الوصول إلى مجلد — ${session}`,
      accessReadBody: folder => `قراءة فقط: ${folder}`,
      accessReadWriteBody: folder => `قراءة وكتابة: ${folder}`,
      networkTitle: 'مطلوب الوصول إلى موقع',
      networkTitleNamed: session => `مطلوب الوصول إلى موقع — ${session}`,
      scheduleTitle: 'يريد Hermes جدولة مهمة',
      scheduleTitleNamed: session => `يريد Hermes جدولة مهمة — ${session}`,
      scheduleEditTitle: 'يريد Hermes تعديل مهمة مجدولة',
      scheduleEditTitleNamed: session => `يريد Hermes تعديل مهمة مجدولة — ${session}`,
      spendTitle: 'يريد Hermes بدء فيديو مدفوع',
      spendTitleNamed: session => `يريد Hermes بدء فيديو مدفوع — ${session}`,
      allowAction: 'السماح',
      denyAction: 'رفض',
      inputTitle: 'مطلوب إدخال',
      inputTitleNamed: session => `مطلوب إدخال — ${session}`,
      inputBody: 'ينتظر Hermes ردّك.',
      turnDoneTitle: 'أنهى Hermes',
      turnDoneBody: 'اكتملت الرسالة.',
      turnErrorTitle: 'فشلت الجولة',
      backgroundDoneTitle: 'انتهت المهمة في الخلفية',
      backgroundFailedTitle: 'فشلت المهمة في الخلفية'
    }
  },
  errors: {
    genericFailure: 'حدث خطأ',
    boundaryTitle: 'تعطل جزء من الواجهة',
    boundaryDesc: 'يمكنك إعادة تحميل النافذة أو فتح السجلات لمعرفة التفاصيل.',
    reloadWindow: 'إعادة تحميل النافذة',
    openLogs: 'فتح السجلات'
  }
} satisfies Pick<TranslationOverrides, 'sendDiagnostics' | 'notifications' | 'errors'>
