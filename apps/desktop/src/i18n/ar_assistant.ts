import { arThemePicker } from './ar_theme_picker'
import type { TranslationOverrides } from './define-locale'

export const arAssistant = {
  assistant: {
    mcpSetup: {
      signInGatewayOld: 'إصدار Hermes على الجهاز الآخر قديم جدًا لإكمال تسجيل الدخول من هنا. حدّثه ثم حاول مرة أخرى.',
      signInNoAddress: 'لا يملك الجهاز الذي يشغّل Hermes عنوان ويب عامًا، لذا لا يمكن لصفحة تسجيل الدخول العودة إلى هذا المتصفح. اضبط webapp.public_url هناك، أو سجّل الدخول من Hermes Desktop.',
      signInDeclined: 'رُفض تسجيل الدخول في المتصفح.',
      signInTimedOut: 'لم يكتمل تسجيل الدخول في الوقت المحدد.',
      launchCommand: target => `يشغّل: ${target}`,
      launchRemote: target => `يتصل بـ: ${target}`,
      updateTitle: 'تحديث خوادم MCP',
      updated: server => `تم تحديث ${server}`,
      disableTitle: 'تعطيل خوادم MCP',
      removeTitle: 'إزالة خوادم MCP',
      updateAction: 'تحديث',
      disableAction: 'تعطيل',
      removeAction: 'إزالة',
      disabled: server => `تم تعطيل ${server}`,
      removed: server => `تمت إزالة ${server}`,
      launchPrevious: target => `سابقاً: ${target}`,
      launchEnv: keys => `متغيرات البيئة: ${keys}`,
      launchCwd: dir => `مجلد العمل: ${dir}`
    },
    catalogInstall: {
      preparing: 'جارٍ تجهيز التثبيت…',
      install: 'تثبيت',
      advanced: 'خيارات متقدمة',
      skip: 'تخطٍّ',
      installing: 'جارٍ التثبيت…',
      installed: 'مثبّت',
      notInstalled: 'غير مثبّت',
      failed: 'فشل',
      showNames: 'إظهار الأسماء',
      hideNames: 'إخفاء الأسماء',
      skill: name => `المهارة ${name}`,
      kind: { plugin: 'إضافة', skill: 'مهارة' },
      tier: { official: 'رسمي', verified: 'موثّق', community: 'مجتمعي' },
      targetProfile: profile => `يُثبَّت في ملفك الشخصي ${profile}`,
      sendFailed: 'تعذّر إرسال ردك. حاول مرة أخرى.',
      commitLabel: 'الإيداع',
      subdirLabel: 'المجلد',
      securityHeading: 'الأمان',
      scan: { passed: 'نجح الفحص', warnings: 'وجد الفحص تحذيرات', failed: 'فشل الفحص' },
      requirementsLabel: 'المتطلبات',
      credentialsHeading: 'بيانات الاعتماد'
    },
    thread: {
      loadingSession: 'جار تحميل الجلسة...',
      showEarlier: 'عرض الرسائل الأقدم',
      showNewer: 'عرض الرسائل الأحدث',
      loadingResponse: 'جار تحميل الرد...',
      waitingForModel: model => `بانتظار ${model}`,
      waitingForResponse: 'بانتظار الرد',
      responseStopped: 'توقف الرد',
      responseStoppedBy: (cause: string) => `توقف الرد: ${cause}`,
      stoppedByUserNoReply: 'أوقفته أنت قبل وصول أي رد.',
      stoppedUnknownReason: 'توقفت هذه الجولة قبل تسجيل السبب.',
      waitingForNetwork: host =>
        `بانتظار الشبكة: تعذّر الوصول إلى ${host}. سيتابع Hermes تلقائيًا عند عودتها. اضغط «إيقاف» للإنهاء.`,
      waitingSlowModel: model => `بانتظار ${model} · يستغرق وقتاً أطول من المعتاد`,
      waitingSlowResponse: 'يستغرق وقتاً أطول من المعتاد',
      stillThinking: 'ما زال يفكّر',
      reviewingToolOutput: 'مراجعة مخرجات الأداة',
      continuingWithModel: model => `المتابعة مع ${model}`,
      finishingUp: 'جارٍ الإنهاء',
      resumeWhenBackgroundDone: count =>
        count === 1 ? 'سيُستأنف عند انتهاء المهمة الخلفية' : `سيُستأنف عند انتهاء ${count} مهام خلفية`,
      thinking: 'يفكر...',
      thought: 'فكّر',
      thoughtBriefly: 'فكّر قليلاً',
      thoughtFor: duration => `فكّر لمدة ${duration}`,
      worked: 'عمل',
      workedFor: duration => `عمل لمدة ${duration}`,
      turnDuration: duration => `استغرقت هذه الجولة ${duration}`,
      reviewGroup: count => `${count} مراجعات للتحسين الذاتي`,
      today: time => `اليوم ${time}`,
      yesterday: time => `أمس ${time}`,
      copy: 'نسخ',
      refresh: 'تحديث',
      moreActions: 'إجراءات إضافية',
      branchNewChat: 'تفريع إلى محادثة جديدة',
      react: 'تفاعل',
      reply: 'رد',
      replyingTo: author => `الرد على ${author}`,
      replyTargetUser: 'أنت',
      replyTargetAgent: 'Hermes',
      cancelReply: 'إلغاء الرد',
      dismissError: 'تجاهل الخطأ',
      errorLayers: {
        auth: 'خطأ في المصادقة',
        billing: 'نفاد الرصيد',
        disk: 'القرص ممتلئ',
        endpoint: 'خطأ في نقطة النهاية المخصصة',
        gateway: 'تعذّر إرسال رسالتك',
        generic: 'فشلت الجولة',
        provider: 'خطأ من المزوّد',
        runtime: 'خطأ في بيئة التشغيل المحلية',
        streaming: 'خطأ في اتصال البث'
      },
      errorCodes: {
        compression_deferred: {
          title: 'يجب تلخيص هذه المحادثة أولًا',
          body: 'يختصر Hermes المحادثة الطويلة قبل أن يتمكن من الرد. لم يُفقد شيء. أرسل رسالتك مجددًا بعد قليل.',
          bodyNoRetry: 'ربما نُفّذت بعض الأدوات بالفعل. تحقّق من النتائج قبل المتابعة.'
        },
        auth: {
          title: provider => `رفض ${provider} مفتاح API الخاص بك`,
          body: () => 'المفتاح المحفوظ غير صالح أو أُلغي. حدّثه، ثم أرسل رسالتك مجددًا.'
        },
        auth_permanent: {
          title: provider => `رفض ${provider} مفتاح API الخاص بك`,
          body: () => 'المفتاح المحفوظ غير صالح أو أُلغي. حدّثه، ثم أرسل رسالتك مجددًا.'
        },
        billing: {
          title: provider => `نفد رصيدك في ${provider}`,
          body: provider => `أضف رصيدًا لمواصلة استخدام النماذج المدفوعة على ${provider}.`
        },
        rate_limit: {
          title: provider => `${provider} مشغول الآن`,
          body: provider => `بلغت حد الطلبات في ${provider}. انتظر قليلًا، ثم أعد المحاولة.`
        },
        upstream_rate_limit: {
          title: (_provider, model) => `${model || 'هذا النموذج'} مشغول الآن`,
          body: (provider, model) =>
            `${model || 'هذا النموذج'} مقيَّد بحد الطلبات لدى مصدر ${provider}، لا في حسابك. أعد المحاولة بعد قليل.`
        },
        overloaded: {
          title: provider => `${provider} مشغول الآن`,
          body: provider => `${provider} مثقل بالطلبات ولم يتمكن من معالجة هذا الطلب. أعد المحاولة بعد قليل.`
        },
        server_error: {
          title: provider => `${provider} يواجه مشكلة`,
          body: provider => `أعاد ${provider} خطأ في الخادم. أعد المحاولة بعد قليل.`
        },
        timeout: {
          title: provider => `تعذّر الوصول إلى ${provider}`,
          body: provider => `تعذّر على Hermes الوصول إلى ${provider}. تحقّق من اتصالك، ثم أعد المحاولة.`
        },
        no_reply: {
          title: 'لم يصل الرد',
          body: 'أنهى Hermes هذه الجولة، لكن لم يصل أي رد إلى هذه النافذة. أعد المحاولة لإرسالها مجددًا.'
        },
        upstream_blocked: {
          title: provider => `حظر ${provider} هذا الطلب`,
          body: provider =>
            `رفض جدار حماية أمام ${provider} الطلب قبل وصوله إلى النموذج. بدّل المزوّد، أو عيّن له User-Agent مخصصًا.`
        },
        ssl_cert_verification: {
          title: provider => `تعذّر التحقق من اتصال ${provider}`,
          body: provider =>
            `منع وكيل (proxy) أو مخزن شهادات قديم الاتصال الآمن بـ ${provider}. يوضح دليل الإعداد كيفية إصلاح ذلك.`
        },
        context_overflow: {
          title: 'هذه المحادثة طويلة جدًا',
          body: (_provider, model) => `لم تعد المحادثة تتسع في نافذة سياق ${model || 'النموذج'}. اضغطها للمتابعة.`
        },
        payload_too_large: {
          title: 'هذه الرسالة كبيرة جدًا',
          body: provider => `يتجاوز الطلب، بما فيه المرفقات، حد الحجم لدى ${provider}. اضغط المحادثة أو أزل المرفقات.`
        },
        model_not_found: {
          title: (_provider, model) => `${model || 'هذا النموذج'} غير متاح`,
          body: (provider, model) => `لا يوفّر ${provider} ${model || 'هذا النموذج'} في حسابك. اختر نموذجًا آخر.`
        },
        data_policy_denied: {
          title: 'تحتاج هذه المحادثة إلى نموذج لا يتدرّب على بياناتك',
          body: (provider, model) =>
            `تحتوي هذه المحادثة على نتيجة من تطبيق متصل. قد يتدرّب ${model || 'هذا النموذج'} لدى ${provider} على بياناتك، لذا لم يرسلها Hermes. اختر نموذجًا لا يفعل ذلك، أو ابدأ محادثة جديدة.`
        },
        provider_policy_blocked: {
          title: (provider, model) => `إعدادات ${provider} تحظر ${model || 'هذا النموذج'}`,
          body: provider =>
            `تستبعد إعدادات الخصوصية في ${provider} جميع نقاط الوصول لهذا النموذج. غيّرها على ${provider}، أو اختر نموذجًا آخر.`
        },
        content_policy_blocked: {
          title: provider => `رفض ${provider} هذه الرسالة`,
          body: provider => `رفضها مرشّح الأمان في ${provider}. عدّل الرسالة وأرسلها مجددًا.`
        },
        format_error: {
          title: provider => `رفض ${provider} هذا الطلب`,
          body: provider =>
            `لم يقبل ${provider} طريقة بناء هذه المحادثة. بدّل المزوّد، أو ابدأ محادثة جديدة إذا تكرر ذلك.`
        },
        truncated: {
          title: 'انقطع الرد قبل اكتماله',
          body: (_provider, model) =>
            `توقف ${model || 'النموذج'} قبل أن يُنهي ردّه. اختر «متابعة» ليكمل من حيث توقف.`
        },
        invalid_response: {
          title: 'تعذّرت قراءة الرد',
          body: provider => `أعاد ${provider} ردًا فارغًا أو تالفًا. أعد المحاولة بعد قليل.`
        },
        empty_response: {
          title: 'تعذّر الحصول على رد',
          body: provider => `لم يُعِد ${provider} أي شيء لهذه الرسالة. أعد المحاولة بعد قليل.`
        },
        loop_error: {
          title: 'تعذّر على Hermes إنهاء هذه الخطوة',
          body: 'حدث خطأ أثناء معالجة الرد. أعد المحاولة؛ وإذا تكرر ذلك، أرسل التشخيصات من التفاصيل.'
        },
        agent_init_failed: {
          title: 'تعذّر بدء هذه المحادثة',
          body: provider =>
            `تعذّر على Hermes الاتصال بـ ${provider} لهذه المحادثة. أعد المحاولة؛ وإذا استمر الفشل، تحقّق من المزوّد في الإعدادات.`
        },
        SESSION_NOT_OWNED: {
          title: 'المحادثة مفتوحة في مكان آخر',
          body: 'هذه المحادثة مفتوحة في نافذة Hermes أخرى أو في الطرفية. ابدأ محادثة جديدة هنا، أو أغلقها هناك أولًا.'
        },
        disk_full: {
          title: 'القرص ممتلئ',
          body: 'تعذّر على Hermes حفظ هذه المحادثة. حرّر بعض المساحة، ثم أعد المحاولة.'
        },
        free_tier_disabled: {
          title: 'سجّل الدخول لمتابعة المحادثة',
          body: 'سجّل الدخول بحساب Nous لمتابعة المحادثة، فهو مجاني.'
        },
        free_tier_rate_limited: {
          title: 'نفدت الحصة المجانية',
          body: 'سجّل الدخول أو أنشئ حسابًا في Nous Portal للمتابعة، أو اربط مزوّدًا آخر.'
        },
        free_tier_at_capacity: {
          title: 'الفئة المجانية مزدحمة',
          body: 'سجّل الدخول لتتجاوز الانتظار، فهو مجاني، أو حاول مجددًا بعد قليل.'
        },
        free_tier_model_not_free: {
          title: 'هذا النموذج يتطلب تسجيل الدخول',
          body: 'يستخدم Hermes النموذج المجاني حاليًا. سجّل الدخول بحساب Nous للوصول إلى نماذج أكثر، فهو مجاني.'
        },
        free_tier_route: {
          title: 'تعذّر الوصول إلى النموذج المجاني',
          body: 'سجّل الدخول بحساب Nous، فهو مجاني، أو تحقّق من إعداد NOUS_INFERENCE_BASE_URL.'
        },
        free_tier_outage: {
          title: 'النموذج المجاني يواجه مشكلة',
          body: 'حاول إرسال رسالتك مجددًا بعد دقيقة.'
        },
        free_tier_refused: {
          title: 'سجّل الدخول لمتابعة المحادثة',
          body: 'تسجيل الدخول بحساب Nous مجاني.'
        },
        cron_session_read_only: {
          title: 'هذه المحادثة تابعة لمهمة مجدولة',
          body: 'إنها تشغّل تلك المهمة فقط، لذا لم تُنفَّذ رسالتك. ابدأ محادثة جديدة لإرسالها.'
        },
        session_read_only: {
          title: 'هذه المحادثة للقراءة فقط',
          body: 'إنها سجلّ محفوظ يستطيع Hermes عرضه لكن لا يستطيع متابعته، لذا لم تُنفَّذ رسالتك. ابدأ محادثة جديدة لإرسالها.'
        },
        usage_window: {
          title: 'نفد الاستخدام المضمّن',
          body: 'نفد الاستخدام المضمّن في خطتك حتى إعادة التعيين. أضف رصيدًا عبر /billing topup للمتابعة.'
        },
        workspace_unavailable: {
          title: 'مجلد هذه المحادثة غير موجود',
          body: 'نُقل المجلد الذي تعمل فيه هذه المحادثة أو حُذف، لذا لم تُنفَّذ رسالتك. أعد إنشاء المجلد، أو استخدم «Move to project» لتعيين مجلد آخر للمحادثة، ثم أعد المحاولة.'
        },
        launch_credentials_unavailable: {
          title: 'تغيّر مفتاح API لهذه المحادثة',
          body: 'بدأت هذه المحادثة بمفتاح API تم تغييره أو حذفه منذ ذلك الحين، لذا لم تُرسل رسالتك. المحادثة المفتوحة لا تنتقل أبدًا إلى مفتاح مختلف من تلقاء نفسها. استخدم «بدء جلسة جديدة» لاستخدام مفتاحك الحالي.'
        },
        local_model_not_found: {
          title: (_provider, model) => `لم يُعثر على ${model || 'هذا النموذج المحلي'} على هذا الكمبيوتر`,
          body: 'ربما حُذف أو كُتب اسمه خطأ. لم تُرسل رسالتك إلى أي نموذج. اختر نموذجًا آخر.'
        },
        local_pick_pending: {
          title: 'لم يكتمل التبديل إلى النموذج المحلي',
          body: 'لم تُرسل رسالتك إلى أي نموذج. أعد المحاولة لإكمال التبديل وأكّده إن طُلب منك ذلك، أو اختر نموذجًا آخر.'
        },
        local_runtime_unavailable: {
          title: 'تعذّر الوصول إلى خادم النماذج المحلي',
          body: 'خادم النماذج المحلي لا يعمل بعد: ربما لا يزال قيد التشغيل. أعد المحاولة بعد لحظة، أو انتقل إلى نموذج آخر.',
          bodyNoRetry:
            'ثبّت بيئة التشغيل إن كانت مفقودة أو شغّل الخادم المحلي من تطبيق Hermes لسطح المكتب. يمكنك أيضًا تنفيذ `hermes model` في الطرفية أو اختيار نموذج آخر.'
        }
      },
      errorAuthKinds: {
        api_key: {
          title: provider => `رفض ${provider} مفتاح API الخاص بك`,
          body: () => 'المفتاح المحفوظ غير صالح أو أُلغي. حدّثه، ثم أرسل رسالتك مجددًا.'
        },
        oauth: {
          title: provider => `سجّل الدخول إلى ${provider} مجددًا`
        }
      },
      errorDetails: 'عرض تفاصيل الخطأ',
      errorHideDetails: 'إخفاء تفاصيل الخطأ',
      errorDetailsCopy: 'نسخ التفاصيل',
      errorCopyRaw: 'نسخ الخطأ',
      errorContinue: 'متابعة',
      errorOpenProviderSettings: provider => `فتح إعدادات ${provider}`,
      errorOpenSetupGuide: 'فتح دليل الإعداد',
      errorSetupGuideLink: 'دليل الإعداد',
      errorOpenModelSettings: 'فتح إعدادات النموذج',
      errorStartNewChatLink: 'بدء محادثة جديدة',
      errorChooseModelLink: 'اختيار نموذج آخر',
      errorRetryAtResetShort: time => `إعادة المحاولة عند ${time}`,
      errorRateLimitResetBody: (provider, time) => `بلغت حد الطلبات في ${provider}. يُعاد ضبطه عند ${time}.`,
      errorRateLimitQuotaTitle: provider => `بلغت حد الاستخدام في ${provider}`,
      errorRateLimitQuotaResetBody: provider =>
        `أُعيد ضبط حد الاستخدام في ${provider}. أعد المحاولة لإرساله مجددًا.`,
      errorResolvedNote: title => `${title} · تم الحل، وصل رد لاحق.`,
      errorRetry: 'إعادة المحاولة',
      errorSwitchToModel: (model, note) => (note ? `التبديل إلى ${model} (${note})` : `التبديل إلى ${model}`),
      errorSwitchModelFailed: 'تعذر تبديل النموذج',
      errorUseCredits: 'تفعيل الاستمرار بالرصيد',
      errorUseCreditsFailed: 'تعذر تفعيل الاستمرار بالرصيد',
      errorAddCredits: 'إضافة رصيد',
      errorOpenBillingSettings: 'فتح إعدادات الفوترة',
      errorRetryScheduled: (time, wait) => `ستتم إعادة المحاولة عند ${time} — بعد ${wait}`,
      errorRetryScheduledCancel: 'إلغاء',
      errorStartNewSession: 'بدء جلسة جديدة',
      errorSwitchProvider: 'تبديل المزوّد',
      errorUpgradePlan: 'ترقية الخطة',
      errorChooseCompressionModel: 'اختيار نموذج الضغط',
      errorDataPolicyFreeModel: {
        title: 'لا يمكن للنماذج المجانية قراءة هذه المحادثة',
        body: 'تحتوي هذه المحادثة على نتيجة من تطبيق متصل، وقد تتدرّب النماذج المجانية على بياناتك. قم بترقية الخطة لاستخدام نموذج لا يفعل ذلك، أو ابدأ محادثة جديدة دون تلك النتيجة.'
      },
      errorProviderMissing: {
        title: 'لم يُربط أي مزوّد ذكاء اصطناعي بعد',
        body: 'اربط مزوّدًا، ثم أرسل رسالتك مجددًا.',
        action: 'ربط مزوّد'
      },
      errorConnectProvider: 'استخدام مزوّد آخر',
      errorSignInAgain: provider => `تسجيل الدخول إلى ${provider} مجدداً`,
      errorOauthExpired: provider =>
        `انتهت صلاحية تسجيل دخولك إلى ${provider} أو أُلغي. سجّل الدخول مجدداً لمتابعة المحادثة.`,
      errorOpenLogs: 'فتح السجلات',
      errorOpenLogsFailed: 'تعذّر فتح مجلد السجلات',
      errorOpenDesktopLogs: 'فتح سجلات سطح المكتب',
      errorSendDiagnostics: 'إرسال التشخيصات',
      filesChanged: count => `${count} ملفات تم تغييرها`,
      reviewChanges: 'مراجعة',
      readAloudFailed: 'فشلت القراءة بصوت عال',
      saidAloud: 'قيل بصوت عال',
      youSaid: 'قلت:',
      preparingAudio: 'جار تجهيز الصوت',
      stopReading: 'إيقاف القراءة',
      readAloud: 'قراءة بصوت عال',
      copyFullResponse: 'نسخ الرد الكامل',
      readAloudFullResponseHint: 'انقر مع الضغط على Shift: قراءة الرد الكامل بصوت عال',
      contentRefusedNotice: 'رفض فلتر الأمان في النموذج هذه الرسالة — جرّب طلبًا مختلفًا.',
      failedTurnRetry: {
        before: 'لم تتم معالجة طلبك. ',
        action: 'أرسله مرة أخرى',
        after: ' إذا كنت لا تزال تريدني أن أنفذه.'
      },
      editMessage: 'تحرير الرسالة',
      pinPrompts: 'تثبيت الرسائل',
      unpinPrompts: 'إلغاء تثبيت الرسائل',
      scrollToBottom: 'التمرير إلى الأسفل',
      stop: 'إيقاف',
      restorePrevious: 'استعادة السابق',
      restoreCheckpoint: 'استعادة النقطة',
      restoreFromHere: 'استعادة نقطة التحقق — إعادة التشغيل من هذا الموجّه',
      restoreTitle: 'الاستعادة إلى نقطة التحقق هذه؟',
      restoreBody: 'يُزال كل ما يلي هذا الموجّه من المحادثة، ويُعاد تشغيل الموجّه من هنا.',
      restoreConfirm: 'استعادة وإعادة تشغيل',
      restoreNext: 'استعادة التالي',
      goForward: 'تقدم',
      sendEdited: 'إرسال التعديل',
      attachingFile: 'جار إرفاق الملف'
    },
    approval: {
      gatewayDisconnected: 'البوابة غير متصلة',
      sendFailed: 'فشل الإرسال',
      alreadyAnswered: 'سبق الرد على هذا الطلب. لم يتم تأكيد اختيارك.',
      permanentUnconfirmed: 'سبق الرد على هذا الطلب. لم يتم تأكيد منح الوصول الدائم.',
      timedOutSystemLine:
        'انتهت مهلة الموافقة — لم يُنفَّذ الأمر. اطلب من Hermes المحاولة مرة أخرى، أو ارفع الحد من الإعدادات ← الأمان ← مهلة الموافقة.',
      run: 'تشغيل',
      command: 'الأمر',
      moreOptions: 'خيارات إضافية',
      allowSession: 'السماح لهذه الجلسة',
      alwaysAllowMenu: 'السماح دائما',
      jumpToApproval: 'الموافقة مطلوبة',
      reject: 'رفض',
      alwaysTitle: 'السماح دائما',
      alwaysDescription: pattern => `السماح دائما بالأوامر المطابقة لـ ${pattern}`,
      alwaysAllow: 'السماح دائما',
      deny: 'رفض',
      allow: 'السماح',
      allowHint: 'حتى إيقاف بيئة العزل',
      denyReason: 'سبب الرفض',
      denyReasonPlaceholder: 'أخبر Hermes بالسبب (اختياري)',
      access: {
        title: 'الوصول إلى المجلد',
        readOnly: 'قراءة فقط',
        readWrite: 'قراءة وكتابة',
        timedOut: folder =>
          `انتهت مهلة الطلب — لم يُمنح الوصول إلى المجلد ${folder}. اطلب من Hermes المحاولة مرة أخرى.`,
        alwaysTitle: 'السماح دائمًا بهذا المجلد؟',
        alwaysDescription:
          'تتم إضافة المجلد إلى بيئة العزل لهذا الملف الشخصي. لن يسأل Hermes عنه مرة أخرى في أي محادثة.'
      },
      network: {
        title: 'الوصول إلى موقع',
        timedOut: site => `انتهت مهلة الطلب — لم يُمنح الوصول إلى ${site}. اطلب من Hermes المحاولة مرة أخرى.`,
        alwaysTitle: 'السماح دائمًا بهذا الموقع؟',
        alwaysDescription:
          'تتم إضافة الموقع إلى المواقع المسموح بها لهذا الملف الشخصي. لن يسأل Hermes عنه مرة أخرى في أي محادثة.'
      },
      spoken: {
        asksCommand: who => `${who} يطلب تشغيل أمر`,
        asksAccess: who => `${who} يطلب الوصول إلى مجلد`,
        asksNetwork: who => `${who} يطلب الوصول إلى موقع`,
        position: (index, total) => `${index} من ${total}`,
        needed: card => `الموافقة مطلوبة: ${card}`,
        runLasts: run => `«${run}» يسمح بذلك هذه المرة فقط.`,
        allowLasts: (allow, until) => `«${allow}»: ${until}.`,
        approvedOnce: target => `تمت الموافقة مرة واحدة: ${target}`,
        allowed: target => `تم السماح: ${target}`,
        allowedSession: target => `تم السماح لهذه الجلسة: ${target}`,
        alwaysAllowed: target => `مسموح دائمًا: ${target}`,
        rejected: target => `تم الرفض: ${target}`,
        denied: target => `تم الرفض: ${target}`
      },
      device: {
        badge: 'حاسوبك',
        badgeHint: 'تم التشغيل على حاسوبك، وليس على جهاز الوكيل.',
        askTitle: (agent, machine) => `السماح لـ ${agent} على ${machine} باستخدام هذا الحاسوب؟`,
        askBody:
          'سيتمكن من تشغيل الأوامر وتعديل الملفات واستخدام التطبيقات هنا، عبر موافقات الأوامر المعتادة. «عدم السماح» يوقف ذلك لهذا الوكيل؛ ويمكنك إعادة تشغيله من صفحته.',
        askBodyUnsaved:
          'سيتمكن من تشغيل الأوامر وتعديل الملفات واستخدام التطبيقات هنا، عبر موافقات الأوامر المعتادة. لن يُحفظ ردك: «السماح» يسري على هذه المحادثة، و«عدم السماح» على هذا الطلب فقط.',
        allow: 'السماح',
        deny: 'عدم السماح',
        askFailed: 'تعذّر حفظ إجابتك'
      },
      fileEdit: {
        title: 'السماح بهذا التغيير في الملف؟',
        partial: 'هذا التغيير أطول من أن يُعرض كاملًا: تم حذف الجزء الأوسط.'
      },
      spend: {
        title: 'بدء هذا الفيديو المدفوع؟',
        timedOutSystemLine:
          'انتهت مهلة الموافقة — لم يبدأ الفيديو ولم يُخصم أي مبلغ. اطلب من Hermes المحاولة مرة أخرى إن كنت لا تزال تريده.'
      },
      schedule: {
        title: 'جدولة هذه المهمة؟',
        allowSession: 'السماح لهذه المحادثة',
        alwaysAllowMenu: 'السماح دائمًا بالمهام الجديدة…',
        alwaysTitle: 'السماح دائمًا بالمهام المجدولة الجديدة؟',
        alwaysDescription:
          'سينشئ Hermes مهام مجدولة دون أن يسأل أولًا. يمكنك إعادة تفعيل السؤال بإزالة cron_create من command_allowlist في config.yaml.',
        timedOutSystemLine:
          'انتهت مهلة الموافقة — لم تُنشأ المهمة. اطلب من Hermes المحاولة مرة أخرى، أو ارفع الحد من الإعدادات ← الأمان ← مهلة الموافقة.',
        editTitle: 'تعديل هذه المهمة؟',
        editTimedOutSystemLine:
          'انتهت مهلة الموافقة — لم تُعدَّل المهمة. اطلب من Hermes المحاولة مرة أخرى، أو ارفع الحد من الإعدادات ← الأمان ← مهلة الموافقة.',
        batchTitle: 'جدولة هذه المهام؟',
        batchSelected: (kept: number, total: number) => `تم اختيار ${kept} من ${total}`,
        batchNone: 'اختر مهمة واحدة على الأقل للسماح',
        savedJob: (name: string) => `تم حفظ «${name}»`,
        undo: 'تراجع',
        undone: 'تمت الإزالة',
        undoFailed: 'تعذّرت الإزالة'
      },
      runsOn: {
        device: 'يعمل على حاسوبك',
        deviceHint: 'عبر هذا التطبيق، خارج جهاز الوكيل أو بيئته المعزولة. وافق فقط على ما تريد تنفيذه على هذا الحاسوب.',
        ssh: 'يعمل على مضيف SSH الخاص بالوكيل',
        docker: 'يعمل في حاوية Docker الخاصة بالوكيل',
        sandbox: 'يعمل في البيئة السحابية المعزولة للوكيل',
        other: name => `يعمل في بيئة ${name} الخاصة بالوكيل`,
        agentHint: 'قد تتأثر الملفات المثبّتة.'
      },
      boundary: {
        hostLabel: 'أين',
        toolHost: 'مضيف أدوات الوكيل',
        device: 'حاسوبك',
        availabilityLabel: 'التوفر',
        availability: { verified: 'تم التحقق الآن', configured: 'مُعدّ، لم يُفحص بعد', unavailable: 'غير متاح', unknown: 'غير معروف' },
        unavailableNotice: 'غير متاح الآن. لن يُنفَّذ هذا الأمر، ولن ينفّذه Hermes في مكان آخر بدلًا من ذلك.',
        filesLabel: 'الملفات',
        files: { host: 'ذلك الجهاز بالكامل', device: 'حاسوبك بالكامل', unknown: 'غير مُبلَّغ عنه' },
        filesNone: 'لا مجلدات مركّبة',
        filesMore: count => `+${count} أخرى`,
        hostAccess: 'الوصول إلى المضيف مفعّل',
        networkLabel: 'الشبكة',
        network: { unrestricted: 'بلا قيود صندوق رمل', on: 'مفعّلة', off: 'معطّلة', unknown: 'غير مُبلَّغ عنه' },
        source: { verified: 'تم التحقق', configured: 'مُعدّ', unknown: 'غير معروف' }
      }
    },
    clarify: {
      notReady: 'غير جاهز',
      gatewayDisconnected: 'البوابة غير متصلة',
      sendFailed: 'فشل الإرسال',
      alreadyClosed: 'كان هذا السؤال قد أُغلق بالفعل، وربما لم يستخدم Hermes إجابتك. أرسلها كرسالة إذا كانت لا تزال مهمة.',
      loadingQuestion: 'جار تحميل السؤال...',
      other: 'غير ذلك',
      placeholder: 'اكتب إجابتك...',
      skip: 'تخطي',
      confirmAndContinueLabel: 'تأكيد ومتابعة',
      singleSelectHint: 'اختر واحدا',
      multiSelectHint: 'حدد كل ما ينطبق',
      oneQuestion: 'سؤال واحد',
      questionProgress: (answered, total) => `تمت الإجابة على ${answered} من ${total}`
    },
    themePicker: arThemePicker,
    tool: {
      copyCode: 'نسخ الكود',
      renderingImage: 'جار عرض الصورة...',
      copyOutput: 'نسخ الإخراج',
      copyCommand: 'نسخ الأمر',
      copyContent: 'نسخ المحتوى',
      copyUrl: 'نسخ الرابط',
      copyResults: 'نسخ النتائج',
      copyQuery: 'نسخ الاستعلام',
      copyFile: 'نسخ الملف',
      copyPath: 'نسخ المسار',
      failedCalls: (count: number) => `عدد استدعاءات الأدوات الفاشلة: ${count}`,
      notRecordedCalls: (count: number) => `عدد استدعاءات الأدوات الإضافية غير المسجلة: ${count}`,
      drafting: {
        browser: 'جارٍ تحضير إجراء المتصفح…',
        command: 'جارٍ كتابة الأمر…',
        delegate: 'جارٍ تحضير المهمة…',
        edit: 'جارٍ تحضير التعديل…',
        lookup: 'جارٍ تحضير الاطلاع على الملفات…',
        other: 'جارٍ تحضير استدعاء الأداة…',
        page: 'جارٍ التحضير لفتح الصفحة…',
        search: 'جارٍ تحضير البحث…'
      },
      skillActivity: {
        loading: 'جارٍ تحميل المهارة',
        loaded: 'تم تحميل المهارة',
        loadFailed: 'تعذر تحميل المهارة',
        readingResource: 'جارٍ قراءة مورد المهارة',
        readResource: 'تمت قراءة مورد المهارة',
        resourceFailed: 'تعذرت قراءة مورد المهارة',
        listing: 'جارٍ عرض المهارات',
        listed: 'تم عرض المهارات',
        listFailed: 'تعذر عرض المهارات',
        unavailable: 'نتيجة المهارة غير متاحة'
      },
      outputAlt: 'إخراج الأداة',
      rawResponse: 'الرد الخام',
      copyActivity: 'نسخ النشاط',
      recoveredOne: 'تم الاسترداد',
      recoveredMany: count => `تم استرداد ${count}`,
      failedOne: 'فشل',
      failedMany: count => `فشل ${count}`,
      statusRunning: 'يعمل',
      delegateDone: (done, total) => `اكتمل ${done} من ${total}`,
      delegateRunning: count => `قيد التشغيل: ${count}`,
      delegateWaiting: count => `في الانتظار: ${count}`,
      delegateCancelled: count => `ملغاة: ${count}`,
      statusError: 'خطأ',
      statusRecovered: 'تم الاسترداد',
      statusDone: 'تم',
      resultUnavailable: 'النتيجة غير متاحة',
      resultInterrupted: 'تمت المقاطعة',
      connectorOutcome: {
        unknown: 'النتيجة غير معروفة',
        unknownDetail: 'لم يصل أي رد، لذا ربما حدث هذا بالفعل في التطبيق. إذا كان يغيّر شيئًا هناك، فتحقّق من ذلك قبل المحاولة مرة أخرى.'
      },
      memoryWriteNoted: 'تم تسجيل كتابة الذاكرة',
      previewSummary: size => `عرض المعاينة (${size} إجمالاً)`,
      previewSummaryUnknown: 'عرض المعاينة',
      showAllOutput: 'عرض الكل',
      loadingFullOutput: 'جارٍ التحميل…',
      loadFullOutputFailed: 'تعذر تحميل المخرجات الكاملة',
      retryLoadFullOutput: 'إعادة المحاولة',
      inputLabel: 'الإدخال',
      outputLabel: 'الإخراج',
      noOutput: 'لا توجد مخرجات.',
      copyInput: 'نسخ الإدخال',
      inputTruncated: (shown, total) => `… (يتم عرض ${shown} من ${total} حرفًا — استخدم «نسخ الإدخال» للقيمة الكاملة)`,
      usingIntegration: service => `جارٍ استخدام ${service}`,
      usedIntegration: service => `تم استخدام ${service}`,
      usedIntegrationsTwo: (first, second) => `تم استخدام ${first} و${second}`,
      usedIntegrationsMore: (first, second, extra) => `تم استخدام ${first} و${second} و${extra} غيرها`,
      nativeTitles: {
        delegate_task: { done: 'تم تفويض مهمة', pending: 'جارٍ تفويض مهمة' },
        desktop_project: { done: 'تم تحديث مساحة العمل', pending: 'جارٍ تحديث مساحة العمل' },
        kanban_attach: { done: 'تم إرفاق ملف بمهمة', pending: 'جارٍ إرفاق ملف بمهمة' },
        kanban_attach_url: { done: 'تم إرفاق رابط بمهمة', pending: 'جارٍ إرفاق رابط بمهمة' },
        kanban_attachments: { done: 'تم التحقق من مرفقات المهمة', pending: 'جارٍ التحقق من مرفقات المهمة' },
        kanban_block: { done: 'تم حظر مهمة', pending: 'جارٍ حظر مهمة' },
        kanban_comment: { done: 'تم التعليق على مهمة', pending: 'جارٍ التعليق على مهمة' },
        kanban_complete: { done: 'تم إكمال مهمة', pending: 'جارٍ إكمال مهمة' },
        kanban_create: { done: 'تم إنشاء مهمة', pending: 'جارٍ إنشاء مهمة' },
        kanban_heartbeat: { done: 'تم تحديث تقدم المهمة', pending: 'جارٍ تحديث تقدم المهمة' },
        kanban_link: { done: 'تم ربط المهام', pending: 'جارٍ ربط المهام' },
        kanban_list: { done: 'تم التحقق من المهام', pending: 'جارٍ التحقق من المهام' },
        kanban_request_changes: { done: 'تم طلب تعديلات على المهمة', pending: 'جارٍ طلب تعديلات على المهمة' },
        kanban_request_review: { done: 'تم طلب مراجعة المهمة', pending: 'جارٍ طلب مراجعة المهمة' },
        kanban_schedule: { done: 'تمت جدولة مهمة', pending: 'جارٍ جدولة مهمة' },
        kanban_show: { done: 'تم فتح مهمة', pending: 'جارٍ فتح مهمة' },
        kanban_unblock: { done: 'تم إلغاء حظر مهمة', pending: 'جارٍ إلغاء حظر مهمة' },
        manage_connections: { done: 'تم التحقق من الاتصالات', pending: 'جارٍ التحقق من الاتصالات' },
        session_search: { done: 'تم البحث في المحادثات السابقة', pending: 'جارٍ البحث في المحادثات السابقة' },
        skill_manage: { done: 'تم تحديث مهارة', pending: 'جارٍ تحديث مهارة' },
        skill_view: { done: 'تم تحميل مهارة', pending: 'جارٍ تحميل مهارة' },
        skills_list: { done: 'تم التحقق من المهارات', pending: 'جارٍ التحقق من المهارات' },
        text_to_speech: { done: 'تم إنشاء الصوت', pending: 'جارٍ إنشاء الصوت' }
      },
      actions: {
        read: 'قراءة',
        reading: 'جار القراءة',
        opened: 'تم الفتح',
        opening: 'جار الفتح',
        searched: 'تم البحث',
        searching: 'جار البحث',
        ran: 'تم التشغيل',
        running: 'جار التشغيل',
        ranCode: 'تم تشغيل الكود',
        runningCode: 'جار البرمجة',
        blocked: 'تم الحظر'
      },
      prefixes: {
        browser: 'المتصفح',
        web: 'الويب'
      },
      titleTemplates: {
        actionCommand: (action, command) => `${action} ${command}`,
        actionQuoted: (action, value) => `${action} “${value}”`,
        actionTarget: (action, target) => `${action} ${target}`,
        prefixedDone: (prefix, action) => `${prefix} ${action}`,
        runningPrefixedTool: (prefix, action) => `جار تشغيل ${prefix.toLowerCase()} ${action.toLowerCase()}`,
        runningTool: action => `جار تشغيل ${action.toLowerCase()}`
      },
      cronRow: {
        savedNotScheduled: 'تم الحفظ لكن لم تتم الجدولة',
        running: 'جارٍ جدولة مهمة',
        leftOut: name => `مستبعدة: "${name}"`,
        leftOutUnnamed: 'مهمة مستبعدة',
        proposed: name => `مقترحة: "${name}"`,
        proposedUnnamed: 'مهمة مقترحة',
        done: {
          create: name => `تمت جدولة "${name}"`,
          update: name => `تم تحديث "${name}"`,
          remove: name => `تمت إزالة "${name}"`,
          pause: name => `تم إيقاف "${name}" مؤقتًا`,
          resume: name => `تم استئناف "${name}"`
        },
        unnamed: {
          create: 'تمت جدولة مهمة',
          update: 'تم تحديث مهمة',
          remove: 'تمت إزالة مهمة',
          pause: 'تم إيقاف مهمة مؤقتًا',
          resume: 'تم استئناف مهمة'
        }
      },
      titles: {
        browser_click: {
          done: 'تم النقر على عنصر الصفحة',
          pending: 'جار النقر على عنصر الصفحة',
          pendingAction: 'جار النقر'
        },
        browser_fill: {
          done: 'تم ملء حقل النموذج',
          pending: 'جار ملء حقل النموذج',
          pendingAction: 'جار الملء'
        },
        browser_navigate: {
          done: 'تم فتح الصفحة',
          pending: 'جار فتح الصفحة',
          pendingAction: 'جار الفتح'
        },
        browser_snapshot: {
          done: 'تم التقاط لقطة الصفحة',
          pending: 'جار التقاط لقطة الصفحة',
          pendingAction: 'جار الالتقاط'
        },
        browser_take_screenshot: {
          done: 'تم التقاط لقطة الشاشة',
          pending: 'جار التقاط لقطة الشاشة',
          pendingAction: 'جار الالتقاط'
        },
        browser_type: {
          done: 'تمت الكتابة على الصفحة',
          pending: 'جار الكتابة على الصفحة',
          pendingAction: 'جار الكتابة'
        },
        clarify: {
          done: 'تم طرح سؤال',
          pending: 'جار طرح سؤال',
          pendingAction: 'جار السؤال'
        },
        cronjob: {
          done: 'مهمة مجدولة',
          pending: 'جار جدولة المهمة',
          pendingAction: 'جار الجدولة'
        },
        edit_file: {
          done: 'تم تحرير الملف',
          pending: 'جار تحرير الملف',
          pendingAction: 'جار التحرير'
        },
        execute_code: {
          done: 'تم تشغيل الكود',
          pending: 'جار البرمجة',
          pendingAction: 'جار البرمجة'
        },
        image_generate: {
          done: 'تم إنشاء الصورة',
          failed: 'تعذّر إنشاء الصورة',
          pending: 'جار إنشاء الصورة',
          pendingAction: 'جار الإنشاء'
        },
        list_files: {
          done: 'تم سرد الملفات',
          pending: 'جار سرد الملفات',
          pendingAction: 'جار السرد'
        },
        memory: {
          done: 'تم الحفظ في الذاكرة',
          pending: 'جار الحفظ في الذاكرة',
          pendingAction: 'جار الحفظ'
        },
        patch: {
          done: 'تم تصحيح الملف',
          pending: 'جار تصحيح الملف',
          pendingAction: 'جار التصحيح'
        },
        read_file: {
          done: 'تمت قراءة الملف',
          pending: 'جار قراءة الملف',
          pendingAction: 'جار القراءة'
        },
        search_files: {
          done: 'تم البحث في الملفات',
          pending: 'جار البحث في الملفات',
          pendingAction: 'جار البحث'
        },
        session_search_recall: {
          done: 'تم البحث في سجل الجلسة',
          pending: 'جار البحث في سجل الجلسة',
          pendingAction: 'جار البحث'
        },
        terminal: {
          done: 'تم تشغيل الأمر',
          pending: 'جار تشغيل الأمر',
          pendingAction: 'جار التشغيل'
        },
        todo: {
          done: 'تم تحديث المهام',
          pending: 'جار تحديث المهام',
          pendingAction: 'جار التحديث'
        },
        vision_analyze: {
          done: 'تم تحليل الصورة',
          pending: 'جار تحليل الصورة',
          pendingAction: 'جار التحليل'
        },
        web_extract: {
          done: 'تمت قراءة صفحة الويب',
          pending: 'جار قراءة صفحة الويب',
          pendingAction: 'جار القراءة'
        },
        web_search: {
          done: 'تم البحث في الويب',
          pending: 'جار البحث في الويب',
          pendingAction: 'جار البحث'
        },
        write_file: {
          done: 'تم تحرير الملف',
          pending: 'جار تحرير الملف',
          pendingAction: 'جار التحرير'
        }
      }
    }
  }
} satisfies Pick<TranslationOverrides, 'assistant'>
