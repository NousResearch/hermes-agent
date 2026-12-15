import type { MeetCopy } from './types_meet'

export const arMeet = {
  menuItem: 'ملاحظات الاجتماع…',
  title: 'ملاحظات الاجتماع',
  description:
    'ملاحظات بلا روبوت لمحادثة داخل الغرفة. لا يُلتقط أو يُثبَّت أو يُرسل أي شيء قبل أن تبدأ، ولا تُرسل الملاحظات تلقائيًا أبدًا.',
  modesHeading: 'طرق تدوين الملاحظات',
  modes: {
    typedNotes: 'ملاحظات مكتوبة',
    localMic: 'تسجيل الميكروفون، يُحفظ في ذاكرة هذا الجهاز',
    localCall: 'صوت المكالمات عبر الإنترنت',
    cloudTranscription: 'التفريغ السحابي',
    joiningBot: 'روبوت الاجتماعات'
  },
  destination: {
    thisDevice: 'تبقى على هذا الجهاز',
    externalService: 'تُرسل إلى خدمة خارجية',
    meetingParticipants: 'ينضم إلى الاجتماع كمشارك ظاهر'
  },
  permission: {
    microphone: 'الميكروفون',
    systemAudio: 'صوت النظام',
    meetingAdmission: 'السماح بدخول الاجتماع',
    externalAccount: 'حساب خارجي'
  },
  permissionsNone: 'لا تحتاج أي أذونات',
  providerLabel: (name: string) => `يستخدم ${name}`,
  reason: {
    noLocalRecorder: 'متوقف: لا يملك Hermes بعد مسجّل اجتماعات على الجهاز',
    noCallCapturePlugin: 'متوقف: لا توجد إضافة مثبتة تلتقط صوت المكالمات',
    callCaptureInPlugin: (name: string) => `ابدأه من ${name}`,
    cloudOffByDefault: 'متوقف: لا يبدأ التفريغ السحابي من هنا أبدًا',
    botOffByDefault: 'متوقف: لا ينضم أي روبوت إلى اجتماعاتك من هنا'
  },
  settingHeading: 'أين الجميع؟',
  settingInRoom: 'الجميع هنا في الغرفة',
  settingRemote: 'شخص ما ينضم عن بُعد',
  settingUnsure: 'غير متأكد',
  consentLabel: 'وافق جميع الحاضرين على تدوين الملاحظات',
  recordingConsentLabel: 'وافق جميع الحاضرين على التسجيل الصوتي وتدوين الملاحظات',
  refusal: {
    notInRoom: 'تبدأ هنا الملاحظات الحضورية فقط. لا يبدأ شيء في الحالات البعيدة أو غير الواضحة.',
    noConsent: 'أكّد موافقة الجميع قبل البدء.',
    modeUnavailable: 'طريقة تدوين الملاحظات هذه غير متاحة.',
    ownerChanged: 'تغيّر الملف الشخصي منذ تأكيدك. أكّد مجددًا.',
    providerChanged: 'تغيّر مزوّد التفريغ منذ تأكيدك. أكّد مجددًا.',
    audioNotReady: 'أكمل فحص الصوت قبل التسجيل.'
  },
  testMic: 'اختبار الميكروفون',
  micWorksRecordingOff: (reason: string) => `الميكروفون يعمل. يبقى التسجيل متوقفًا — ${reason}`,
  start: 'بدء الملاحظات',
  notesHeading: 'الملاحظات',
  notesPlaceholder: 'اكتب ملاحظاتك هنا. تبقى على هذا الجهاز.',
  notesUnsent: 'لا تُرسل إلى أي مكان. انسخها عندما تكون جاهزًا.',
  copyNotes: 'نسخ الملاحظات',
  discardNotes: 'تجاهل الملاحظات',
  ownerLocked: (owner: string) => `هذه الملاحظات تخص الملف الشخصي ${owner}. عُد إليه لرؤيتها.`,
  routeMismatch: (agent: string) =>
    `هذه المحادثة تخص الملف الشخصي ${agent}، وهو ليس الملف النشط في هذه النافذة. تبقى ملاحظات الاجتماع معطلة هنا: افتحها من محادثة للملف النشط، أو بدّل إلى ${agent} أولًا.`,
  startRecording: 'بدء التسجيل والملاحظات',
  recording: {
    heading: 'تسجيل الميكروفون',
    destination: 'الوجهة: ذاكرة هذا الجهاز فقط. لا تفريغ ولا رفع ولا إرسال إلى أي نموذج.',
    state: {
      starting: 'جارٍ البدء…',
      recording: 'جارٍ التسجيل',
      paused: 'متوقف مؤقتًا',
      stopped: 'متوقف',
      failed: 'فشل'
    },
    pause: 'إيقاف مؤقت',
    resume: 'استئناف',
    stop: 'إيقاف',
    discard: 'تجاهل التسجيل',
    playback: 'تشغيل التسجيل',
    receipt: (duration: string, size: string) => `تم تسجيل ${duration} من صوت الميكروفون (${size})، محفوظ في ذاكرة هذا الجهاز. دون تفريغ. عمليات الرفع المعلقة: 0.`,
    stopCause: {
      user: 'أوقفته أنت.',
      hidden: 'توقف لأن النافذة أُخفيت.',
      sleep: 'توقف لأن الحاسوب دخل في السكون أو قُفل.',
      ownerChanged: 'توقف لأن الوكيل أو البوابة تغيّر.',
      disconnected: 'توقف لأن البوابة انقطعت.',
      deviceEnded: 'توقف لأن الميكروفون فُصل.',
      limit: 'توقف عند حد الحجم أو المدة في الذاكرة.',
      silence: 'توقف بعد صمت طويل.',
      failed: 'فشل التسجيل. لم يُحفظ شيء.'
    },
    dismissWarning: 'إغلاق ملاحظات الاجتماع يتجاهل هذا التسجيل. لا يُحفظ شيء.',
    discardedNotice: 'تم تجاهل التسجيل عند إغلاق ملاحظات الاجتماع. لم يُحفظ أو يُرسل شيء.',
    ownerLocked: (profile: string) => `هذا التسجيل يخص الملف الشخصي ${profile} على اتصال آخر. عُد إليه لرؤيته.`
  }
} satisfies MeetCopy
