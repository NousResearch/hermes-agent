import type { MeetCopy } from './types_meet'

export const arMeet = {
  menuItem: 'ملاحظات الاجتماع…',
  title: 'ملاحظات الاجتماع',
  description:
    'ملاحظات بلا روبوت لمحادثة داخل الغرفة. لا يُلتقط أو يُثبَّت أو يُرسل أي شيء قبل أن تبدأ، ولا تُرسل الملاحظات تلقائيًا أبدًا.',
  modesHeading: 'طرق تدوين الملاحظات',
  modes: {
    typedNotes: 'ملاحظات مكتوبة',
    localMic: 'الميكروفون، مع التفريغ على هذا الجهاز',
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
    localTranscriptionUnverified: 'متوقف: لا يمكن التأكد من أن التفريغ يبقى على هذا الجهاز',
    noLocalRecorder: 'متوقف: لا يملك Hermes بعد مسجّل اجتماعات على الجهاز',
    transcriptionOnGateway: 'متوقف: يجري التفريغ على بوابة Hermes وليس على هذا الجهاز',
    transcriptionHosted: 'متوقف: يستخدم التفريغ مزوّدًا مستضافًا',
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
  ownerLocked: (owner: string) => `هذه الملاحظات تخص الملف الشخصي ${owner}. عُد إليه لرؤيتها.`
} satisfies MeetCopy
