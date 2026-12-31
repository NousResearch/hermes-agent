export const arUpdateWait = {
  preflightHeading: (count: number) => (count === 1 ? 'تعمل مهمة نشطة واحدة حاليًا' : `تعمل ${count} مهام نشطة حاليًا`),
  preflightBody:
    'لا يتم مقاطعة العمل الجاري أبدًا. بدء التحديث الآن ينتظر انتهاء هذه المهام قبل إعادة التشغيل.',
  windowsAppBody:
    'سيُغلق Hermes ريثما ينتهي هذا العمل، لمدة تصل إلى 10 دقائق، ثم يُحدَّث ويُعاد فتحه. وسيتم إيقاف أي عمل لا يزال جاريًا بعد ذلك.',
  thisDeviceBody:
    'سيُغلق Hermes وينتظر انتهاء هذا العمل أولًا، لمدة تصل إلى 30 دقيقة تقريبًا افتراضيًا، ثم يُحدَّث ويُعاد فتحه. لا يوقف التحديث أيًّا من هذا العمل.',
  thisDeviceForceBody:
    'ستنقطع ردود المحادثات في هذا التطبيق وعمليات التشغيل المجدولة ولن تُعاد. وستُنهى أوامر الخلفية. أما الوكلاء الفرعيون في الخلفية فلا يتابعون بعد إعادة التشغيل إلا إذا كان delegation.auto_resume مفعّلًا.',
  preflightErrorHeading: 'تعذر التحقق من المهام النشطة',
  retryCheck: 'إعادة المحاولة',
  updateWhenIdle: 'التحديث عند الخمول',
  waitingTitle: 'بانتظار انتهاء العمل النشط',
  waitingBody: 'لا يتم مقاطعة العمل الجاري أبدًا. سيكمل التحديث تلقائيًا فور انتهاء هذه المهام.',
  waitingCountdown: (remaining: string) => `نافذة الانتظار: متبقٍ ${remaining}`,
  waitingForAnswer: 'بانتظار ردّك',
  openChat: 'فتح المحادثة',
  continueInBackground: 'المتابعة في الخلفية',
  cancelUpdate: 'إلغاء التحديث',
  cancelling: 'جارٍ الإلغاء…',
  cancelUnavailable: 'بدأ التحديث بالتطبيق بالفعل ولم يعد بالإمكان إلغاؤه.',
  forceAction: 'إيقاف العمل النشط والتحديث الآن',
  forceConfirmTitle: 'إيقاف العمل النشط والتحديث الآن؟',
  forceConfirmBody: (count: number) =>
    count === 1
      ? 'سيؤدي هذا إلى مقاطعة مهمة نشطة واحدة حتى يتمكن الخادم الخلفي من إعادة التشغيل فورًا.'
      : `سيؤدي هذا إلى مقاطعة ${count} مهام نشطة حتى يتمكن الخادم الخلفي من إعادة التشغيل فورًا.`,
  forceConfirmAction: 'إيقاف وتحديث الآن',
  forcing: 'جارٍ إيقاف العمل النشط…',
  keepWaiting: 'مواصلة الانتظار',
  pillHint: (count: number) => (count > 0 ? `بانتظار · ${count}` : 'بانتظار'),
  pillTooltip: (count: number) =>
    count === 1
      ? 'تحديث الخادم الخلفي بانتظار مهمة نشطة واحدة — انقر للعرض'
      : `تحديث الخادم الخلفي بانتظار ${count} مهام نشطة — انقر للعرض`,
  kindChat: 'محادثة نشطة',
  kindRoutine: 'روتين قيد التشغيل',
  kindSubagent: 'وكيل فرعي',
  kindProcess: 'أمر في الخلفية',
  kindApi: 'طلب API',
  kindDeferred: 'عمل متبقٍ من دور سابق',
  kindMutation: 'تغيير في محادثة',
  kindNotice: 'نتيجة وكيل فرعي بانتظار التسليم',
  kindBackgroundPrompt: 'طلب في الخلفية',
  kindSideQuestion: 'سؤال جانبي',
  kindPreviewRestart: 'إعادة تشغيل المعاينة',
  kindWork: 'مهمة نشطة'
}
