import type { AwarenessCopy } from './types_awareness'

export const arAwareness: AwarenessCopy = {
  watch: {
    title: 'اسمح لـ Hermes بمتابعة هذا',
    body: 'يقرأ Hermes هنا البريد والأحداث والرسائل الجديدة ليخبرك بما يحتاج إلى انتباهك. لا يرسل أي شيء أبدًا.',
    learnMore: 'كيف تعمل المتابعة',
    switchLabel: (name: string) => `اسمح لـ Hermes بمتابعة ${name}`,
    failed: 'تعذّر تغيير المتابعة',
    statusOff: 'متوقف',
    statusWatching: (detail: string) => `قيد المتابعة · ${detail}`,
    lastChecked: (when: string) => `آخر فحص ${when}`,
    couldntCheck: (when: string) => `تعذّر الفحص ${when}`,
    lastWorked: (when: string) => `آخر نجاح ${when}`,
    notCheckedYet: 'لم يُفحص بعد',
    paused: 'متوقف مؤقتًا',
    broken: (name: string) => `تعذّر على Hermes فحص ${name}. سيحاول مجددًا؛ إن تكرر ذلك فأعد ربطه.`,
    details: 'التفاصيل',
    inUseForWatching: 'قيد الاستخدام للمتابعة'
  },
  panel: {
    title: 'الانتباه',
    subtitle: 'ما لاحظه Hermes في الحسابات التي يتابعها.',
    empty: 'لا يتابع Hermes أي حساب. افتح تطبيقًا متصلًا وفعّل «اسمح لـ Hermes بمتابعة هذا».',
    loadFailed: 'تعذّر التحميل.',
    retry: 'أعد المحاولة',
    today: 'اليوم',
    settings: 'متى يتدخل Hermes',
    steppedIn: 'مرات تدخّل Hermes',
    steppedInValue: (used: number, cap: number) => `${used} من ${cap} اليوم`,
    itemsSorted: 'العناصر المفروزة',
    costToday: 'تكلفة اليوم',
    costUnderCent: 'أقل من 0.01 دولار',
    savedForDigest: 'محفوظ لملخصك',
    items: (count: number) => (count === 1 ? 'عنصر واحد' : `${count} عناصر`),
    quietHours: 'ساعات الهدوء',
    quietWindow: (from: string, to: string, source: string) => `${from}–${to} (${source})`,
    quietSource: {
      activity: 'حسب الأوقات التي تكون فيها نشطًا عادةً',
      config: 'كما هو محدد في إعداداتك',
      default: 'ساعات الليل المعتادة'
    },
    quietHint: 'يتدخل Hermes فقط من أجل المرسلين المهمين',
    quietNow: 'ساعات الهدوء الآن',
    dailyCap: 'الحد الأقصى يوميًا',
    digestAt: 'الملخص اليومي',
    nextDigest: (when: string) => `التالي ${when}`,
    accounts: 'الحسابات المتابَعة',
    sortedBy: (model: string) => `فرزه ${model}`,
    importantPeople: 'يعتبر Hermes هؤلاء الأشخاص مهمين',
    importantPeopleEmpty: 'لا أحد بعد. يتعلم Hermes ذلك ممن تراسلهم وترد عليهم.',
    reasons: {
      acted: (_sent: number) => 'تصرفت بسرعة بشأن تنبيهات Hermes عنهم',
      always: (_sent: number) => 'طلبت من Hermes أن يمرر رسائلهم دائمًا',
      emailed: (_sent: number) => 'راسلتهم بالبريد',
      emailed_often: (sent: number) => `راسلتهم ${sent} مرة خلال 90 يومًا`,
      never: (_sent: number) => 'طلبت من Hermes ألا يقاطعك بسببهم',
      one_on_ones: (_sent: number) => 'لديك اجتماعات فردية معهم',
      recurring: (_sent: number) => 'تجمعكم اجتماعات متكررة',
      reply_hour: (_sent: number) => 'ترد خلال ساعة',
      reply_hours: (_sent: number) => 'ترد خلال ساعات قليلة',
      slack: (_sent: number) => 'ترد على رسائلهم في Slack',
      starred: (_sent: number) => 'تميّز رسائلهم بنجمة'
    },
    joinReasons: (first: string, second?: string) => (second ? `${first} و${second}` : first),
    wakeCap: (n: number) => `حتى ${n} مرة في اليوم`,
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: 'بعد وقت قصير من بداية يومك المعتادة',
      config: 'كما هو محدد في إعداداتك',
      default: 'إلى أن يعرف Hermes متى يبدأ يومك'
    }
  }
}
