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
    settings: 'الإعدادات',
    steppedIn: 'مرات تدخّل Hermes',
    steppedInValue: (used: number, cap: number) => `${used} من ${cap} اليوم`,
    itemsSorted: 'العناصر المفروزة',
    costToday: 'تكلفة اليوم',
    costUnderCent: 'أقل من 0.01 دولار',
    savedForDigest: 'محفوظ لملخصك',
    items: (count: number) => (count === 1 ? 'عنصر واحد' : `${count} عناصر`),
    quietHours: 'ساعات الهدوء',
    quietFrom: 'من',
    quietTo: 'إلى',
    quietHint: 'يتدخل Hermes فقط من أجل المرسلين المهمين',
    quietNow: 'ساعات الهدوء الآن',
    dailyCap: 'الحد الأقصى يوميًا',
    dailyCapHint: 'يحتفظ Hermes بما يزيد عن ذلك لملخصك',
    digestAt: 'الملخص اليومي',
    nextDigest: (when: string) => `التالي ${when}`,
    accounts: 'الحسابات المتابَعة',
    saved: 'تم الحفظ',
    saveFailed: 'تعذّر الحفظ'
  }
}
