import type { AwarenessCopy } from './types_awareness'

export const arAwareness: AwarenessCopy = {
  watch: {
    title: 'اسمح لـ Hermes بمتابعة هذا',
    body: 'يقرأ Hermes هنا البريد والأحداث والرسائل الجديدة ليخبرك بما يحتاج إليك. لا يرسل أي شيء أبدًا.',
    learnMore: 'كيف تعمل المتابعة',
    switchLabel: (name: string) => `اسمح لـ Hermes بمتابعة ${name}`,
    turnedOn: (name: string) => `يتابع Hermes ‏${name}`,
    turnedOff: (name: string) => `توقف Hermes عن متابعة ${name}`,
    failed: 'تعذّر تغيير المتابعة',
    broken: (error: string) => `تعذّر على Hermes فحص هذا الحساب: ${error}`,
    lastChecked: (when: string) => `آخر فحص ${when}`,
    notCheckedYet: 'لم يُفحص بعد',
    paused: 'متوقف مؤقتًا'
  },
  panel: {
    title: 'الانتباه',
    subtitle: 'ما فعلته متابعة حساباتك خلال آخر 24 ساعة.',
    empty: 'لا يتابع Hermes أي حساب. افتح تطبيقًا متصلًا وفعّل «اسمح لـ Hermes بمتابعة هذا».',
    loadFailed: 'تعذّر تحميل الحالة.',
    retry: 'أعد المحاولة',
    wakes: 'مرات التنبيه اليوم',
    wakesValue: (used: number, cap: number) => `${used} من ${cap}`,
    triage: 'استدعاءات الفرز',
    cost: 'التكلفة',
    waiting: 'بانتظار الملخص',
    quietHours: 'ساعات الهدوء',
    quietFrom: 'من',
    quietTo: 'إلى',
    quietNow: 'ساعات الهدوء الآن',
    dailyCap: 'مرات التنبيه يوميًا',
    digestAt: 'الملخص اليومي',
    nextDigest: (when: string) => `التالي ${when}`,
    accounts: 'الحسابات المتابَعة',
    saved: 'تم الحفظ',
    saveFailed: 'تعذّر الحفظ'
  }
}
