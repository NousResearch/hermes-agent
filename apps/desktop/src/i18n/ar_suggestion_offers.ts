import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const arSuggestionOffers: SuggestionOffersCopy = {
  title: 'اقتراحات',
  stepLine: 'خطوة لمرة واحدة. تفتح مسودة ترسلها بنفسك.',
  jobLine: (schedule: string) => `يتكرر وفق جدول: ${schedule}`,
  forGoal: (goal: string) => `لهدفك: ${goal}`,
  openDraft: 'فتح المسودة',
  schedule: 'جدولة',
  dismiss: 'تجاهل',
  showAll: (count: number) => `عرض الكل (${count})`,
  showFewer: 'عرض أقل',
  draftReady: 'المسودة في مربع الرسالة. عدّلها وأرسلها، أو امسحها للإلغاء. لم يُشغَّل شيء.',
  scheduled: (title: string) => `تم إعداد «${title}». سيعمل وفق جدوله.`,
  dismissFailed: 'تعذّر تجاهل هذا الاقتراح. حاول مرة أخرى.',
  acceptFailed: 'تعذّر فتح هذا الاقتراح. حاول مرة أخرى.'
}
