import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const arSuggestionOffers: SuggestionOffersCopy = {
  title: 'اقتراحات',
  stepLine: 'خطوة لمرة واحدة. تفتح مسودة ترسلها بنفسك.',
  jobLine: (schedule: string) => `أتمتة · ${schedule}`,
  forGoal: (goal: string) => `لهدفك: ${goal}`,
  openDraft: 'فتح المسودة',
  schedule: 'جدولة',
  dismiss: 'تجاهل',
  showAll: (count: number) => `عرض الكل (${count})`,
  showFewer: 'عرض أقل',
  draftReady: 'فُتحت كمسودة في الأسفل. لن يُشغَّل شيء حتى ترسلها؛ امسحها للإلغاء.',
  scheduled: (title: string) => `تم إعداد «${title}». سيعمل وفق جدوله.`,
  dismissFailed: 'تعذّر تجاهل هذا الاقتراح. حاول مرة أخرى.',
  acceptFailed: 'تعذّر فتح هذا الاقتراح. حاول مرة أخرى.'
}
