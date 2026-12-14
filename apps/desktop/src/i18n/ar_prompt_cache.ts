import type { PromptCacheCopy } from './types_prompt_cache'

export const arPromptCache: PromptCacheCopy = {
  live: 'الذاكرة المؤقتة نشطة',
  cold: 'الذاكرة المؤقتة باردة',
  liveTitle: until =>
    `تبقى ذاكرة الموجّه المؤقتة نشطة حتى ${until} — رسالتك التالية تعيد استخدامها فتكلّف أقل وتبدأ أسرع`,
  coldTitle: 'ذاكرة الموجّه المؤقتة باردة — رسالتك التالية ستعيد معالجة الموجّه كاملًا بالسعر الكامل',
  toggle: 'ذاكرة الموجّه المؤقتة',
  missHeading: 'آخر إخفاق في الذاكرة المؤقتة',
  missNone: 'لا يوجد إخفاق في الذاكرة المؤقتة في هذه المحادثة بعد.',
  missUnreported: 'هذا المزوّد لا يبلّغ عن قراءات الذاكرة المؤقتة، لذا لا يمكن رؤية الإخفاق.',
  missCounts: (expected, surprises) => `إعادة بناء متوقعة: ${expected} · إخفاقات غير متوقعة: ${surprises}`,
  missRecached: tokens => `أُعيد تخزين ~${tokens} رمزًا بسبب إخفاقات غير متوقعة`,
  missScope: 'هذه المحادثة فقط: لا تُحتسب الوكلاء الفرعيون وطلبات الإبقاء.',
  missCause: {
    compaction: 'ضغط السياق',
    route_change: 'تبديل النموذج أو المسار',
    new_session: 'جلسة جديدة',
    tools_changed: 'تغيّرت قائمة الأدوات',
    system_changed: 'تغيّر موجّه النظام',
    history_changed: 'تغيّرت رسائل سابقة',
    effort_changed: 'تغيّر مستوى الاستدلال',
    thinking_changed: 'تغيّر وضع التفكير',
    expired: 'انتهت صلاحية الذاكرة المؤقتة',
    provider: 'أسقطها المزوّد'
  },
  missConfidence: {
    expected: 'متوقع',
    likely: 'مرجّح',
    possible: 'محتمل',
    unknown: 'السبب غير معروف'
  }
}
