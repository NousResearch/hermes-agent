import type { Translations } from './types'

// The private "sources supplied" footer under a reply (`assistant.thread.recallSources`).
export const arRecallSources: Translations['assistant']['thread']['recallSources'] = {
  title: 'المصادر المقدَّمة',
  hint: 'قُدِّمت للنموذج لهذا الرد؛ وليس ذلك دليلًا على أنه استخدمها. أنت وحدك ترى هذا.',
  supplied: count => `${count} مقدَّمة`,
  opaque: (count, provider) => `${count} أخرى من ${provider} (العدد فقط)`,
  opaqueAny: count => `${count} أخرى (العدد فقط)`,
  open: 'فتح',
  opening: 'جارٍ الفتح…',
  unavailable: 'لم يعد متاحًا: حُذف، أو لم يعد بإمكانك فتحه.',
  failed: 'تعذّر فتح هذا المصدر',
  undated: 'التاريخ غير معروف'
}
