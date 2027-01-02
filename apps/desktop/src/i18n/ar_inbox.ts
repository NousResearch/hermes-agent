import type { InboxCopy } from './types_inbox'

export const arInbox: InboxCopy = {
  title: 'صندوق الوارد',
  unreadCount: (count: number) => `${count} غير مقروءة`,
  loading: 'جارٍ تحميل صندوق الوارد…',
  loadFailed: 'تعذّر تحميل صندوق الوارد',
  unsupported:
    'Hermes المتصل به هذا التطبيق لا يوفّر صندوق الوارد. إذا كان إصدارًا قديمًا، فحدّثه ثم أعد المحاولة.',
  emptyTitle: 'لا توجد نتائج بعد',
  emptyDesc:
    'يعرض صندوق الوارد هذا النتائج التي ترسلها المهام المجدولة إلى هنا. راجع إعدادات التسليم والتشغيلات الأخيرة لأي مهمة في المهام المجدولة.',
  running: 'قيد التشغيل',
  all: 'الكل',
  unread: 'غير مقروءة',
  caughtUp: 'اطّلعت على كل شيء',
  showAll: 'عرض كل النتائج',
  earlierResults: (count: number) => `النتائج السابقة: ${count}`,
  failedCount: (count: number) => `الفاشلة: ${count}`,
  runningCount: (count: number) => `قيد التشغيل: ${count}`,
  noPreview: 'انتهت دون رد.',
  rowActions: (name: string) => `إجراءات ${name}`,
  refresh: 'تحديث',
  refreshing: 'جارٍ التحديث…',
  markReadFailed: 'تعذّر تعليم النتيجة كمقروءة',
  markAllReadFailed: 'تعذّر تعليم كل النتائج كمقروءة',
  newResultsTitle: (count: number) => `${count} نتائج جديدة للمهام المجدولة`,
  newResultsBody: 'افتح صندوق الوارد لقراءتها.',
  resultGone: 'لم تعد هذه النتيجة في صندوق الوارد.',
  waiting: {
    title: 'بانتظارك',
    count: (count: number) => `${count} بانتظارك`,
    kinds: {
      approval: 'موافقة',
      card: 'بطاقة معطّلة',
      lost_turn: 'دور متوقف',
      question: 'سؤال'
    },
    blocks: {
      chat: () => 'هذه المحادثة تنتظر إجابتك',
      nothing: () => 'تابعت المحادثة عملًا آخر',
      queue: (held: number) => `هذه المحادثة متوقفة. الرسائل المنتظرة: ${held}`,
      task: (held: number) => `البطاقة متوقفة. البطاقات المنتظرة: ${held}`,
      turn: () => 'الدور الجاري ينتظر إجابتك'
    },
    choices: {
      once: 'السماح مرة واحدة',
      session: 'السماح في هذه المحادثة',
      deny: 'رفض',
      discard: 'تركه'
    },
    untitled: 'محادثة بلا عنوان',
    answerLabel: 'إجابتك',
    openChat: 'فتح المحادثة',
    dismiss: 'إسقاط السؤال',
    alreadyAnswered: (answer: string) => `أُجيب عنه من قبل: ${answer}`,
    inChat: 'لقد كتبتَ في هذه المحادثة بعد ذلك، لذا أُغلق السؤال. أجب هناك إن كان لا يزال مهمًا.',
    seeChat: 'يحتوي هذا الطلب على تفاصيل لا تتسع هنا. افتح المحادثة للسماح به.',
    gone: 'لم يعد هذا بانتظارك: أُجيب عنه أو انتهت مهلته أو حُذفت محادثته.',
    answerFailed: 'تعذّر إرسال الإجابة'
  }
}
