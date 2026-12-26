import type { WebhooksCopy } from './types_webhooks'

/** Only the routine destination is translated here; the rest of the page still falls back to English. */
export const arWebhooks: Pick<WebhooksCopy, 'routine'> = {
  routine: {
    destination: 'عند وصول حدث',
    destinationAgent: 'بدء تشغيل جديد للوكيل',
    destinationRoutine: 'تشغيل مهمة مجدولة موجودة',
    routine: 'مهمة مجدولة',
    routinePlaceholder: 'اختر مهمة مجدولة',
    noRoutines: 'لا توجد مهام مجدولة لهذا الملف الشخصي بعد.',
    routineRequired: 'اختر مهمة مجدولة لتشغيلها',
    routineHint: 'تُطبَّق تعليمات المهمة ومهاراتها وطريقة تسليمها. كل حدث يشغّلها مرة واحدة، إلى جانب جدولها.',
    eventContext: 'سياق الحدث',
    eventContextPlaceholder: 'يُضاف إلى تعليمات المهمة في هذا التشغيل (اختياري)',
    runsRoutine: 'يشغّل المهمة المجدولة',
    missingRoutine: (id: string) => `مهمة مجدولة مفقودة (${id})`,
    incomingTitle: 'خطافات الويب الواردة',
    incomingPaused: 'متوقف مؤقتًا: تُحجب أحداث خطافات الويب هذه ولا تُشغَّل.',
    allEvents: 'كل الأحداث',
    routeOff: 'متوقف',
    listFailed: 'تعذّر تحميل القائمة.',
    routineUnsupported: 'حدّث Hermes على هذا الجهاز لاستخدام هذا.',
    bindingRefused: (name: string) =>
      `حفظ Hermes على هذا الجهاز ${name} دون ذلك الهدف، لذا تم إيقافه. حدّث Hermes ثم حاول مرة أخرى.`,
    incomingFailed: 'تعذّر تحميل خطافات الويب الواردة.'
  }
}
