import type { PromptCacheCopy } from "./types_prompt_cache";

export const arPromptCache: PromptCacheCopy = {
  live: "الذاكرة المؤقتة نشطة",
  cold: "الذاكرة المؤقتة باردة",
  liveTitle: (until) =>
    `تبقى ذاكرة الموجّه المؤقتة نشطة حتى ${until} — رسالتك التالية تعيد استخدامها فتكلّف أقل وتبدأ أسرع`,
  coldTitle:
    "ذاكرة الموجّه المؤقتة باردة — رسالتك التالية ستعيد معالجة الموجّه كاملًا بالسعر الكامل",
  toggle: "ذاكرة الموجّه المؤقتة",
  unknown: "الذاكرة المؤقتة",
  unknownTitle:
    "هذا المسار لا يذكر مدة بقاء ذاكرة الموجّه المؤقتة — افتح لرؤية آخر إخفاق",
  retentionUnknown: (retention, readTokens) =>
    `مدة الاحتفاظ المبلّغ عنها ${retention}؛ وقت الانتهاء غير معروف${readTokens == null ? " · لم يُبلّغ عن قراءات الذاكرة المؤقتة" : ` · آخر قراءة للذاكرة المؤقتة: ${readTokens.toLocaleString()} رمزًا`}`,
  retentionKnown: (retention, readTokens) =>
    `مدة الاحتفاظ المبلّغ عنها ${retention}${readTokens == null ? " · لم يُبلّغ عن قراءات الذاكرة المؤقتة" : ` · آخر قراءة للذاكرة المؤقتة: ${readTokens.toLocaleString()} رمزًا`}`,
  missHeading: "آخر إخفاق في الذاكرة المؤقتة",
  missNone: "لا يوجد إخفاق في الذاكرة المؤقتة في هذه المحادثة بعد.",
  missReplyUnreported: "لم يبلّغ الرد الأخير عن قراءات الذاكرة المؤقتة.",
  missUnreported:
    "هذا المزوّد لا يبلّغ عن قراءات الذاكرة المؤقتة، لذا لا يمكن رؤية الإخفاق.",
  missCounts: (expected, surprises) =>
    `إعادة بناء متوقعة: ${expected} · إخفاقات غير متوقعة: ${surprises}`,
  missLastTokens: (read, written) =>
    `قُرئ ${read} · كُتب ${written} رمزًا (حسب المزوّد)`,
  missWriteUnknown: "غير مُبلَّغ عنه",
  missWritten: (tokens) =>
    `${tokens} رمزًا كُتبت بسبب إخفاقات غير متوقعة (حسب المزوّد)`,
  missRecached: (tokens) =>
    `~${tokens} رمزًا لم تُقرأ من الذاكرة المؤقتة (تقدير Hermes)`,
  scopeMain: "النطاق: هذه المحادثة. لا تُحتسب طلبات الإبقاء.",
  scopeChild: "النطاق: هذا الوكيل الفرعي. لا تُحتسب طلبات الإبقاء.",
  missChildren: (expected, surprises) =>
    `الوكلاء الفرعيون: ${expected} متوقعة · ${surprises} غير متوقعة`,
  missCause: {
    compaction: "ضغط السياق",
    route_change: "تبديل النموذج أو المسار",
    new_session: "جلسة جديدة",
    tools_changed: "تغيّرت قائمة الأدوات",
    system_changed: "تغيّر موجّه النظام",
    history_changed: "تغيّرت رسائل سابقة",
    effort_changed: "تغيّر مستوى الاستدلال",
    thinking_changed: "تغيّر وضع التفكير",
    expired: "انتهت صلاحية الذاكرة المؤقتة",
    upstream_changed: "خدمه مزوّد علوي آخر",
    scope_changed: "تغيّر نطاق الذاكرة المؤقتة",
    unexplained: "لم يُعثر على تغيير من جهة Hermes",
  },
  missConfidence: {
    expected: "متوقع",
    likely: "مرجّح",
    possible: "محتمل",
    unknown: "السبب غير معروف",
  },
};
