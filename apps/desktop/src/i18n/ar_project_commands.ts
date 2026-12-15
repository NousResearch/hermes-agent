import type { ProjectCommandsCopy } from './types_project_commands'

export const arProjectCommands: ProjectCommandsCopy = {
  menu: 'أوامر المشروع',
  heading: project => `أوامر المشروع · ${project}`,
  review: 'مراجعة أوامر المشروع…',
  reviewChanged: 'تغيّرت الأوامر. راجعها…',
  reviewTitle: 'مراجعة أوامر المشروع',
  reviewIntro: file =>
    `هذه الأوامر مأخوذة من ${file}. لا يعمل أي منها إلا عند اختياره، في علامة تبويب طرفية جديدة على هذا الجهاز.`,
  reviewChangedIntro: file =>
    `تغيّر ${file} منذ آخر مرة وثقت به. راجع كل أمر قبل أن تثق بهذا الإصدار.`,
  trust: 'الوثوق بهذه الأوامر',
  folder: 'المجلد',
  environment: 'متغيرات البيئة',
  platforms: 'الأنظمة',
  allPlatforms: 'الكل',
  none: 'لا شيء',
  neverRun: 'لم يُشغَّل في شجرة العمل هذه بعد',
  lastPassed: when => `نجح آخر تشغيل · ${when}`,
  lastFailed: (code, when) => `فشل آخر تشغيل (رمز الخروج ${code}) · ${when}`,
  skipped: count => `تم تجاهل ${count} من الإدخالات لأنها تخالف قاعدة`,
  invalid: 'ملف الأوامر ليس JSON صالحًا يحتوي على قائمة "commands".',
  tooLarge: 'ملف الأوامر أكبر من أن يُقرأ.',
  missing: label => `لم يعد «${label}» موجودًا في ملف أوامر المشروع.`,
  exited: (label, code) => `انتهى ${label} برمز الخروج ${code}. شغّله مجددًا من قائمة الطرفية.`
}
