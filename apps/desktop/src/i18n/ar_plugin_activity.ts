import type { PluginActivityTranslations } from './types_plugin_activity'

/** Copy for the unused-plugin marker and its pre-disable dependency review (Capabilities ▸ Plugins). */
export const arPluginActivity: PluginActivityTranslations = {
  activityIdle: (days: number) => `غير مستخدم منذ ${days} يومًا`,
  activityIdleHint: (days: number) =>
    `لم يعمل أي خطاف أو أداة أو أمر من هذه الإضافة خلال آخر ${days} يومًا. راجع ما توفره قبل إيقافها.`,
  activityReviewTitle: (plugin: string) => `إيقاف ${plugin}؟`,
  activityReviewBody: (days: number) =>
    `لم يصدر أي نشاط من هذه الإضافة خلال آخر ${days} يومًا. إيقافها يزيل كل ما هو مدرج أدناه. يمكنك إعادة تشغيلها في أي وقت.`,
  activityReviewTools: 'الأدوات',
  activityReviewServers: 'الخوادم',
  activityReviewSettings: 'الإعدادات',
  activityReviewNothing: 'لم تُدرج أي أدوات أو خوادم أو إعدادات لهذه الإضافة.',
  activityReviewConfirm: 'إيقاف',
  activityReviewDesktopAllProfiles:
    'سيتم إيقاف جزء Desktop الخاص به أيضًا. هذا الجزء مشترك في التطبيق كله، لذا سيفقده جميع الوكلاء.',
  activityReviewToolsUnknown:
    'إصدار Hermes هذا لا يذكر الأدوات التي توفرها الإضافة، لذا قد تكون هذه القائمة غير مكتملة.'
}
