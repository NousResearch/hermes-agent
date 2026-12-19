import type { PluginLoadStateTranslations } from './types_plugin_update'

/** Plugins tab: a plugin whose files changed after the agent loaded it, and Reload from disk. */
export const arPluginLoadState: PluginLoadStateTranslations = {
  loadStale: 'يعمل بشيفرة أقدم',
  loadStaleTip: (name: string, running: string, onDisk: string) =>
    `تغيّرت ملفات ${name} على القرص بعد أن حمّلها هذا الوكيل. قيد التشغيل: ${running}؛ على القرص: ${onDisk}.`,
  loadFailedBadge: 'تعذّر التحميل',
  loadFailedTip: (name: string, error: string) =>
    `لم يُحمَّل ${name}: ${error}`,
  reloadFromDisk: 'إعادة التحميل من القرص',
  reloadFromDiskTip: 'تحميل الإضافة كما هي على القرص الآن، دون إعادة تثبيت. تتحدّث خوادم MCP والمهارات فورًا، وأدوات Python في المحادثات الجديدة.',
  reloaded: (name: string) =>
    `أُعيد تحميل ${name}: يشغّل هذا الوكيل الآن الملفات الموجودة على القرص.`,
  reloadStillStale: (name: string) =>
    `ما زال ${name} يعمل بشيفرة أقدم بعد إعادة التحميل.`,
  reloadFailed: (name: string) =>
    `تعذّرت إعادة تحميل ${name}`,
  reloadUnverified: (name: string) =>
    `${name} لا يعمل بعد إعادة التحميل؛ راجع صفه لمعرفة السبب.`,
  reloadRestartRequired: (name: string) =>
    `أُعيد تحميل ${name} هنا. أعد تشغيل Hermes ليسري الكود الجديد في كل مكان.`
}
