import type { PluginPrerequisitesTranslations } from './types_plugin_update'

/** Plugins: the plugins a plugin requires, approved before it is turned on; the warning before turning off or uninstalling one others require. */
export const arPluginPrerequisites: PluginPrerequisitesTranslations = {
  prerequisitesTitle: (name) => `يحتاج ${name} إلى إضافات أخرى`,
  prerequisitesBody: (name, profileHome) => `تشغيل ${name} لهذا الوكيل (${profileHome}) يشغّل أيضًا الإضافات التي يتطلبها:`,
  prerequisiteEnable: (key, requiredBy) => `تشغيل ${key} (يتطلبه ${requiredBy})`,
  prerequisiteInstall: (key, pin, requiredBy) => `تثبيت ${key} من كتالوج Hermes عند ${pin} وتشغيله (يتطلبه ${requiredBy})`,
  prerequisiteSource: source => `المصدر: ${source}`,
  prerequisiteAdds: adds => `يضيف: ${adds}`,
  prerequisitesOptional: ids => `اختيارية، تبقى متوقفة: ${ids}`,
  prerequisitesConfirm: 'تشغيل الكل',
  prerequisitesLeftOff: name => `تم تثبيت ${name} لكنه يبقى متوقفًا حتى توافق على الإضافات التي يتطلبها.`,
  dependentsTitle: (name, verb) => (verb === 'remove' ? `إلغاء تثبيت ${name} على أي حال؟` : `إيقاف ${name} على أي حال؟`),
  dependentsBody: (name, dependents) => `مطلوبة بواسطة: ${dependents}. ستبقى هذه الإضافات مفعّلة، لكنها قد لا تعمل بدون ${name}.`,
  dependentsDisableConfirm: 'إيقاف على أي حال',
  dependentsRemoveConfirm: 'إلغاء التثبيت على أي حال'
}
