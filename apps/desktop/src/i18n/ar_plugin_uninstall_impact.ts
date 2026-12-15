import type { PluginUninstallImpactTranslations } from './types_plugin_update'

/** Plugin uninstall confirmation: the connected apps the package refers to stay connected. */
export const arPluginUninstallImpact: PluginUninstallImpactTranslations = {
  uninstallAppsStay: (apps: string) =>
    `تبقى التطبيقات المتصلة التي يستخدمها متصلة: ${apps}. لا يؤدي إلغاء التثبيت أبدًا إلى تسجيل خروج Hermes من أي تطبيق، وتواصل الإضافات والوكلاء الآخرون استخدامه. لتسجيل الخروج، افصل التطبيق من الاتصالات.`,
  uninstallAppMayUse: (app: string) => `${app} (قد يستخدمه)`
}
