import type { PluginUninstallImpactTranslations } from './types_plugin_update'

/** Plugin uninstall confirmation: the connected apps the package refers to stay connected. */
export const zhPluginUninstallImpact: PluginUninstallImpactTranslations = {
  uninstallAppsStay: (apps: string) =>
    `它使用的已连接应用会保持连接：${apps}。卸载不会让 Hermes 退出任何应用，其他插件和智能体仍可继续使用。如需退出，请在“连接”中断开该应用。`,
  uninstallAppMayUse: (app: string) => `${app}（可能使用）`
}
