import type { PluginUninstallImpactTranslations } from './types_plugin_update'

/** Plugin uninstall confirmation: the connected apps the package refers to stay connected. */
export const zhHantPluginUninstallImpact: PluginUninstallImpactTranslations = {
  uninstallAppsStay: (apps: string) =>
    `它使用的已連線應用程式會保持連線：${apps}。解除安裝不會讓 Hermes 登出任何應用程式，其他外掛程式和代理仍可繼續使用。如需登出，請在「連線」中中斷該應用程式。`,
  uninstallAppMayUse: (app: string) => `${app}（可能使用）`
}
