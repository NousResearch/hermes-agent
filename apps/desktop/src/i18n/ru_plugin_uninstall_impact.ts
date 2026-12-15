import type { PluginUninstallImpactTranslations } from './types_plugin_update'

/** Plugin uninstall confirmation: the connected apps the package refers to stay connected. */
export const ruPluginUninstallImpact: PluginUninstallImpactTranslations = {
  uninstallAppsStay: (apps: string) =>
    `Подключённые приложения, которые он использует, останутся подключены: ${apps}. Удаление никогда не выводит Hermes из приложения, а другие плагины и агенты продолжат им пользоваться. Чтобы выйти, отключите приложение в разделе «Подключения».`,
  uninstallAppMayUse: (app: string) => `${app} (возможно, использует)`
}
