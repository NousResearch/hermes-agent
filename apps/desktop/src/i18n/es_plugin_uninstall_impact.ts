import type { PluginUninstallImpactTranslations } from './types_plugin_update'

/** Plugin uninstall confirmation: the connected apps the package refers to stay connected. */
export const esPluginUninstallImpact: PluginUninstallImpactTranslations = {
  uninstallAppsStay: (apps: string) =>
    `Las apps conectadas que usa siguen conectadas: ${apps}. Desinstalar nunca cierra la sesión de Hermes en una app, y otros plugins y agentes la siguen usando. Para cerrar sesión, desconecta la app en Conexiones.`,
  uninstallAppMayUse: (app: string) => `${app} (puede usarla)`
}
