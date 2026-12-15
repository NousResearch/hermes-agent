import type { PluginUninstallImpactTranslations } from './types_plugin_update'

/** Plugin uninstall confirmation: the connected apps the package refers to stay connected. */
export const frPluginUninstallImpact: PluginUninstallImpactTranslations = {
  uninstallAppsStay: (apps: string) =>
    `Les apps connectées qu’il utilise restent connectées : ${apps}. Désinstaller ne déconnecte jamais Hermes d’une app, et les autres plugins et agents continuent de l’utiliser. Pour vous déconnecter, déconnectez l’app dans Connexions.`,
  uninstallAppMayUse: (app: string) => `${app} (peut l’utiliser)`
}
