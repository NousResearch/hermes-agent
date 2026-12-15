import type { PluginUninstallImpactTranslations } from './types_plugin_update'

/** Plugin uninstall confirmation: the connected apps the package refers to stay connected. */
export const enPluginUninstallImpact: PluginUninstallImpactTranslations = {
  uninstallAppsStay: (apps: string) =>
    `Connected apps it uses stay connected: ${apps}. Uninstalling never signs Hermes out of an app, and other plugins and agents keep using it. To sign out, disconnect the app in Connections.`,
  uninstallAppMayUse: (app: string) => `${app} (may use)`
}
