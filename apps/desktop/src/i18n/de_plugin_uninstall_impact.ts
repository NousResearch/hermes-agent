import type { PluginUninstallImpactTranslations } from './types_plugin_update'

/** Plugin uninstall confirmation: the connected apps the package refers to stay connected. */
export const dePluginUninstallImpact: PluginUninstallImpactTranslations = {
  uninstallAppsStay: (apps: string) =>
    `Verbundene Apps, die es nutzt, bleiben verbunden: ${apps}. Beim Deinstallieren meldet sich Hermes nie von einer App ab, und andere Plugins und Agenten nutzen sie weiter. Zum Abmelden trenne die App unter Verbindungen.`,
  uninstallAppMayUse: (app: string) => `${app} (nutzt es möglicherweise)`
}
