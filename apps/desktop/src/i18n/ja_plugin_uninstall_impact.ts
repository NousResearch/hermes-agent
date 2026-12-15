import type { PluginUninstallImpactTranslations } from './types_plugin_update'

/** Plugin uninstall confirmation: the connected apps the package refers to stay connected. */
export const jaPluginUninstallImpact: PluginUninstallImpactTranslations = {
  uninstallAppsStay: (apps: string) =>
    `使用している接続済みアプリは接続されたままです: ${apps}。アンインストールしてもアプリから Hermes がサインアウトされることはなく、他のプラグインやエージェントは引き続き使用できます。サインアウトするには、接続でアプリを切断してください。`,
  uninstallAppMayUse: (app: string) => `${app}（使用している可能性あり）`
}
