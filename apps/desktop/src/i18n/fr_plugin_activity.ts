import type { PluginActivityTranslations } from './types_plugin_activity'

/** Copy for the unused-plugin marker and its pre-disable dependency review (Capabilities ▸ Plugins). */
export const frPluginActivity: PluginActivityTranslations = {
  activityIdle: (days: number) => `Inutilisé depuis ${days} jours`,
  activityIdleHint: (days: number) =>
    `Aucun hook, outil ou commande de ce plugin n'a été exécuté au cours des ${days} derniers jours. Vérifiez ce qu'il fournit avant de le désactiver.`,
  activityReviewTitle: (plugin: string) => `Désactiver ${plugin} ?`,
  activityReviewBody: (days: number) =>
    `Aucune activité de ce plugin au cours des ${days} derniers jours. Le désactiver retire tout ce qui est listé ci-dessous. Vous pouvez le réactiver à tout moment.`,
  activityReviewTools: 'Outils',
  activityReviewServers: 'Serveurs',
  activityReviewSettings: 'Paramètres',
  activityReviewNothing: 'Aucun outil, serveur ou paramètre n\'en dépend.',
  activityReviewConfirm: 'Désactiver'
}
