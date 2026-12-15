import type { PluginActivityTranslations } from './types_plugin_activity'

/** Copy for the unused-plugin marker and its pre-disable dependency review (Capabilities ▸ Plugins). */
export const dePluginActivity: PluginActivityTranslations = {
  activityIdle: (days: number) => `Seit ${days} Tagen ungenutzt`,
  activityIdleHint: (days: number) =>
    `In den letzten ${days} Tagen lief kein Hook, Werkzeug oder Befehl dieses Plugins. Prüfe vor dem Ausschalten, was es bereitstellt.`,
  activityReviewTitle: (plugin: string) => `${plugin} ausschalten?`,
  activityReviewBody: (days: number) =>
    `Dieses Plugin war in den letzten ${days} Tagen nicht aktiv. Beim Ausschalten entfällt alles, was unten aufgeführt ist. Du kannst es jederzeit wieder einschalten.`,
  activityReviewTools: 'Werkzeuge',
  activityReviewServers: 'Server',
  activityReviewSettings: 'Einstellungen',
  activityReviewNothing: 'Für dieses Plugin sind keine Werkzeuge, Server oder Einstellungen aufgeführt.',
  activityReviewConfirm: 'Ausschalten',
  activityReviewDesktopAllProfiles:
    'Sein Desktop-Teil wird ebenfalls ausgeschaltet. Dieser Teil gilt für die ganze App, also verlieren ihn alle Agenten.',
  activityReviewToolsUnknown:
    'Diese Hermes-Version meldet nicht, welche Werkzeuge ein Plugin bereitstellt. Die Liste ist daher möglicherweise unvollständig.'
}
