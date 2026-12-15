import type { PluginActivityTranslations } from './types_plugin_activity'

/** Copy for the unused-plugin marker and its pre-disable dependency review (Capabilities ▸ Plugins). */
export const esPluginActivity: PluginActivityTranslations = {
  activityIdle: (days: number) => `Sin usar desde hace ${days} días`,
  activityIdleHint: (days: number) =>
    `Ningún hook, herramienta ni comando de este plugin se ejecutó en los últimos ${days} días. Revisa lo que aporta antes de desactivarlo.`,
  activityReviewTitle: (plugin: string) => `¿Desactivar ${plugin}?`,
  activityReviewBody: (days: number) =>
    `Este plugin no tuvo actividad en los últimos ${days} días. Al desactivarlo se quita lo que aparece abajo. Puedes volver a activarlo cuando quieras.`,
  activityReviewTools: 'Herramientas',
  activityReviewServers: 'Servidores',
  activityReviewSettings: 'Ajustes',
  activityReviewNothing: 'No se muestran herramientas, servidores ni ajustes para este complemento.',
  activityReviewConfirm: 'Desactivar',
  activityReviewDesktopAllProfiles:
    'También se desactiva su parte de Desktop. Esa parte la comparte toda la aplicación, así que todos los agentes la pierden.',
  activityReviewToolsUnknown:
    'Esta versión de Hermes no informa de las herramientas que aporta un plugin, así que esta lista puede estar incompleta.'
}
