import type { PluginActivityTranslations } from './types_plugin_activity'

/** Copy for the unused-plugin marker and its pre-disable dependency review (Capabilities ▸ Plugins). */
export const ruPluginActivity: PluginActivityTranslations = {
  activityIdle: (days: number) => `Не используется ${days} дн.`,
  activityIdleHint: (days: number) =>
    `За последние ${days} дн. ни один хук, инструмент или команда этого плагина не запускались. Проверьте, что он предоставляет, прежде чем отключать.`,
  activityReviewTitle: (plugin: string) => `Отключить ${plugin}?`,
  activityReviewBody: (days: number) =>
    `Плагин не проявлял активности последние ${days} дн. При отключении пропадёт всё, что перечислено ниже. Его можно снова включить в любой момент.`,
  activityReviewTools: 'Инструменты',
  activityReviewServers: 'Серверы',
  activityReviewSettings: 'Настройки',
  activityReviewNothing: 'Для этого плагина не указаны инструменты, серверы или настройки.',
  activityReviewConfirm: 'Отключить',
  activityReviewDesktopAllProfiles:
    'Его часть для Desktop тоже отключится. Она общая для всего приложения, поэтому её лишатся все агенты.',
  activityReviewToolsUnknown:
    'Эта версия Hermes не сообщает, какие инструменты даёт плагин, поэтому список может быть неполным.'
}
