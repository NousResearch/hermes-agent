import type { PluginActivityTranslations } from './types_plugin_activity'

/** Copy for the unused-plugin marker and its pre-disable dependency review (Capabilities ▸ Plugins). */
export const zhHantPluginActivity: PluginActivityTranslations = {
  activityIdle: (days: number) => `已 ${days} 天未使用`,
  activityIdleHint: (days: number) =>
    `過去 ${days} 天內，此外掛的鉤子、工具或指令都沒有執行過。關閉前請先查看它提供的內容。`,
  activityReviewTitle: (plugin: string) => `關閉 ${plugin}？`,
  activityReviewBody: (days: number) =>
    `此外掛在過去 ${days} 天內沒有任何活動。關閉後，下面列出的內容將無法使用。你可以隨時重新開啟。`,
  activityReviewTools: '工具',
  activityReviewServers: '伺服器',
  activityReviewSettings: '設定',
  activityReviewNothing: '未列出此外掛的工具、伺服器或設定。',
  activityReviewConfirm: '關閉',
  activityReviewDesktopAllProfiles:
    '它的 Desktop 部分也會關閉。該部分由整個應用程式共用，所有代理都會失去它。',
  activityReviewToolsUnknown:
    '此 Hermes 版本不回報外掛提供的工具，因此此清單可能不完整。'
}
