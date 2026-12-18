import type { PluginActivityTranslations } from './types_plugin_activity'

/** Copy for the unused-plugin marker and its pre-disable dependency review (Capabilities ▸ Plugins). */
export const zhPluginActivity: PluginActivityTranslations = {
  activityIdle: (days: number) => `已 ${days} 天未使用`,
  activityIdleHint: (days: number) =>
    `过去 ${days} 天内，此插件的钩子、工具或命令都没有运行过。关闭前请先查看它提供的内容。`,
  activityReviewTitle: (plugin: string) => `关闭 ${plugin}？`,
  activityReviewBody: (days: number) =>
    `此插件在过去 ${days} 天内没有任何活动。关闭后，下面列出的内容将不可用。你可以随时重新开启。`,
  activityReviewTools: '工具',
  activityReviewServers: '服务器',
  activityReviewSettings: '设置',
  activityReviewNothing: '未列出此插件的工具、服务器或设置。',
  activityReviewConfirm: '关闭',
  activityReviewDesktopAllProfiles:
    '它的 Desktop 部分也会关闭。该部分由整个应用共享，所有智能体都会失去它。',
  activityReviewToolsUnknown:
    '此 Hermes 版本不报告插件提供的工具，因此此列表可能不完整。'
}
