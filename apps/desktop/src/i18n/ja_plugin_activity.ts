import type { PluginActivityTranslations } from './types_plugin_activity'

/** Copy for the unused-plugin marker and its pre-disable dependency review (Capabilities ▸ Plugins). */
export const jaPluginActivity: PluginActivityTranslations = {
  activityIdle: (days: number) => `${days}日間未使用`,
  activityIdleHint: (days: number) =>
    `過去${days}日間、このプラグインのフック・ツール・コマンドは一度も実行されていません。オフにする前に提供内容を確認してください。`,
  activityReviewTitle: (plugin: string) => `${plugin}をオフにしますか？`,
  activityReviewBody: (days: number) =>
    `このプラグインは過去${days}日間動作していません。オフにすると下記が使えなくなります。いつでも再びオンにできます。`,
  activityReviewTools: 'ツール',
  activityReviewServers: 'サーバー',
  activityReviewSettings: '設定',
  activityReviewNothing: 'このプラグインのツール、サーバー、設定は一覧に表示されていません。',
  activityReviewConfirm: 'オフにする',
  activityReviewDesktopAllProfiles:
    'Desktop 側の部分もオフになります。この部分はアプリ全体で共有されているため、すべてのエージェントで使えなくなります。',
  activityReviewToolsUnknown:
    'この Hermes のバージョンはプラグインが提供するツールを報告しないため、この一覧は不完全な可能性があります。'
}
