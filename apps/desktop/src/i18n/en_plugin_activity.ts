import type { PluginActivityTranslations } from './types_plugin_activity'

/** Copy for the unused-plugin marker and its pre-disable dependency review (Capabilities ▸ Plugins). */
export const enPluginActivity: PluginActivityTranslations = {
  activityIdle: (days: number) => `Unused for ${days} days`,
  activityIdleHint: (days: number) =>
    `No hook, tool or command from this plugin ran in the last ${days} days. Review what it provides before turning it off.`,
  activityReviewTitle: (plugin: string) => `Turn off ${plugin}?`,
  activityReviewBody: (days: number) =>
    `No activity from this plugin in the last ${days} days. Turning it off removes what is listed below. You can turn it back on at any time.`,
  activityReviewTools: 'Tools',
  activityReviewServers: 'Servers',
  activityReviewSettings: 'Settings',
  activityReviewNothing: 'No tools, servers or settings are listed for this plugin.',
  activityReviewConfirm: 'Turn off',
  activityReviewDesktopAllProfiles:
    'Its Desktop part is turned off too. That part is shared by the whole app, so every agent loses it.',
  activityReviewToolsUnknown:
    'This Hermes version does not report the tools a plugin provides, so this list may be incomplete.'
}
