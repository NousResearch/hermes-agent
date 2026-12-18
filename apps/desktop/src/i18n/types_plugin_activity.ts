/** Copy for the "may no longer be useful" marker on Capabilities ▸ Plugins rows and the dependency
 *  review shown before an explicit disable. Only plugins observed for the full window with no hook,
 *  tool or command activity get the marker; fresh installs and required plugins never do. */
export interface PluginActivityTranslations {
  activityIdle: (days: number) => string
  activityIdleHint: (days: number) => string
  activityReviewTitle: (plugin: string) => string
  activityReviewBody: (days: number) => string
  activityReviewTools: string
  activityReviewServers: string
  activityReviewSettings: string
  activityReviewNothing: string
  activityReviewConfirm: string
  activityReviewDesktopAllProfiles: string
  activityReviewToolsUnknown: string
}
