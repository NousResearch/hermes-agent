/** Copy for an installed plugin's setup checklist: the connected apps and app-backed servers it
 *  needs, each with its own state, so the user finishes only what is still open. */
export interface BundleSetupTranslations {
  /** "Setup: 1 of 3 ready" */
  bundleSetupTitle: (ready: number, total: number) => string
  /** Shown while something is still open: the rest of the plugin works already. */
  bundleSetupPartial: string
  bundleSetupDone: string
  bundleNeedReady: string
  bundleNeedSignIn: string
  bundleNeedBlocked: string
  bundleNeedUnknown: string
  bundleConnect: (app: string) => string
  bundleLater: string
  /** The collapsed checklist's way back: "Finish setup (2)". */
  bundleResume: (open: number) => string
}
