import type { BundleSetupTranslations } from './types_bundle_setup'

/** Plugins tab: the per-plugin setup checklist. */
export const enBundleSetup: BundleSetupTranslations = {
  bundleSetupTitle: (ready: number, total: number) => `Setup: ${ready} of ${total} ready`,
  bundleSetupPartial: 'Everything that does not need the open items works now. Finish them whenever you like.',
  bundleSetupDone: 'Everything this plugin needs is set up.',
  bundleNeedReady: 'Ready',
  bundleNeedSignIn: 'Needs sign-in',
  bundleNeedBlocked: 'Blocked by policy',
  bundleNeedUnknown: 'Checking…',
  bundleConnect: (app: string) => `Connect ${app}`,
  bundleLater: 'Later',
  bundleResume: (open: number) => `Finish setup (${open})`
}
