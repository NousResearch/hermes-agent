import type { BundleSetupTranslations } from './types_bundle_setup'

/** Plugins tab: the per-plugin setup checklist. */
export const deBundleSetup: BundleSetupTranslations = {
  bundleSetupTitle: (ready: number, total: number) => `Einrichtung: ${ready} von ${total} bereit`,
  bundleSetupPartial: 'Alles, was die offenen Punkte nicht braucht, funktioniert schon. Erledige sie, wann du willst.',
  bundleSetupDone: 'Alles, was dieses Plugin braucht, ist eingerichtet.',
  bundleNeedReady: 'Bereit',
  bundleNeedSignIn: 'Anmeldung nötig',
  bundleNeedBlocked: 'Durch Richtlinie gesperrt',
  bundleNeedUnknown: 'Wird geprüft…',
  bundleConnect: (app: string) => `${app} verbinden`,
  bundleLater: 'Später',
  bundleResume: (open: number) => `Einrichtung abschließen (${open})`
}
