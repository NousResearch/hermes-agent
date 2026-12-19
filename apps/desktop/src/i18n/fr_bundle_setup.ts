import type { BundleSetupTranslations } from './types_bundle_setup'

/** Plugins tab: the per-plugin setup checklist. */
export const frBundleSetup: BundleSetupTranslations = {
  bundleSetupTitle: (ready: number, total: number) => `Configuration : ${ready} sur ${total} prêtes`,
  bundleSetupPartial:
    'Tout ce qui ne dépend pas des éléments en attente fonctionne déjà. Terminez-les quand vous voulez.',
  bundleSetupDone: 'Tout ce dont ce plugin a besoin est configuré.',
  bundleNeedReady: 'Prêt',
  bundleNeedSignIn: 'Connexion requise',
  bundleNeedBlocked: 'Bloqué par une règle',
  bundleNeedUnknown: 'Vérification…',
  bundleConnect: (app: string) => `Connecter ${app}`,
  bundleLater: 'Plus tard',
  bundleResume: (open: number) => `Terminer la configuration (${open})`
}
