import type { BundleSetupTranslations } from './types_bundle_setup'

/** Plugins tab: the per-plugin setup checklist. */
export const esBundleSetup: BundleSetupTranslations = {
  bundleSetupTitle: (ready: number, total: number) => `Configuración: ${ready} de ${total} listas`,
  bundleSetupPartial: 'Todo lo que no depende de lo pendiente ya funciona. Termínalo cuando quieras.',
  bundleSetupDone: 'Todo lo que necesita este plugin está configurado.',
  bundleNeedReady: 'Listo',
  bundleNeedSignIn: 'Requiere iniciar sesión',
  bundleNeedBlocked: 'Bloqueado por una política',
  bundleNeedUnknown: 'Comprobando…',
  bundleConnect: (app: string) => `Conectar ${app}`,
  bundleLater: 'Más tarde',
  bundleResume: (open: number) => `Terminar configuración (${open})`
}
