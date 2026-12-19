import type { BundleSetupTranslations } from './types_bundle_setup'

/** Plugins tab: the per-plugin setup checklist. */
export const arBundleSetup: BundleSetupTranslations = {
  bundleSetupTitle: (ready: number, total: number) => `الإعداد: ${ready} من ${total} جاهزة`,
  bundleSetupPartial: 'كل ما لا يعتمد على العناصر المتبقية يعمل الآن. أكملها متى شئت.',
  bundleSetupDone: 'كل ما يحتاجه هذا المكوّن الإضافي مُعدّ.',
  bundleNeedReady: 'جاهز',
  bundleNeedSignIn: 'يتطلب تسجيل الدخول',
  bundleNeedBlocked: 'محظور بموجب سياسة',
  bundleNeedUnknown: 'جارٍ التحقق…',
  bundleConnect: (app: string) => `ربط ${app}`,
  bundleLater: 'لاحقًا',
  bundleResume: (open: number) => `إكمال الإعداد (${open})`
}
