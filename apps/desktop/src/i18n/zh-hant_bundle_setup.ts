import type { BundleSetupTranslations } from './types_bundle_setup'

/** Plugins tab: the per-plugin setup checklist. */
export const zhHantBundleSetup: BundleSetupTranslations = {
  bundleSetupTitle: (ready: number, total: number) => `設定：已就緒 ${ready}/${total}`,
  bundleSetupPartial: '不依賴未完成項目的功能現在即可使用。其餘的隨時可以完成。',
  bundleSetupDone: '此外掛所需的一切均已設定。',
  bundleNeedReady: '就緒',
  bundleNeedSignIn: '需要登入',
  bundleNeedBlocked: '被政策封鎖',
  bundleNeedUnknown: '檢查中…',
  bundleConnect: (app: string) => `連接 ${app}`,
  bundleLater: '稍後',
  bundleResume: (open: number) => `完成設定（${open}）`
}
