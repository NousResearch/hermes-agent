import type { BundleSetupTranslations } from './types_bundle_setup'

/** Plugins tab: the per-plugin setup checklist. */
export const jaBundleSetup: BundleSetupTranslations = {
  bundleSetupTitle: (ready: number, total: number) => `セットアップ: ${total} 件中 ${ready} 件完了`,
  bundleSetupPartial: '未完了の項目に依存しない機能はすでに使えます。残りはいつでも完了できます。',
  bundleSetupDone: 'このプラグインに必要なものはすべて設定済みです。',
  bundleNeedReady: '準備完了',
  bundleNeedSignIn: 'サインインが必要',
  bundleNeedBlocked: 'ポリシーでブロック',
  bundleNeedUnknown: '確認中…',
  bundleConnect: (app: string) => `${app} を接続`,
  bundleLater: '後で',
  bundleResume: (open: number) => `セットアップを完了 (${open})`
}
