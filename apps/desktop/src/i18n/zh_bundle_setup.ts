import type { BundleSetupTranslations } from './types_bundle_setup'

/** Plugins tab: the per-plugin setup checklist. */
export const zhBundleSetup: BundleSetupTranslations = {
  bundleSetupTitle: (ready: number, total: number) => `设置：已就绪 ${ready}/${total}`,
  bundleSetupPartial: '不依赖未完成项目的功能现在即可使用。剩下的随时可以完成。',
  bundleSetupDone: '此插件所需的一切均已设置。',
  bundleNeedReady: '就绪',
  bundleNeedSignIn: '需要登录',
  bundleNeedBlocked: '被策略阻止',
  bundleNeedUnknown: '检查中…',
  bundleConnect: (app: string) => `连接 ${app}`,
  bundleLater: '稍后',
  bundleResume: (open: number) => `完成设置（${open}）`
}
