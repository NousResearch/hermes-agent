import type { BundleSetupTranslations } from './types_bundle_setup'

/** Plugins tab: the per-plugin setup checklist. */
export const ruBundleSetup: BundleSetupTranslations = {
  bundleSetupTitle: (ready: number, total: number) => `Настройка: готово ${ready} из ${total}`,
  bundleSetupPartial: 'Всё, что не зависит от незавершённых пунктов, уже работает. Завершите их, когда удобно.',
  bundleSetupDone: 'Всё, что нужно этому плагину, настроено.',
  bundleNeedReady: 'Готово',
  bundleNeedSignIn: 'Нужен вход',
  bundleNeedBlocked: 'Заблокировано политикой',
  bundleNeedUnknown: 'Проверка…',
  bundleConnect: (app: string) => `Подключить ${app}`,
  bundleLater: 'Позже',
  bundleResume: (open: number) => `Завершить настройку (${open})`
}
