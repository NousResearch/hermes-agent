import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

export interface StatusBarCopy {
  collapse: string
  open: string
  /** The bar's right-click row that puts dragged chips back in their shipped order. */
  resetOrder: string
  /** Read to a screen reader on a focused chip: how to move it with the keyboard. */
  reorderInstructions: string
}
const en: StatusBarCopy = {
    collapse: 'Collapse status bar',
    open: 'Open status bar',
    resetOrder: 'Reset order',
    reorderInstructions:
      'To move this item, press Space or Enter. Use the arrow keys to move it, Space or Enter to drop it, or Escape to cancel.'
  }
async function loadStatusBarCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<StatusBarCopy> {
  const mod = await import('./portal-status-bar-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const portalStatusBarCopy = redesignCopyLazy('portalStatusBar', en, loadStatusBarCopyLocale)

export function usePortalStatusBarCopy(): StatusBarCopy {
  const { locale } = useI18n()

  return portalStatusBarCopy(locale)
}
