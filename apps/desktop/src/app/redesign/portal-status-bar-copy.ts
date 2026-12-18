import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

interface StatusBarCopy {
  collapse: string
  open: string
  /** The bar's right-click row that puts dragged chips back in their shipped order. */
  resetOrder: string
  /** Read to a screen reader on a focused chip: how to move it with the keyboard. */
  reorderInstructions: string
}

const copy = {
  en: {
    collapse: 'Collapse status bar',
    open: 'Open status bar',
    resetOrder: 'Reset order',
    reorderInstructions:
      'To move this item, press Space or Enter. Use the arrow keys to move it, Space or Enter to drop it, or Escape to cancel.'
  }
} satisfies { en: StatusBarCopy }

export const portalStatusBarCopy = redesignCopy('portalStatusBar', copy)

export function usePortalStatusBarCopy(): StatusBarCopy {
  const { locale } = useI18n()

  return portalStatusBarCopy(locale)
}
