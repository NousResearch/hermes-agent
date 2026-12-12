/**
 * Chat transcript + composer reading width in the redesign: narrow (704px), comfortable (960px
 * default), wide (1200px), or full (100% of stage width). Mirrors onto `<html data-portal-reading-width>`
 * just like `./portal-density.ts`.
 */

import { persistentAtom } from '@/lib/persisted'

export const PORTAL_READING_WIDTHS = ['narrow', 'comfortable', 'wide', 'full'] as const

export type PortalReadingWidth = (typeof PORTAL_READING_WIDTHS)[number]

export const $portalReadingWidth = persistentAtom<PortalReadingWidth>(
  'hermes.desktop.portalReadingWidth.v1',
  'comfortable',
  {
    decode: raw => (raw === 'narrow' || raw === 'wide' || raw === 'full' ? raw : 'comfortable'),
    encode: value => (value === 'comfortable' ? null : value)
  }
)

export function setPortalReadingWidth(width: PortalReadingWidth): void {
  $portalReadingWidth.set(width)
}

/** Mirror the reading-width choice onto `<html>` and follow every change. */
export function installPortalReadingWidthAttribute(root: HTMLElement = document.documentElement): () => void {
  return $portalReadingWidth.subscribe(width => {
    if (width === 'comfortable') {
      delete root.dataset.portalReadingWidth
    } else {
      root.dataset.portalReadingWidth = width
    }
  })
}
