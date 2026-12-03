/**
 * The redesign's accent colour ("Make it yours", the first-time splash's second step): which colour
 * its brand gesture wears. The shell owns the presets. Choosing the theme accent lets the active
 * theme paint the same controls without changing the theme itself.
 *
 * Saved where the mode is saved: a machine-level UI preference (`lib/ui-preferences/keys.ts`), which
 * is this browser until a visitor has a machine, then shared by every window of it; it moves to the
 * account with the other appearance preferences. Painted by one attribute on `<html>`
 * (`data-portal-accent`, absent for the default blue) that only the redesign's tokens read
 * (`app/redesign/tokens/raw.css`), so classic never changes colour.
 */

import { persistentAtom } from '@/lib/persisted'

import { recordIaAction } from './ia-metrics'

/** In the order the swatches show. Blue is the redesign's own brand. */
export const PORTAL_ACCENTS = ['blue', 'violet', 'pink', 'red', 'orange', 'yellow', 'green', 'cyan'] as const

export type PortalAccent = (typeof PORTAL_ACCENTS)[number]
export const PORTAL_ACCENT_CHOICES = [...PORTAL_ACCENTS, 'theme'] as const
export type PortalAccentChoice = (typeof PORTAL_ACCENT_CHOICES)[number]

export const PORTAL_ACCENT_KEY = 'hermes.desktop.portalAccent.v1'

const isAccentChoice = (value: string): value is PortalAccentChoice =>
  (PORTAL_ACCENT_CHOICES as readonly string[]).includes(value)

export const $portalAccent = persistentAtom<PortalAccentChoice>(PORTAL_ACCENT_KEY, 'blue', {
  decode: raw => (isAccentChoice(raw) ? raw : 'blue'),
  encode: value => (value === 'blue' ? null : value)
})

export function pickPortalAccent(accent: PortalAccentChoice): void {
  if ($portalAccent.get() === accent) {
    return
  }

  $portalAccent.set(accent)

  if (accent !== 'theme') {
    recordIaAction(`ia.theme_pick.color_${accent}`)
  }
}

/** main.tsx, before first render: mirror the accent onto `<html>` and follow every change. */
export function installPortalAccentAttribute(root: HTMLElement = document.documentElement): () => void {
  return $portalAccent.subscribe(accent => {
    if (accent === 'blue') {
      delete root.dataset.portalAccent
    } else {
      root.dataset.portalAccent = accent
    }
  })
}
