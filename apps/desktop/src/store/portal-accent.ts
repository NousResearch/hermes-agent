/**
 * The redesign's accent colour ("Make it yours", the first-time splash's second step): which colour
 * its brand gesture wears. The redesign's brand belongs to the shell, not the skin (DESIGN.md,
 * Portal design language), so this is a shell choice beside the theme system's light / dark mode,
 * not a skin retint.
 *
 * Saved where the mode is saved: a machine-level UI preference (`lib/ui-preferences/keys.ts`), which
 * is this browser until a visitor has a machine, then shared by every window of it; it moves to the
 * account with the other appearance preferences. Painted by one attribute on `<html>`
 * (`data-portal-accent`, absent for the default blue) that only the redesign's tokens read
 * (`app/redesign/tokens/raw.css`), so classic never changes colour.
 */

import { readableOn } from '@hermes/shared/color'
import { atom, computed } from 'nanostores'

import { persistentAtom } from '@/lib/persisted'
import { ensureContrastOklch } from '@/themes/color'

import { recordIaAction } from './ia-metrics'

/** In the order the swatches show. Blue is the redesign's own brand. */
export const PORTAL_ACCENTS = ['blue', 'violet', 'pink', 'red', 'orange', 'yellow', 'green', 'cyan'] as const

export type PortalAccent = (typeof PORTAL_ACCENTS)[number]

export const PORTAL_ACCENT_KEY = 'hermes.desktop.portalAccent.v1'

const isAccent = (value: string): value is PortalAccent => (PORTAL_ACCENTS as readonly string[]).includes(value)

export function normalizePortalAccentHex(value: string): `#${string}` | null {
  return /^#[0-9a-f]{6}$/i.test(value) ? `#${value.slice(1).toLowerCase()}` : null
}

const parseAccent = (value: string) => (isAccent(value) ? value : normalizePortalAccentHex(value))

export const $portalAccent = persistentAtom<PortalAccent | `#${string}`>(PORTAL_ACCENT_KEY, 'blue', {
  decode: raw => parseAccent(raw) ?? 'blue',
  encode: value => (value === 'blue' ? null : value)
})

const $portalAccentPreview = atom<`#${string}` | null>(null)
const $paintedPortalAccent = computed([$portalAccent, $portalAccentPreview], (saved, preview) => preview ?? saved)

/** Window-local draft: painting it never writes a preference or records a pick. */
export function previewPortalAccent(color: `#${string}` | null): void {
  $portalAccentPreview.set(color === null ? null : normalizePortalAccentHex(color))
}

export function pickPortalAccent(value: string): void {
  const accent = parseAccent(value)
  if (!accent || $portalAccent.get() === accent) {
    return
  }

  $portalAccent.set(accent)
  if (isAccent(accent)) {
    recordIaAction(`ia.theme_pick.color_${accent}`)
  }
}

/** main.tsx, before first render: mirror the accent onto `<html>` and follow every change. */
export function installPortalAccentAttribute(root: HTMLElement = document.documentElement): () => void {
  return $paintedPortalAccent.subscribe(accent => {
    const hex = normalizePortalAccentHex(accent)
    if (hex) {
      const ink = readableOn(hex, ['#000000', '#ffffff'])
      root.style.setProperty('--portal-custom-accent', hex)
      root.style.setProperty('--portal-custom-accent-on', ink)
      // Hover and press move away from the ink, so they cannot lower text contrast.
      root.style.setProperty('--portal-custom-accent-state-pole', ink === '#000000' ? '#ffffff' : '#000000')
      // Allow headroom above the dark panels and below the light panels, including tinted selections.
      root.style.setProperty('--portal-custom-accent-ink-light', ensureContrastOklch(hex, '#d9d9e3', 4.5))
      root.style.setProperty('--portal-custom-accent-ink-dark', ensureContrastOklch(hex, '#3e3e55', 4.5))
      root.dataset.portalAccent = 'custom'
      return
    }

    for (const suffix of ['', '-on', '-ink-light', '-ink-dark', '-state-pole']) {
      root.style.removeProperty(`--portal-custom-accent${suffix}`)
    }
    if (accent === 'blue') {
      delete root.dataset.portalAccent
    } else {
      root.dataset.portalAccent = accent
    }
  })
}
