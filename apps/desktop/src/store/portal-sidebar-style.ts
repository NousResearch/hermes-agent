/**
 * The redesign's chat sidebar look: `cards` (the default, Figma's two-line agent cards), `slim`
 * (one-line 36px cards) or `rows` (28px cards and 32px chats). Slim and rows also put each agent's
 * chat count in one right-hand column and fold away chrome that repeats what the sidebar already
 * shows (the filter button behind search, the "Connected" label beside its dot). Saved and painted
 * like ./portal-density.ts: a machine-level UI preference (`lib/ui-preferences/keys.ts`) mirrored as
 * `data-portal-sidebar` on `<html>` (absent at the default), read by `app/redesign/tokens/sidebar.css`
 * and `app/chat/sidebar/portal/portal-sidebar.css`.
 */

import { persistentAtom } from '@/lib/persisted'

export const PORTAL_SIDEBAR_STYLES = ['cards', 'slim', 'rows'] as const

export type PortalSidebarStyle = (typeof PORTAL_SIDEBAR_STYLES)[number]

export const $portalSidebarStyle = persistentAtom<PortalSidebarStyle>('hermes.desktop.portalSidebarStyle.v1', 'cards', {
  decode: raw => (raw === 'slim' || raw === 'rows' ? raw : 'cards'),
  encode: value => (value === 'cards' ? null : value)
})

export function setPortalSidebarStyle(style: PortalSidebarStyle): void {
  $portalSidebarStyle.set(style)
}

/** Slim and rows: one-line cards with a bare count, and the chrome the cards repeat folded away. */
export function isCondensedSidebarStyle(style: PortalSidebarStyle): boolean {
  return style !== 'cards'
}

/** main.tsx, before first render: mirror the choice onto `<html>` and follow every change. */
export function installPortalSidebarStyleAttribute(root: HTMLElement = document.documentElement): () => void {
  return $portalSidebarStyle.subscribe(style => {
    if (style === 'cards') {
      delete root.dataset.portalSidebar
    } else {
      root.dataset.portalSidebar = style
    }
  })
}
