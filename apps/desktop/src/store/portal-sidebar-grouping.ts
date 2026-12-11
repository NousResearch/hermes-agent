/**
 * Per-agent session grouping in the redesigned (Portal) sidebar.
 *
 * Portal keeps its Machine → Agent hierarchy and lets the user choose how chats
 * inside each agent are grouped: by Project (the default), by Date, by Status,
 * or None (a flat list). Stored as a machine-level UI preference
 * (`lib/ui-preferences/keys.ts`) so Desktop and Webapp stay in sync while
 * leaving Classic's `$sidebarGrouping` untouched.
 */

import { persistentAtom } from '@/lib/persisted'

export const PORTAL_SIDEBAR_GROUPINGS = ['project', 'date', 'status', 'none'] as const

export type PortalSidebarGrouping = (typeof PORTAL_SIDEBAR_GROUPINGS)[number]

export const DEFAULT_PORTAL_SIDEBAR_GROUPING: PortalSidebarGrouping = 'project'

export const PORTAL_SIDEBAR_GROUPING_STORAGE_KEY = 'hermes.desktop.portalSidebarGrouping.v1'

function isPortalSidebarGrouping(value: unknown): value is PortalSidebarGrouping {
  return typeof value === 'string' && (PORTAL_SIDEBAR_GROUPINGS as readonly string[]).includes(value)
}

export const $portalSidebarGrouping = persistentAtom<PortalSidebarGrouping>(
  PORTAL_SIDEBAR_GROUPING_STORAGE_KEY,
  DEFAULT_PORTAL_SIDEBAR_GROUPING,
  {
    decode: raw => (isPortalSidebarGrouping(raw) ? raw : DEFAULT_PORTAL_SIDEBAR_GROUPING),
    encode: value => (value === DEFAULT_PORTAL_SIDEBAR_GROUPING ? null : value)
  }
)

export function setPortalSidebarGrouping(grouping: PortalSidebarGrouping): void {
  $portalSidebarGrouping.set(grouping)
}

export function cyclePortalSidebarGrouping(): void {
  const index = PORTAL_SIDEBAR_GROUPINGS.indexOf($portalSidebarGrouping.get())

  setPortalSidebarGrouping(PORTAL_SIDEBAR_GROUPINGS[(index + 1) % PORTAL_SIDEBAR_GROUPINGS.length])
}
