import { atom, computed } from 'nanostores'
import type { ReactNode } from 'react'

import type { ContextUsageCategory } from '@/types/hermes'

import { $lastApprovalContentPane } from './session-focus'

export interface MemberContextUsage {
  cache_hit_pct?: number | null
  context_used: number
  context_max: number
  context_estimated: boolean
  categories?: ContextUsageCategory[]
  version: string
}

export interface MemberContext {
  id: string
  profile: string
  name: string
  read?: () => Promise<MemberContextUsage | null>
  compress?: (version: string) => Promise<boolean>
}

/** Plugin-agnostic Overview side-panel contribution: lets any main-area plugin workspace (such as
 *  a group chat) render its Overview inside the shared Overview pane without core importing any
 *  specific plugin. */
export interface OverviewContribution {
  /** Stable identity key for this contribution. */
  key: string
  /** Main-tab workspace pane id when mounted in a main tab; omitted for in-panel fallback. */
  paneId?: string
  /** Usage and actions bound by the workspace, independent of the selected chat. */
  memberContext?: {
    name: string
    epoch?: number
    sequence?: number
    busy: boolean
    members: MemberContext[]
  }
  /** Renders the contribution inside the Overview pane slot. */
  render: () => ReactNode
}

/** Live Overview contributions keyed by `OverviewContribution.key`. */
export const $overviewContributions = atom<Record<string, OverviewContribution>>({})

export function publishOverviewContribution(entry: OverviewContribution): void {
  $overviewContributions.set({ ...$overviewContributions.get(), [entry.key]: entry })
}

export function unpublishOverviewContribution(key: string): void {
  const current = $overviewContributions.get()

  if (!(key in current)) {
    return
  }

  const next = { ...current }
  delete next[key]
  $overviewContributions.set(next)
}

/** Which registered contribution owns the shared Overview pane for the focused main content pane,
 *  or null when the built-in single-agent Overview should render. */
export function resolveActiveOverviewContribution(
  contributions: Record<string, OverviewContribution>,
  contentPane: null | string
): OverviewContribution | null {
  const entries = Object.values(contributions)

  if (entries.length === 0) {
    return null
  }

  if (contentPane) {
    const exact = entries.find(entry => entry.paneId === contentPane)

    if (exact) {
      return exact
    }

    // Another main content pane holds focus: only an in-panel fallback (no paneId) may claim
    // Overview, never a main-tab contribution parked in an unfocused split.
    return entries.find(entry => !entry.paneId) ?? null
  }

  // No layout-tree content focus yet (in-panel fallback or standalone mount).
  return entries[0] ?? null
}

/** Reactive active Overview contribution matching the currently focused main content pane. */
export const $activeOverviewContribution = computed(
  [$overviewContributions, $lastApprovalContentPane],
  (contributions, contentPane) => resolveActiveOverviewContribution(contributions, contentPane)
)
