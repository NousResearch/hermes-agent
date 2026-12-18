/**
 * THE PREVIEW AN AGENT TOOL ACTS ON — one resolution shared by read_preview
 * (preview-reader.ts), drive_preview (the nav / input / script-runner
 * registries) and the preview tour, so a read and the action after it can
 * never land on different tabs.
 *
 * Callers pass the tabs the requesting session may see
 * (`previewTabsFor(owner)`): a background session's agent stays inside its own
 * tabs even while another session holds focus (#73890).
 */

import { findGroup } from '@/components/pane-shell/tree/model'
import { $activeTreeGroup, $hoveredTreeGroup, $layoutTree } from '@/components/pane-shell/tree/store'
import { $rightRailActiveTabId } from '@/store/layout'
import { type PreviewTab, previewTabsFor } from '@/store/preview'
import { explicitOpenBlocksZone, PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import {
  agentLeasedTabId,
  bindAgentLease,
  isPreviewTabHeld,
  isPreviewTabLeasedToOther,
  previewLeaseKey,
  TAKEN_OVER_REASON
} from '@/store/preview-lease'
import type { PreviewOwner } from '@/store/preview-ownership'

function tabIdFromPreviewPane(paneId: string | undefined): null | string {
  if (!paneId?.startsWith(`${PREVIEW_TILE_PREFIX}:`)) {
    return null
  }

  return paneId.slice(PREVIEW_TILE_PREFIX.length + 1)
}

/** Active preview tab in a layout zone, if that tab is still open. */
function openTabInGroup(groupId: null | string, tabs: readonly PreviewTab[]): null | PreviewTab {
  const tree = $layoutTree.get()

  if (!tree || !groupId) {
    return null
  }

  const tabId = tabIdFromPreviewPane(findGroup(tree, groupId)?.active)

  if (!tabId) {
    return null
  }

  return tabs.find(tab => tab.id === tabId) ?? null
}

/**
 * The preview the user is looking at: hovered zone, else focused zone, else
 * the store. A focused zone that is still the pre-open zone does not override
 * an explicit open living in a different group — that is follow()'s clobber,
 * not a look.
 */
export function resolveActivePreviewTab(tabs: readonly PreviewTab[] = previewTabsFor()): null | PreviewTab {
  if (tabs.length === 0) {
    return null
  }

  const hovered = openTabInGroup($hoveredTreeGroup.get(), tabs)

  if (hovered) {
    return hovered
  }

  const focusedId = $activeTreeGroup.get()
  const focused = openTabInGroup(focusedId, tabs)
  const openIds = tabs.map(tab => tab.id)

  if (focused && !explicitOpenBlocksZone(focusedId, openIds)) {
    return focused
  }

  return tabs.find(tab => tab.id === $rightRailActiveTabId.get()) ?? tabs[0] ?? null
}

const LEASED_TAB_CLOSED =
  'The tab you were working in was closed. Open a page with open_preview to continue, or ask the user which tab to use.'

const WORKER_HAS_NO_TAB =
  'You are one of several parallel workers and have no Browser tab of your own yet. Open your page with open_preview first; you can act only in the tab you opened.'

const ALL_TABS_HELD =
  'The user has taken control of the open preview tabs. Ask them to hand one back, or open a new page.'

/** The tab an agent request acts on, or why it may not act. An agent request
 *  (one naming its runtime) keeps the tab its turn first resolved — the
 *  pointer moving elsewhere never redirects it, and a closed or taken-back
 *  tab refuses rather than falling to a sibling. Tabs the user took control
 *  of, and other agents' working tabs, are never resolved fresh; a delegated
 *  worker (a lane) acts only in the tab it opened. Null = nothing open. */
export function resolveAgentPreviewTab(
  owner?: PreviewOwner
): null | { refusal: string; tab?: undefined } | { refusal?: undefined; tab: PreviewTab } {
  const tabs = previewTabsFor(owner)
  const key = previewLeaseKey(owner)
  const leased = agentLeasedTabId(key)

  if (leased) {
    const tab = tabs.find(candidate => candidate.id === leased)

    if (!tab) {
      return { refusal: LEASED_TAB_CLOSED }
    }

    return isPreviewTabHeld(tab.id) ? { refusal: TAKEN_OVER_REASON } : { tab }
  }

  // A delegated worker acts only in the tab it opened: it never borrows the
  // page the user is on, nor a sibling worker's.
  if (owner && typeof owner === 'object' && owner.lane) {
    return { refusal: WORKER_HAS_NO_TAB }
  }

  // Another agent's working tab (a worker's) is never resolved fresh.
  const tab = resolveActivePreviewTab(
    tabs.filter(candidate => !isPreviewTabHeld(candidate.id) && !isPreviewTabLeasedToOther(candidate.id, key))
  )

  if (!tab) {
    return tabs.length > 0 ? { refusal: ALL_TABS_HELD } : null
  }

  if (key) {
    bindAgentLease(key, tab.id)
  }

  return { tab }
}

/** The active preview among the tabs `owner` (a stored id; null = a session
 *  with none yet; omitted = the focused session) may see — for an agent
 *  request, its leased tab (see `resolveAgentPreviewTab`). */
export function activePreviewTabFor(owner?: PreviewOwner): null | PreviewTab {
  return resolveAgentPreviewTab(owner)?.tab ?? null
}
