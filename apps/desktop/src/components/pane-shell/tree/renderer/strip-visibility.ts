/**
 * Does this zone show its tab strip? One resolver, one precedence order, so
 * every caller gets the same answer and the rule can be read in one place.
 *
 * The decision used to be an inline expression in TreeGroup fed by a flag four
 * other code paths also wrote to, which is how a zone could end up with no
 * strip, no tab, no ✕ and no menu to get any of them back. The ladder below is
 * the whole policy; nothing outside `mode` is persisted, so a zone's chrome is
 * a function of what it currently holds plus one deliberate choice.
 */

import type { Contribution } from '@/contrib/types'
import { effectiveTabStripMode } from '@/store/tabstrip-prefs'

import { resolveRememberedActivePane } from '../../workspace-scope'
import type { TabStripMode } from '../model'

import { paneChrome } from './track-model'

export interface DisplayedGroupPanesOptions {
  hiddenPanes: ReadonlySet<string>
  memoryKey?: string
  narrow: boolean
  paneFor: (id: string) => Contribution | undefined
  revealsHidden?: boolean
  routeCollapsed?: ReadonlySet<string>
}

/** Shared displayed-pane and active-pane calculation for `TreeGroup`, `store.ts`,
 *  and `ShellMenuItems`. Callers pass `routeCollapsed` explicitly when off-route
 *  collapsed zones should drop out (store / shell menu) and omit it when panes
 *  must remain mounted inside a hidden zone (`TreeGroup`). */
export function resolveDisplayedGroupPanes(
  group: { active?: string; panes: readonly string[] },
  { hiddenPanes, memoryKey, narrow, paneFor, revealsHidden = false, routeCollapsed }: DisplayedGroupPanesOptions
): { activeId: string; shown: string[] } {
  const shown = group.panes.filter(id => {
    const pane = paneFor(id)

    return (
      Boolean(pane) &&
      (revealsHidden || !hiddenPanes.has(id)) &&
      !routeCollapsed?.has(id) &&
      !(narrow && paneChrome(pane).collapsible)
    )
  })

  const activeId =
    group.active && shown.includes(group.active)
      ? group.active
      : ((memoryKey ? resolveRememberedActivePane(memoryKey, shown) : undefined) ?? shown[0] ?? '')

  return { activeId, shown }
}

export interface StripPane {
  /** A tool panel (terminal / logs) that collapses rather than closes. */
  collapsePane: boolean
  /** Contribution placement — `'main'` marks a docked tile (session, page,
   *  preview) as opposed to standing side chrome. */
  placement?: string
  /** Panes that never leave the tree (the workspace). */
  uncloseable?: boolean
}

export interface StripZone {
  /** The ACTIVE pane declines to be tabbed (a full-page view). */
  headerVeto?: boolean
  /** The zone's standing choice; undefined = auto. */
  mode?: TabStripMode
  /** Panes currently rendered as chips — chrome-hidden and narrow-collapsed
   *  panes are already filtered out. */
  shown: readonly StripPane[]
}

/**
 * A pane is STRANDED without a strip when the strip is the only thing carrying
 * its handle: a lone main tile needs its ✕ and +, a lone tool panel needs a
 * chip to grab. The workspace cannot leave the tree, but Close still empties
 * it to a draft and + still opens a tab — chromeless is a dead zone for those
 * handles. Hide-only chrome (sessions / Bots) is different: the panes stay,
 * Show/Hide is a separate verb, and a hidden strip comes back via ⌘⌥T.
 * Treating side chrome as stranded at any count made Hide tabs a silent no-op
 * on the sessions sidebar.
 *
 * This outranks an explicit `never` on purpose. "Hide the strip" is a request
 * about chrome, never a request to make a surface unreachable, and a zone that
 * answers no gesture at all is not a state any setting should be able to
 * produce. Hiding still works everywhere it cannot trap you.
 *
 * IT IS THE LAST HANDLE THAT IS PROTECTED, NOT THE PRESENCE OF TABS. A stack
 * of two or more answers tab cycling and ⌘1…⌘9, so hiding its strip costs
 * chrome and no handle. Scoping the tile and tool-panel rungs to a LONE pane is
 * what keeps "Hide tabs" a working command in the zone that actually
 * accumulates tabs: unscoped, one session tab in main pinned the strip on and
 * both the menu row and ⌘⌥T became silent no-ops.
 */
function stranded(shown: readonly StripPane[]): boolean {
  if (shown.length !== 1) {
    return false
  }

  const [only] = shown

  return only.collapsePane || only.placement === 'main'
}

export function resolveTabStripVisible(zone: StripZone): boolean {
  if (zone.shown.length === 0) {
    return false
  }

  // A page is not a tab-able surface. Contextual and self-lifting: the strip
  // returns with the chat, so it is resolved ahead of any stored choice and
  // never written down.
  if (zone.headerVeto) {
    return false
  }

  if (stranded(zone.shown)) {
    return true
  }

  if (zone.mode) {
    return zone.mode === 'always'
  }

  // Auto: two or more panes need a strip to switch between them. A lone main
  // tile never reaches here (it is stranded above), so what is left alone is
  // standing side chrome, which goes without.
  return zone.shown.length > 1
}

export interface TabStripZone {
  /** The zone's ACTIVE pane. */
  active: string
  isCollapsePane: (id: string) => boolean
  /** The zone's own choice, before the app default applies. */
  mode: TabStripMode | undefined
  paneFor: (id: string) => Contribution | undefined
  /** Panes currently rendered as chips. */
  shown: readonly string[]
}

const stripPanes = (zone: Omit<TabStripZone, 'mode'>): StripPane[] =>
  zone.shown.map(id => {
    const chrome = paneChrome(zone.paneFor(id))

    return {
      collapsePane: zone.isCollapsePane(id),
      placement: chrome.placement,
      uncloseable: chrome.uncloseable
    }
  })

/** The strip stays whatever the zone's choice, so Hide tabs must not be offered or stored here. */
export const tabStripPinnedForZone = (zone: Omit<TabStripZone, 'mode'>): boolean => stranded(stripPanes(zone))

/**
 * Resolve a zone straight from what the layout knows about it. Both callers —
 * TreeGroup from its render inputs, the store from the registry — go through
 * here, so neither can drift on which chrome flags feed the answer or forget to
 * fold in the app-wide default.
 */
export function tabStripVisibleForZone(zone: TabStripZone): boolean {
  return resolveTabStripVisible({
    headerVeto: paneChrome(zone.paneFor(zone.active)).headerVeto,
    mode: effectiveTabStripMode(zone.mode),
    shown: stripPanes(zone)
  })
}
