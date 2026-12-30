import { setTerminalTakeover } from '@/app/right-sidebar/store'
import { holdTerminalFocus } from '@/app/right-sidebar/terminal/focus-hold'
import { withoutPaneOverlays } from '@/components/pane-shell'
import { isLayoutNode, type LayoutNode } from '@/components/pane-shell/tree/model'
import { applyLayoutPreset, LAYOUTS_AREA } from '@/components/pane-shell/tree/presets'
import { isNarrowViewport, isPaneVisible, revealTreePane } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'

import { setFileBrowserOpen, setSidebarOpen } from './layout'
import { openReviewFor } from './review'
import { TILE_PANE_PREFIX } from './session-focus'
import { storedSessionIdForRuntimeId } from './session-states'

// Explicit-request pane reveals, keyed to the backend `focus_pane` tool. Each
// entry drives the pane's own reveal path (some are toggle-bound) so a revealed
// pane matches a user-driven open. files/review are workspace-gated — a no-op
// without a project cwd, which is the honest behavior. `requester` is the asking chat's composer
// target ('main' or 'tile:<id>'), null when no chat asked (the tour).
const PANE_REVEALERS: Record<string, (requester: null | string) => void> = {
  chat: () => revealTreePane('workspace'),
  files: () => setFileBrowserOpen(true),
  review: requester => openReviewFor(requester),
  sessions: () => setSidebarOpen(true),
  terminal: () => setTerminalTakeover(true)
}

// The store setters above are same-value no-ops: `$open` already reads true
// while the pane sits in a zone the user minimized from its chevron, so the
// listener never fires and the tool reported success over an invisible pane
// (#106009). An explicit reveal also un-minimizes and fronts the tree pane.
const TREE_PANE_OF: Record<string, string> = {
  files: 'files',
  review: 'review',
  sessions: 'sessions',
  terminal: 'terminal'
}

/** Reveal a desktop pane by name for `requester` (see PANE_REVEALERS). Returns false for an
 *  unknown pane. */
export function revealDesktopPane(pane: string, requester: null | string = null): boolean {
  const reveal = PANE_REVEALERS[pane]

  if (!reveal) {
    return false
  }

  reveal(requester)

  const treePane = TREE_PANE_OF[pane]

  if (treePane) {
    revealTreePane(treePane)
  }

  return true
}

/** The agent's focus_pane call, from the chat that made it. Only a chat on screen may move focus
 *  (a background turn never does): the main chat's session, or a split tile the user can see, in
 *  which case the pane opens for that tile (Review on its repo, shipping to its composer). In a narrow
 *  window it becomes a tab of the side sheet, which only the user opens. */
export function revealDesktopPaneForSession(pane: string, runtimeId: null | string, isActive: boolean): void {
  // The terminal stays docked beside the chat there, and must not take the caret from the message.
  if (pane === 'terminal' && isNarrowViewport()) {
    holdTerminalFocus()
  }

  if (isActive) {
    withoutPaneOverlays(() => revealDesktopPane(pane, 'main'))

    return
  }

  const tile = runtimeId ? storedSessionIdForRuntimeId(runtimeId) : null

  if (tile && isPaneVisible(`${TILE_PANE_PREFIX}${tile}`)) {
    withoutPaneOverlays(() => revealDesktopPane(pane, `tile:${tile}`))
  }
}

// Elite is the terminal deck with the tools its card names open. The preset itself rests them, so the
// same deck picked in Settings stays quiet; a pick from the layout card or set_theme shows the difference.
const PICK_OPENS = new Map<string, readonly string[]>([['terminal-deck', ['terminal', 'files']]])

/** The panes a layout pick opens beyond its preset's resting set. */
export const layoutPickOpens = (preset: string): readonly string[] => PICK_OPENS.get(preset) ?? []

/** Open the panes `layoutPickOpens` names for `preset`. */
export function openLayoutPickPanes(preset: string): void {
  for (const pane of layoutPickOpens(preset)) {
    revealDesktopPane(pane)
  }
}

/** Apply a layout preset by id, resolved against the layouts contribution
 *  registry — the SAME list the layout picker renders, so core presets
 *  (default/focus/terminal-deck/quad), plugin presets, and user-saved presets
 *  are all addressable by the backend `set_theme` tool. Returns false for
 *  an unknown id. */
export function applyDesktopLayoutPreset(preset: string): boolean {
  if (!preset) {
    return false
  }

  const entry = registry
    .getArea(LAYOUTS_AREA)
    .find(candidate => candidate.id === preset && isLayoutNode(candidate.data))

  if (!entry) {
    return false
  }

  applyLayoutPreset(entry.id, entry.data as LayoutNode)

  return true
}
