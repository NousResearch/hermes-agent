import { NEW_CHAT_ROUTE } from '@/app/routes'
import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import { $layoutTree, isStripTabHidden, setStripTabHidden, shownPanesInGroup } from '@/components/pane-shell/tree/store'
import { $activeProfile } from '@/store/profile'
import { getRememberedRoute } from '@/store/session'
import { $portalShell } from '@/store/shell-variant'

/**
 * Boot policy for the workspace pane's strip tab.
 *
 * The pane itself can never leave the tree — the layout normalizer re-adds it —
 * so an empty workspace tab parked behind restored session tabs is hidden
 * instead. Hide is persisted (`hiddenStripTabs`) and `revealTreePane` clears
 * it, which keeps this reversible: a new chat or a page route brings the tab
 * straight back, and a session route that restores into the pane un-hides it.
 *
 * Tiles register after hydration and may already have registered before this
 * runs, so retry briefly until the zone paints another tab, then settle once.
 */
export function installParkedWorkspaceTabSweep(): void {
  if (import.meta.env.MODE === 'test') {
    return
  }

  let ticks = 0

  const settle = () => {
    if (sweep() || ++ticks > 40) {
      return
    }

    setTimeout(settle, 250)
  }

  settle()
}

function sweep(): boolean {
  if (!$portalShell.get()) {
    return true
  }

  // The window's URL is the packaged index.html; the route the app restores
  // lives in this per-profile record, not in location. Any route other than a
  // bare new chat may be rendered inside the workspace, so that tab is not
  // chrome: clear a hide left over from an earlier blank boot and keep it
  // visible.
  const remembered = (getRememberedRoute($activeProfile.get()) ?? '').trim()

  if (remembered !== '' && remembered !== NEW_CHAT_ROUTE) {
    if (isStripTabHidden('workspace')) {
      setStripTabHidden('workspace', false)
    }

    return true
  }

  const tree = $layoutTree.get()

  if (!tree) {
    return false
  }

  const group = findGroupOfPane(tree, 'workspace')

  if (!group) {
    return true
  }

  // Tiles may still be registering; decide only once the zone paints another
  // tab. The setter itself refuses to hide a zone's last tab, so a lone
  // workspace surface is never left stranded.
  if (shownPanesInGroup(group).length <= 1) {
    return false
  }

  if (group.active !== 'workspace') {
    setStripTabHidden('workspace', true)
  }

  return true
}
