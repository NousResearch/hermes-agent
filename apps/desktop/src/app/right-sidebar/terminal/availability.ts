import { $terminalAvailable } from '@/app/right-sidebar/store'
import { allPaneIds, type LayoutNode } from '@/components/pane-shell/tree/model'
import { $layoutTree, removeTreePane } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import type { Contribution } from '@/contrib/types'

import { terminalPaletteToggle } from './reveal-focus'

const TERMINAL_PANE_ID = 'terminal'

const hasTerminal = (tree: LayoutNode | null) => Boolean(tree && allPaneIds(tree).includes(TERMINAL_PANE_ID))

/**
 * "Show terminal" (Settings › Window & layout). The terminal pane and its ⌘K row exist in the
 * registry only while the terminal is available, the same way logs is summon-only: an unregistered
 * pane has no tab and nothing for pane adoption to bring back.
 *
 * Unregistering alone is not enough. A preset tree that names the terminal (Focus, Classic, a
 * plugin's preset, a persisted arrangement from before the switch) would still carve out its slot,
 * and the renderer would draw an empty zone. So while the terminal is unavailable, any tree that
 * gains a `terminal` leaf has it removed again.
 *
 * `terminalPane(portal)` returns the pane contribution for the current shell (its sizing differs).
 * Returns a disposer for tests.
 */
export function bindTerminalAvailability(
  terminalPane: (portal: boolean) => Contribution,
  $portal: { get(): boolean; listen(fn: (portal: boolean) => void): () => void }
): () => void {
  let unregister: (() => void) | null = null

  const sweep = () => {
    // Guarded: removePane rebuilds the tree even for an absent pane, and a no-op sweep would
    // commit (and persist) a fresh identical tree.
    if (!$terminalAvailable.get() && hasTerminal($layoutTree.get())) {
      removeTreePane(TERMINAL_PANE_ID)
    }
  }

  const sync = () => {
    if ($terminalAvailable.get()) {
      // Re-registering by id replaces in place (no remove/add flicker on a shell switch); the
      // newest disposer covers the same ids.
      unregister = registry.registerMany([terminalPane($portal.get()), terminalPaletteToggle])

      return
    }

    unregister?.()
    unregister = null
    sweep()
  }

  sync()

  const stops = [$terminalAvailable.listen(sync), $portal.listen(sync), $layoutTree.listen(sweep)]

  return () => {
    stops.forEach(stop => stop())
    unregister?.()
    unregister = null
  }
}
