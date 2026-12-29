import { atom, computed } from 'nanostores'

import { isOutsideChatRow } from '@/components/pane-shell/tree/model'
import { $layoutTree, $paneVisible } from '@/components/pane-shell/tree/store'
import { persistBoolean, storedBoolean } from '@/lib/storage'
import { $showsAdvancedChrome, modeBound } from '@/store/interface-mode'
import { $portalShell } from '@/store/shell-variant'

const TAKEOVER_KEY = 'hermes.desktop.terminalTakeover'

// Simple mode rests the terminal closed without touching this preference; ⌃`
// still brings it up for the session.
const $terminalTakeoverPref = atom(storedBoolean(TAKEOVER_KEY, false))

$terminalTakeoverPref.subscribe(active => persistBoolean(TAKEOVER_KEY, active))

export const $terminalTakeover = modeBound('terminalOpen', $terminalTakeoverPref, active =>
  $terminalTakeoverPref.set(active)
)

// Keep the collapsed bottom restore rail visible in Redesigned UI when terminal owns a dedicated band outside the chat row.
export const $terminalCollapsedRail = computed(
  [$showsAdvancedChrome, $portalShell, $layoutTree],
  (advanced, redesigned, tree) => advanced && (!redesigned || isOutsideChatRow(tree, 'terminal'))
)

export const setTerminalTakeover = (active: boolean) => $terminalTakeover.set(active)

/** Whether the terminal pane is ACTUALLY on screen: the layout tree's answer
 *  (zone un-minimized, its tab holding the stack's active slot, no ancestor
 *  side collapsed, not dismissed) rather than the toggle preference. The
 *  takeover store stays true behind a stacked sibling tab or a minimized zone,
 *  so anything that must not act on a hidden pane — auto-surfacing agent
 *  background jobs — reads this instead. Classic still requires the takeover
 *  bit: fronting the pane through its tab strip activates the tree without
 *  writing that store, while the persistent overlay keys off the store. */
export const $terminalPaneVisible = computed(
  [$paneVisible('terminal'), $portalShell, $terminalTakeover],
  (visible, portal, takeover) => visible && (portal || takeover)
)

/** A command queued to run in one embedded terminal tab. That tab flushes (and clears) it once
 *  its session is live, so a value set before the pane mounts still runs. Cleared after flush so
 *  a later remount can't replay it. Queue it with `runInTerminal`, which picks the tab. */
export interface TerminalInjection {
  command: string
  /** The tab that runs it: on the command's own machine. */
  terminalId: string
}

export const $terminalInjection = atom<null | TerminalInjection>(null)
