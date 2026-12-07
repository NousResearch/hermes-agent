import { atom, computed } from 'nanostores'

import { isOutsideChatRow } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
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

/** A command queued to run in the embedded terminal. The terminal pane flushes
 *  (and clears) it once its session is live, so a value set before the pane
 *  mounts still runs. Cleared after flush so a later remount can't replay it.
 *  `terminalId` pins it to one tab: without it the ACTIVE tab takes it, and a
 *  tab created in the same tick as the injection is not active in React yet —
 *  the previous tab would eat the command and leave the new one empty. */
export interface TerminalInjection {
  command: string
  terminalId?: string
}

export const $terminalInjection = atom<null | TerminalInjection>(null)

/** Open the terminal pane and run a command in it. Used to disconnect external
 *  (CLI-managed) providers, which Hermes can't clear via the API — the user
 *  sees exactly what runs instead of Hermes silently deleting their creds. */
export const runInTerminal = (command: string) => {
  const trimmed = command.trim()

  if (!trimmed) {
    return
  }

  setTerminalTakeover(true)
  $terminalInjection.set({ command: trimmed })
}
