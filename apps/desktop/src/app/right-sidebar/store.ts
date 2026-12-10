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

export const setTerminalTakeover = (active: boolean) => $terminalTakeover.set(active)

const TERMINAL_ENABLED_KEY = 'hermes.desktop.terminalEnabled.v1'

// "Show terminal" in Settings › Window & layout. On by default so an untouched install keeps the
// embedded terminal; off removes the pane, its statusbar pill, its keybind/palette toggles and its
// layout slot in every mode and preset (people who live in their own terminal app asked for that).
const $terminalEnabledPref = atom(storedBoolean(TERMINAL_ENABLED_KEY, true))

// listen, not subscribe: an untouched install never writes the record.
$terminalEnabledPref.listen(enabled => persistBoolean(TERMINAL_ENABLED_KEY, enabled))

/** A session-only exception to "Show terminal" off: a flow that must show the user a command
 *  (runInTerminal) still brings the terminal up. Not persisted, so the next boot honours the setting. */
const $terminalSummoned = atom(false)

export const $terminalEnabled = computed($terminalEnabledPref, enabled => enabled)

export function setTerminalEnabled(enabled: boolean) {
  $terminalSummoned.set(false)
  $terminalEnabledPref.set(enabled)

  if (!enabled) {
    setTerminalTakeover(false)
  }
}

/** Whether the terminal pane exists at all: the setting, or an explicit summon this session. */
export const $terminalAvailable = computed(
  [$terminalEnabledPref, $terminalSummoned],
  (enabled, summoned) => enabled || summoned
)

export const isTerminalAvailable = () => $terminalAvailable.get()

// Keep the collapsed bottom restore rail visible in Redesigned UI when terminal owns a dedicated band outside the chat row.
// No rail at all while "Show terminal" is off: there is nothing to restore.
export const $terminalCollapsedRail = computed(
  [$showsAdvancedChrome, $portalShell, $layoutTree, $terminalAvailable],
  (advanced, redesigned, tree, available) =>
    available && advanced && (!redesigned || isOutsideChatRow(tree, 'terminal'))
)

/** A command queued to run in the embedded terminal. The terminal pane flushes
 *  (and clears) it once its session is live, so a value set before the pane
 *  mounts still runs. Cleared after flush so a later remount can't replay it. */
export const $terminalInjection = atom<null | string>(null)

/** Open the terminal pane and run a command in it. Used to disconnect external
 *  (CLI-managed) providers, which Hermes can't clear via the API — the user
 *  sees exactly what runs instead of Hermes silently deleting their creds. */
export const runInTerminal = (command: string) => {
  const trimmed = command.trim()

  if (!trimmed) {
    return
  }

  if (!$terminalEnabledPref.get()) {
    $terminalSummoned.set(true)
  }

  setTerminalTakeover(true)
  $terminalInjection.set(trimmed)
}
