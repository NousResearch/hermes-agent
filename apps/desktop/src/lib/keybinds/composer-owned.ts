import { isRedoShortcut, isUndoShortcut } from '@/app/chat/composer/undo-history'

import { KEYBIND_READONLY, keybindAction, keybindActionAvailable } from './actions'
import { isSendQueuedShortcut } from './chords'
import { actionAllowedInInput, canonicalizeCombo, IS_MAC } from './combo'

// Keys the message box uses before it looks at these shortcuts: history, scrolling, cancel, and the
// editing keys (delete, undo, clipboard, select all).
const EDITOR_KEYS = new Set(['escape', 'up', 'down', 'pageup', 'pagedown', 'backspace', 'delete', 'capslock'])
const EDITING_COMBOS = new Set(['mod+a', 'mod+c', 'mod+v', 'mod+shift+v', 'mod+x', 'mod+y', 'mod+z', 'mod+shift+z'])

export const isComposerOwned = (id: string) => keybindAction(id)?.ownedBy === 'composer'

/** A message-box shortcut needs Cmd, Ctrl or Alt, so Enter, Shift+Enter and typing stay as they are.
 *  On macOS Option types a character, except with Enter. */
export function composerComboAllowed(combo: string): boolean {
  const key = canonicalizeCombo(combo)
  const parts = key.split('+')
  const base = parts.pop() ?? ''
  const primary = parts.includes('mod') || parts.includes('ctrl')
  const modified = primary || (parts.includes('alt') && (!IS_MAC || base === 'enter'))

  const [mod, ctrl, altKey, shiftKey] = ['mod', 'ctrl', 'alt', 'shift'].map(part => parts.includes(part))
  const press = { altKey, ctrlKey: IS_MAC ? ctrl : mod, key: base, metaKey: IS_MAC && mod, shiftKey }
  // The editor's own rules for the chords it takes first, whichever of Cmd and Ctrl is held.
  const taken = [isUndoShortcut, isRedoShortcut, isSendQueuedShortcut].some(owns => owns(press))

  return modified && !taken && !EDITOR_KEYS.has(base) && !EDITING_COMBOS.has(key)
}

/** The action a focused message box gives `combo` to, in the dispatcher's order. */
export function composerOwnedWinner(combo: string, ids: readonly string[]): string | undefined {
  for (const id of ids) {
    if (isComposerOwned(id)) {
      return composerComboAllowed(combo) ? id : undefined
    }

    if (keybindActionAvailable(id) && !keybindAction(id)?.passthrough && actionAllowedInInput(id, combo, true)) {
      return undefined
    }
  }

  return undefined
}

/** The actions the global dispatcher may run. In the message box a shortcut of its own ends the list. */
export function dispatchableActions(ids: string[], inMessageBox: boolean): string[] {
  const owned = ids.findIndex(isComposerOwned)

  if (owned < 0) {
    return ids
  }

  return inMessageBox ? ids.slice(0, owned) : ids.filter(id => !isComposerOwned(id))
}

/** Fixed message-box shortcuts on `combo`. */
export const fixedComposerClashes = (id: string, combo: string): string[] =>
  isComposerOwned(id)
    ? KEYBIND_READONLY.filter(
        row => row.category === 'composer' && row.keys.some(key => canonicalizeCombo(key) === canonicalizeCombo(combo))
      ).map(row => row.id)
    : []
