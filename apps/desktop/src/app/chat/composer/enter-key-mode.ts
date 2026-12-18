import { $composerSendKey, type ComposerSendKey } from '@/store/composer-send-key'

/**
 * What an Enter keydown in the composer means under the chosen send key.
 *
 * - `native`: leave it to the editor (Shift+Enter's own line break).
 * - `newline`: insert a line break.
 * - `submit`: the default Enter path (send; while busy, the busy-input policy).
 * - `queue`: queue the draft while a turn runs; nothing while idle.
 * - `ignore`: swallow it, so no chord sends or queues.
 */
export type ComposerEnterIntent = 'ignore' | 'native' | 'newline' | 'queue' | 'submit'

export interface ComposerEnterChord {
  modKey: boolean
  shiftKey: boolean
}

/** Runs after IME composition, completion acceptance and history navigation have had the key. */
export function resolveComposerEnterIntent(
  sendKey: ComposerSendKey,
  { modKey, shiftKey }: ComposerEnterChord
): ComposerEnterIntent {
  if (shiftKey && !modKey) {
    return 'native'
  }

  if (sendKey === 'none') {
    return modKey ? 'ignore' : 'newline'
  }

  if (sendKey === 'mod+enter') {
    if (!modKey) {
      return 'newline'
    }

    return shiftKey ? 'queue' : 'submit'
  }

  if (!modKey) {
    return 'submit'
  }

  return shiftKey ? 'native' : 'queue'
}

interface EnterKeyEvent {
  ctrlKey: boolean
  metaKey: boolean
  shiftKey: boolean
}

const chordOf = (event: EnterKeyEvent): ComposerEnterChord => ({
  modKey: event.metaKey || event.ctrlKey,
  shiftKey: event.shiftKey
})

/** The intent of an Enter keydown under the send key chosen right now (read at the press). */
export function composerEnterIntent(event: EnterKeyEvent): ComposerEnterIntent {
  return resolveComposerEnterIntent($composerSendKey.get(), chordOf(event))
}

/** A sent message's edit box: `newline`, `submit` (save the edit), or null to leave the key alone.
 *  Blur cancels the edit, so its button is not keyboard-reachable and `none` keeps ⌘/Ctrl+Enter
 *  as the save chord there. */
export function editEnterAction(event: EnterKeyEvent & { key: string }): 'newline' | 'submit' | null {
  if (event.key !== 'Enter') {
    return null
  }

  const sendKey = $composerSendKey.get()
  const intent = resolveComposerEnterIntent(sendKey === 'none' ? 'mod+enter' : sendKey, chordOf(event))

  return intent === 'newline' ? 'newline' : intent === 'submit' || intent === 'queue' ? 'submit' : null
}
