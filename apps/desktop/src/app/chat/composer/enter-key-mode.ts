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

/** A sent message's edit box under the send key: `newline`, `submit` (resend the edit, which rewinds and
 *  reruns the turn), `ignore` (swallow), or null to leave the key to the editor. Under `none` no chord
 *  resends; the edit's own Send button (Tab reaches it) does. The default mode keeps main's
 *  Cmd/Ctrl+Enter resend; the queue chord of `mod+enter` has nothing to queue here, so it is swallowed. */
export function editEnterAction(event: EnterKeyEvent & { key: string }): 'ignore' | 'newline' | 'submit' | null {
  if (event.key !== 'Enter') {
    return null
  }

  const sendKey = $composerSendKey.get()
  const intent = resolveComposerEnterIntent(sendKey, chordOf(event))

  if (intent === 'queue') {
    return sendKey === 'enter' ? 'submit' : 'ignore'
  }

  return intent === 'native' ? null : intent
}

/** Runs the edit box's Enter action; true when it took the key. */
export function handleEditEnter(
  event: EnterKeyEvent & { key: string; preventDefault: () => void },
  run: { newline: () => void; submit: () => void }
): boolean {
  const action = editEnterAction(event)

  if (!action) {
    return false
  }

  event.preventDefault()

  if (action !== 'ignore') {
    run[action]()
  }

  return true
}

/** Whether a keyboard chord may send right now: `none` leaves sending to the Send button alone. */
export const keyboardMaySend = () => $composerSendKey.get() !== 'none'
