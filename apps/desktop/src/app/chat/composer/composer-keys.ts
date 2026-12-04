import { deferImeSettleKeydown, type ImeSettleKeydown } from './ime-settle'

/** What the composer's keydown handler knows about an IME at the moment a key
 *  arrives. `composing` is passed as the ref (not its value) because the gate
 *  has to *heal* a stale flag, not just read it. */
export type CompositionGate = ImeSettleKeydown & {
  /** Our composition flag (set by compositionstart/end and the self-heal). */
  composing: { current: boolean }
  /** Chromium's own stamp on this keydown. */
  isComposing: boolean
  /** Legacy VK_PROCESSKEY: the Enter that commits a preedit, after the flag
   *  has already dropped. */
  keyCode: number
  /** The IME settle stamp, renewed by compositionstart/update/end. */
  lastCompositionEventAt: { current: number }
  /** `performance.now()` at the handler. */
  now: number
}

/** Does an IME own this keydown? Four shapes, and all of them must leave the key
 *  alone — the first one heals state on the way out.
 *
 *  1. A wedged `composing` flag: compositionend can be missed (focus jumps,
 *     input-source switches, a programmatic DOM swap mid-preedit), and a stuck
 *     flag then swallows every Enter — and, through the submit guard, the Send
 *     button — until the composer remounts (#44135). Chromium stamps
 *     `isComposing` on every keydown of a genuine composition, so when the
 *     native flag says we are not composing, trust it and recover.
 *  2. A live composition: Enter confirms the preedit instead of sending, and the
 *     rest of the composition's keys belong to the IME.
 *  3. The committing Enter on macOS/Chinese IMEs, which arrives with keyCode 229
 *     *after* compositionend cleared the flag. Letting it through sends the
 *     message before the committed text is in the DOM.
 *  4. A candidate pick right after a composition (Space/arrows/digits): the key
 *     arrives with `isComposing` false but is still the IME's (see ./ime-settle).
 *
 * Kept as one gate so `handleEditorKeyDown` stays a dispatcher: those four
 * phases plus their comments are most of the handler's line budget, and it is at
 * its code-health cap (scripts/code_health). */
export function imeOwnsKeydown(gate: CompositionGate): boolean {
  if (gate.composing.current && !gate.isComposing) {
    gate.composing.current = false
  }

  if (gate.composing.current || gate.isComposing) {
    return true
  }

  if (gate.key === 'Enter' && gate.keyCode === 229) {
    return true
  }

  return deferImeSettleKeydown(gate, gate.now, gate.lastCompositionEventAt.current)
}
