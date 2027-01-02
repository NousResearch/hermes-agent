/**
 * IME-aware Enter handling, shared by every text field whose bare Enter
 * performs an action (submit, rename, commit, adopt, …).
 *
 * CJK/IME users press Enter to *commit a composition* — the candidate text
 * they are still assembling — and that keystroke must never double as the
 * field's submit shortcut. Browsers signal an in-flight composition two ways:
 *
 * - `isComposing` on the (native) keyboard event — the standard signal.
 * - legacy `keyCode === 229` (VK_PROCESSKEY) — Chromium and Safari still
 *   stamp it on keydowns at composition boundaries, including the commit
 *   Enter that can arrive *after* `compositionend` with `isComposing`
 *   already false.
 *
 * One predicate owns that policy so call sites can't drift apart
 * (the main chat composer keeps its own richer stale-flag handling in
 * `app/chat/composer/index.tsx`; everything simpler belongs here).
 *
 * Accepts both React synthetic events (composition state lives on
 * `nativeEvent`) and plain DOM `KeyboardEvent`s (state lives on the event
 * itself), so window-level listeners can share the policy too.
 */
export interface ImeAwareKeyEvent {
  key: string
  isComposing?: boolean
  keyCode?: number
  nativeEvent?: {
    isComposing?: boolean
    keyCode?: number
  }
}

/** Whether this keyboard event belongs to an active IME composition. */
export function isImeComposing(event: ImeAwareKeyEvent): boolean {
  const native = event.nativeEvent ?? event

  return Boolean(native.isComposing || event.isComposing) || native.keyCode === 229 || event.keyCode === 229
}

/** Enter pressed as a real submit — not an IME composition commit. */
export function isSubmitEnter(event: ImeAwareKeyEvent): boolean {
  return event.key === 'Enter' && !isImeComposing(event)
}

/**
 * Keep an IME's Escape away from the app, once per renderer window.
 *
 * Escape during a composition (Japanese/Chinese/Korean candidate text) cancels
 * the conversion. macOS and Linux Chromium still dispatch that keydown with
 * `key === 'Escape'`, so every Escape listener — Radix dialog/popover/sheet/menu
 * dismissal, find bars, hand-rolled overlay closers — used to also close the
 * surface and drop what the user was typing. Per-handler checks drift (most
 * Escape handlers never had one), so this one window-capture listener owns the
 * rule: it is registered before any other keydown listener, which makes it the
 * first to run, and it stops the event from reaching anything else. The default
 * action is left alone, so the IME still cancels its conversion.
 */
export function installImeEscapeGuard(target: Window = window): () => void {
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === 'Escape' && isImeComposing(event)) {
      event.stopImmediatePropagation()
    }
  }

  target.addEventListener('keydown', onKeyDown, { capture: true })

  return () => target.removeEventListener('keydown', onKeyDown, { capture: true })
}

const NATIVE_EDITS: Record<string, 'copy' | 'cut' | 'paste' | 'selectAll'> = {
  a: 'selectAll',
  c: 'copy',
  v: 'paste',
  x: 'cut'
}

/**
 * macOS: run a ⌘ shortcut pressed while a syllable is still being composed.
 *
 * Korean and Vietnamese keyboards keep the last syllable "in composition" until
 * the next key, so the first ⌘K or ⌘V after typing arrives with `isComposing` set and
 * every shortcut handler skips it; the user has to press it twice. macOS ends
 * the composition right after that keydown, so the chord is repeated once then.
 * Acting on the first keydown instead would move focus mid-composition, and the
 * unfinished syllable would be typed into whatever gained focus.
 *
 * Letters, digits and punctuation only: ⌘Enter and ⌘arrows may be the IME's own.
 * Not ⌘Z: the composer's undo history has no entry for the committed syllable,
 * so an undo here would drop the draft before it.
 * Not for Windows or Linux, where IMEs bind Ctrl chords themselves (#41079).
 */
export function installImeShortcutReplay(target: Window = window): () => void {
  let held: KeyboardEvent | null = null

  const onKeyDown = (event: KeyboardEvent) => {
    held =
      event.isComposing &&
      event.metaKey &&
      !event.repeat &&
      event.key.trim().length === 1 &&
      event.key.toLowerCase() !== 'z'
        ? event
        : null
  }

  const onCompositionEnd = (event: Event) => {
    const chord = held
    held = null

    // The terminal handles ⌘V during a composition itself and cancels the event. A
    // composition that ends much later was ended by something else, maybe elsewhere.
    if (!chord || chord.defaultPrevented || event.timeStamp - chord.timeStamp > 500) {
      return
    }

    // After the editor has handled `compositionend` and stored the syllable.
    setTimeout(() => {
      const { altKey, code, ctrlKey, key, metaKey, shiftKey } = chord
      const focused = document.activeElement ?? document.body

      const unclaimed = focused.dispatchEvent(
        new KeyboardEvent('keydown', { altKey, bubbles: true, cancelable: true, code, ctrlKey, key, metaKey, shiftKey })
      )

      // A scripted keydown never triggers the browser's own editing, so run it.
      if (unclaimed && !altKey && !ctrlKey && !shiftKey) {
        const edit = NATIVE_EDITS[key.toLowerCase()]

        if (edit) {
          void window.hermesDesktop?.contextMenuEdit?.(edit)
        }
      }
    }, 0)
  }

  target.addEventListener('keydown', onKeyDown, { capture: true })
  target.addEventListener('compositionend', onCompositionEnd, { capture: true })

  return () => {
    target.removeEventListener('keydown', onKeyDown, { capture: true })
    target.removeEventListener('compositionend', onCompositionEnd, { capture: true })
  }
}
