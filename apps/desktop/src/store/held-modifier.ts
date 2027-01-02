import { atom, onMount } from 'nanostores'

/** Tab numbers need the platform modifier alone. Other previews accept either
 *  modifier, even in combination. Share the hold so a palette opened by ⌘K
 *  sees the ⌘ press that happened before it mounted. */
export const $heldModifier = atom<'Meta' | 'Control' | 'combined' | null>(null)

onMount($heldModifier, () => {
  let meta = false
  let ctrl = false

  const sync = (event: KeyboardEvent) => {
    // A UI-generated keydown like the palette's Home selects a row without
    // reporting the keyboard state. It must not cancel a real hold.
    const down = event.type === 'keydown'

    if (down && !event.isTrusted && !event.metaKey && !event.ctrlKey) {
      return
    }

    // A programmatic paste can send just V down/up with the modifier flag set.
    // Flags can confirm or end a hold, but only the modifier's own keydown starts one.
    meta = event.metaKey && (meta || (down && event.key === 'Meta'))
    ctrl = event.ctrlKey && (ctrl || (down && event.key === 'Control'))

    if (!meta && !ctrl) {
      $heldModifier.set(null)
    } else if ((event.metaKey && event.ctrlKey) || event.altKey || event.shiftKey || event.isComposing) {
      $heldModifier.set('combined')
    } else {
      $heldModifier.set(meta ? 'Meta' : 'Control')
    }
  }

  const clear = () => {
    meta = false
    ctrl = false
    $heldModifier.set(null)
  }

  window.addEventListener('keydown', sync, true)
  window.addEventListener('keyup', sync, true)
  window.addEventListener('blur', clear)

  return () => {
    window.removeEventListener('keydown', sync, true)
    window.removeEventListener('keyup', sync, true)
    window.removeEventListener('blur', clear)
    clear()
  }
})
