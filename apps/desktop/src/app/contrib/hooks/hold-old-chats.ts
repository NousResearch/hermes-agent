import { isEditableTarget } from '@/lib/keybinds/combo'

const MESSAGE_BOX = '[data-slot="composer-rich-input"]'

/** How long after its chat opened the new message box may take to appear and get the keyboard, and a second Enter
 *  still belongs to the first: there it would send a text left unsent, or push the message just going out. */
const SETTLE_MS = 1_000

const chatOf = (box: Element) =>
  box.closest<HTMLElement>('[data-floating-composer-target]')?.dataset.floatingComposerTarget ??
  box.closest<HTMLElement>('[data-composer-target]')?.dataset.composerTarget

let holdKey: ((event: KeyboardEvent) => void) | undefined

/** For the app's key dispatcher, which hears a key before the hold's own listener and would answer an old chat's
 *  approval with it: whether the hold took this key. */
export function heldFromOldChats(event: KeyboardEvent): boolean {
  if (!holdKey) {
    return false
  }

  holdKey(event)

  return event.defaultPrevented
}

/**
 * From the Enter that asks Hermes until its new chat is in front, the chats already open take no typing: the search
 * box or page closes first, and the keyboard would land in an old chat's message box, where a second Enter sends the
 * draft waiting there. Its box does not keep the focus, a second Enter does nothing, and none of it counts as the
 * person moving on (store/fronted-chat.ts), so the new chat comes to the front. A click ends the hold: that is the
 * person choosing where to type.
 *
 * Returns what ends it: with the new chat's composer target, once that has settled; without one, now.
 */
export function holdOldChats(): (newChat?: string) => void {
  const listening = new AbortController()
  let asked: string | undefined

  const end = () => {
    listening.abort()

    if (holdKey === onKey) {
      holdKey = undefined
    }
  }

  const oldBox = (target: EventTarget | null) => {
    const box = target instanceof Element ? target.closest<HTMLElement>(MESSAGE_BOX) : null

    return box && (!asked || chatOf(box) !== asked) ? box : null
  }

  const onFocus = (event: FocusEvent) => {
    const box = oldBox(event.target)

    if (box) {
      event.stopImmediatePropagation()
      box.blur()
    }
  }

  const onKey = (event: KeyboardEvent) => {
    const letter = event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey

    // With no text field focused, a letter goes to the chat in front (type to focus) and Enter answers its card.
    if (event.key === 'Enter' || oldBox(event.target) || (letter && !asked && !isEditableTarget(event.target))) {
      event.preventDefault()
      event.stopImmediatePropagation()
    }
  }

  holdKey = onKey
  const options = { capture: true, signal: listening.signal }
  window.addEventListener('focusin', onFocus, options)
  window.addEventListener('keydown', onKey, options)
  window.addEventListener('pointerdown', end, options)
  oldBox(document.activeElement)?.blur()

  return newChat => {
    asked = newChat

    if (asked) {
      setTimeout(end, SETTLE_MS)
    } else {
      end()
    }
  }
}
