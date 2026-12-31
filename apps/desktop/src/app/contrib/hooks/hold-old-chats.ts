import { isEditableTarget } from '@/lib/keybinds/combo'

const MESSAGE_BOX = '[data-slot="composer-rich-input"]'

/** How long the new chat's message box may take to appear once its chat is in front. */
const BOX_WAIT_MS = 1_000

const chatOf = (box: Element) =>
  box.closest<HTMLElement>('[data-floating-composer-target]')?.dataset.floatingComposerTarget ??
  box.closest<HTMLElement>('[data-composer-target]')?.dataset.composerTarget

/**
 * From the Enter that asks Hermes until the new chat is in front, the chats already open take no typing: the search
 * box or page closes first, and the keyboard would land in an old chat's message box, where a second Enter sends the
 * draft waiting there. Its box does not keep the focus, a second Enter does nothing, and none of it counts as the
 * person moving on (store/fronted-chat.ts), so the new chat comes to the front. A click ends the hold: that is the
 * person choosing where to type.
 *
 * Returns what ends it: with the new chat's composer target, once that box has the keyboard; without one, now.
 */
export function holdOldChats(): (newChat?: string) => void {
  const listening = new AbortController()
  let asked: string | undefined
  const end = () => listening.abort()

  const oldBox = (target: EventTarget | null) => {
    const box = target instanceof Element ? target.closest<HTMLElement>(MESSAGE_BOX) : null

    return box && (!asked || chatOf(box) !== asked) ? box : null
  }

  const onFocus = (event: FocusEvent) => {
    const box = oldBox(event.target)

    if (box) {
      event.stopImmediatePropagation()
      box.blur()
    } else if (asked && event.target instanceof Element && event.target.closest(MESSAGE_BOX)) {
      end()
    }
  }

  const onKey = (event: KeyboardEvent) => {
    const typed = event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey

    // With no text field focused a letter goes to the chat in front (type to focus), and Enter answers its card.
    if (event.key === 'Enter' || oldBox(event.target) || (typed && !isEditableTarget(event.target))) {
      event.preventDefault()
      event.stopImmediatePropagation()
    }
  }

  const options = { capture: true, signal: listening.signal }
  window.addEventListener('focusin', onFocus, options)
  window.addEventListener('keydown', onKey, options)
  window.addEventListener('pointerdown', end, options)
  oldBox(document.activeElement)?.blur()

  return newChat => {
    asked = newChat
    const box = document.activeElement?.closest(MESSAGE_BOX)

    if (!asked || (box && chatOf(box) === asked)) {
      end()
    } else {
      setTimeout(end, BOX_WAIT_MS)
    }
  }
}
