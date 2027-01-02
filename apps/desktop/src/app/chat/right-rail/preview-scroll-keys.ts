import { findVirtualSourceIn } from '@/lib/find-virtual-source'
import { comboFromEvent, isEditableTarget } from '@/lib/keybinds/combo'
import { $comboIndex } from '@/store/keybinds'

/** What a page keeps on screen from the one before, so the reader does not lose the line. */
const PAGE_OVERLAP_PX = 40

const TARGETS: Record<string, (scroller: HTMLElement) => number> = {
  End: scroller => scroller.scrollHeight,
  Home: () => 0,
  PageDown: scroller => scroller.scrollTop + Math.max(1, scroller.clientHeight - PAGE_OVERLAP_PX),
  PageUp: scroller => scroller.scrollTop - Math.max(1, scroller.clientHeight - PAGE_OVERLAP_PX)
}

/** The page keys scroll the chat unless the user gave them to another action, which then keeps them. */
function boundElsewhere(event: KeyboardEvent): boolean {
  const actions = $comboIndex.get().get(comboFromEvent(event) ?? '') ?? []

  return actions.some(id => !id.startsWith('conversation.scrollPage'))
}

/**
 * PageUp, PageDown, Home and End in a focused file preview scroll that preview. The page keys are bound
 * to the chat, and a click in the diff focuses the pane around its scroller, where no key scrolls.
 * Runs before the shortcut dispatcher; true when the key was used.
 */
export function handlePreviewScrollKey(event: KeyboardEvent): boolean {
  const target = Object.hasOwn(TARGETS, event.key) ? TARGETS[event.key] : undefined

  if (!target || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || isEditableTarget(event.target)) {
    return false
  }

  const pane = document.activeElement?.closest<HTMLElement>('[data-find-scope="preview"]')

  if (!pane || boundElsewhere(event)) {
    return false
  }

  const scroller = findVirtualSourceIn(pane)?.element ?? pane
  scroller.scrollTop = target(scroller)
  event.preventDefault()
  event.stopPropagation()

  return true
}
