import { type RefObject, useEffect } from 'react'

/** Set on a reply's footer while the pointer is over the response that reply closes. */
export const RESPONSE_HOVER_ATTR = 'data-response-hover'

const RESPONSE_GROUP = '[data-slot="aui_response-group"]'
const MESSAGE_ROOT = '[data-slot="aui_assistant-message-root"]'

/**
 * Mirror "the pointer is over this response" onto the footer element alone.
 *
 * A `:hover` rule that reveals a descendant (`group-hover:`, `.group:hover .x`) makes Blink apply
 * the document's whole `:hover` invalidation set to the hovered ancestor, and Tailwind's
 * `:is(:where(.group):hover *)` utilities make that set "every descendant". On a response group
 * that is the entire turn: each time the pointer enters or leaves a long reply (the wheel-scroll
 * shield takes the pointer and hands it back on every gesture) the browser restyled the whole turn,
 * 130-600 ms on a turn of tens of thousands of nodes. Writing an attribute on the small footer keeps
 * that restyle to the footer's own subtree.
 *
 * Pointer boundary events follow the same DOM hit-testing as `:hover`. Touch keeps hover's sticky
 * behaviour: a tap reveals the actions until the next press outside the response.
 */
export function bindResponseHover(target: HTMLElement): () => void {
  const root = target.closest<HTMLElement>(RESPONSE_GROUP) ?? target.closest<HTMLElement>(MESSAGE_ROOT)

  if (!root) {
    return () => undefined
  }

  const show = (on: boolean) => {
    if (on) {
      target.setAttribute(RESPONSE_HOVER_ATTR, '')
    } else {
      target.removeAttribute(RESPONSE_HOVER_ATTR)
    }
  }

  const enter = () => show(true)

  const leave = (event: PointerEvent) => {
    if (event.pointerType !== 'touch') {
      show(false)
    }
  }

  const pressOutside = (event: PointerEvent) => {
    if (!(event.target instanceof Node && root.contains(event.target))) {
      show(false)
    }
  }

  show(root.matches(':hover'))
  root.addEventListener('pointerenter', enter)
  root.addEventListener('pointerleave', leave)
  root.ownerDocument.addEventListener('pointerdown', pressOutside, { capture: true, passive: true })

  return () => {
    root.removeEventListener('pointerenter', enter)
    root.removeEventListener('pointerleave', leave)
    root.ownerDocument.removeEventListener('pointerdown', pressOutside, { capture: true })
    show(false)
  }
}

export function useResponseHover(ref: RefObject<HTMLElement | null>) {
  useEffect(() => {
    const target = ref.current

    return target ? bindResponseHover(target) : undefined
  }, [ref])
}
