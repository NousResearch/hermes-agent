import * as React from 'react'

interface GuardState {
  count: number
  end: HTMLSpanElement
  start: HTMLSpanElement
}

const guardStates = new WeakMap<Document, GuardState>()
const GUARD_SELECTOR = 'span[data-radix-focus-guard]'

function createFocusGuard(doc: Document): HTMLSpanElement {
  const element = doc.createElement('span')
  element.setAttribute('data-radix-focus-guard', '')
  element.tabIndex = -1
  element.setAttribute('aria-hidden', 'true')
  element.style.outline = 'none'
  element.style.opacity = '0'
  element.style.position = 'fixed'
  element.style.pointerEvents = 'none'

  return element
}

function setGuardActive(element: HTMLSpanElement, active: boolean) {
  if (active) {
    element.tabIndex = 0
    element.removeAttribute('aria-hidden')
  } else {
    element.tabIndex = -1
    element.setAttribute('aria-hidden', 'true')
  }
}

function ensureGuards(doc: Document): GuardState {
  const existing = guardStates.get(doc)

  if (existing && existing.start.isConnected) {
    return existing
  }

  // Adopt a pre-mounted leading guard from index.html when present so even the
  // very first menu/dialog open never inserts before `#root` (`afterbegin` on
  // `document.body` shifts `#root`'s sibling index and forces Blink to restyle
  // the entire document — ~3,400 elements on both open and close).
  const first = doc.body.firstElementChild
  const start = first instanceof HTMLSpanElement && first.matches(GUARD_SELECTOR) ? first : createFocusGuard(doc)

  if (doc.body.firstElementChild !== start) {
    doc.body.insertAdjacentElement('afterbegin', start)
  }

  const last = doc.body.lastElementChild
  const end =
    last instanceof HTMLSpanElement && last !== start && last.matches(GUARD_SELECTOR) ? last : createFocusGuard(doc)

  if (doc.body.lastElementChild !== end && !end.isConnected) {
    doc.body.insertAdjacentElement('beforeend', end)
  }

  const state: GuardState = { count: 0, end, start }
  guardStates.set(doc, state)

  return state
}

/** Drop-in replacement for `@radix-ui/react-focus-guards` that keeps the two
 *  boundary spans mounted and toggles `tabIndex` / `aria-hidden` instead of
 *  inserting/removing `afterbegin` on `document.body` on every modal open/close. */
export function useFocusGuards() {
  React.useEffect(() => {
    if (typeof document === 'undefined' || !document.body) {
      return undefined
    }

    const state = ensureGuards(document)

    // Append the trailing guard at the end of `body` after any newly mounted
    // portal when detached (`beforeend` only costs ~3 elements). Avoid moving
    // an already-connected mid-body guard: detaching a non-last child of `body`
    // triggers a full-document `BODY subtree=true` style recalc (~3,428 elements).
    if (!state.end.isConnected) {
      document.body.insertAdjacentElement('beforeend', state.end)
    }

    state.count += 1

    if (state.count === 1) {
      setGuardActive(state.start, true)
      setGuardActive(state.end, true)
    }

    return () => {
      state.count = Math.max(0, state.count - 1)

      if (state.count === 0) {
        setGuardActive(state.start, false)
        setGuardActive(state.end, false)

        // Detach the trailing guard only when it is the last child of `body`
        // (~2 elements) so the next portal mounts before it cleanly.
        if (document.body.lastElementChild === state.end) {
          state.end.remove()
        }
      }
    }
  }, [])
}

export function FocusGuards({ children }: { children?: React.ReactNode }) {
  useFocusGuards()

  return children
}

export { FocusGuards as Root }
