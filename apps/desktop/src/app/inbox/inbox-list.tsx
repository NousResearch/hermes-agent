import { Component, createRef, type ReactNode } from 'react'

export interface Anchor {
  /** The element itself, while the list stays on the page. */
  element?: HTMLElement
  /** The result it shows, if it is a result row. */
  key?: string
  /** Distance from the scroller's top edge before the update. */
  top: number
}

export const rowsOf = (scroller: HTMLElement) => [...scroller.querySelectorAll<HTMLElement>('[data-inbox-key]')]
const topIn = (scroller: HTMLElement, element: HTMLElement) =>
  element.getBoundingClientRect().top - scroller.getBoundingClientRect().top

/** What the reader is on, best first: the focused result, then those from the first visible one down. */
export function readAnchors(scroller: HTMLElement): Anchor[] {
  // At the top, stay at the top: new results belong on screen.
  if (scroller.scrollTop <= 0) {
    return []
  }

  const onScreen = (element: HTMLElement) =>
    element.getBoundingClientRect().bottom > scroller.getBoundingClientRect().top &&
    element.getBoundingClientRect().top < scroller.getBoundingClientRect().bottom

  const rows = rowsOf(scroller)
  const first = rows.findIndex(onScreen)
  const reading = first === -1 ? [] : rows.slice(first)
  const focused = scroller.querySelector<HTMLElement>(':focus')

  if (focused && onScreen(focused)) {
    const row = focused.closest<HTMLElement>('[data-inbox-key]')

    // A fold line keeps the focus after a click, but nobody reads it: it only counts when no result does.
    if (row) {
      reading.unshift(row)
    } else {
      reading.push(focused)
    }
  }

  return reading.map(element => ({ element, key: element.dataset.inboxKey, top: topIn(scroller, element) }))
}

/** Scroll so the first anchor that can stand where it stood does. One that cannot (its closed routine went
 *  to the top of the list) gives way to the next, rather than taking the reader along. In a list that got too
 *  short for all of them, that is the end. */
export function keepPlace(scroller: HTMLElement, anchors: Anchor[]): void {
  // By key, not by element: a routine's card is one element that may show a newer result now.
  const rows = new Map(rowsOf(scroller).map(row => [row.dataset.inboxKey, row]))
  const end = scroller.scrollHeight - scroller.clientHeight
  let tooShort = false

  for (const { element, key, top } of anchors) {
    const now = key === undefined ? element : rows.get(key)

    if (!now || !scroller.contains(now)) {
      continue
    }

    const target = scroller.scrollTop + topIn(scroller, now) - top

    if (target >= 0 && target <= end) {
      if (Math.abs(target - scroller.scrollTop) >= 1) {
        scroller.scrollTop = target
      }

      return
    }

    tooShort ||= target > end
  }

  if (tooShort) {
    scroller.scrollTop = end
  }
}

/** The list inside the page's scroll box. When a routine delivers, its whole group moves up and React may
 *  re-insert the group being read, which the browser's own scroll anchoring cannot follow: this keeps the
 *  row being read where it is on screen. A class, because only `getSnapshotBeforeUpdate` sees the old layout. */
export class InboxList extends Component<{ children: ReactNode }> {
  private readonly list = createRef<HTMLUListElement>()

  getSnapshotBeforeUpdate(): Anchor[] {
    return readAnchors(this.list.current!.parentElement!)
  }

  componentDidUpdate(_props: unknown, _state: unknown, anchors: Anchor[]): void {
    keepPlace(this.list.current!.parentElement!, anchors)
  }

  render() {
    return (
      <ul className="mx-auto flex max-w-3xl flex-col gap-2 px-3 pt-1 pb-3" ref={this.list}>
        {this.props.children}
      </ul>
    )
  }
}
