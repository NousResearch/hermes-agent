// jsdom implements no layout and no animation, so component libraries that
// call those APIs unconditionally throw on mount. These install inert
// stand-ins: enough for the component to render, never enough to assert on. A
// test that needs one of them to actually report should install its own.

import { vi } from 'vitest'

export class InertResizeObserver {
  disconnect() {}
  observe() {}
  unobserve() {}
}

/** A ResizeObserver that accepts observers and never calls them back. */
export function stubResizeObserver() {
  vi.stubGlobal('ResizeObserver', InertResizeObserver)
}

/** The pointer-capture and scroll calls Radix and cmdk make while opening a
 *  popover, menu, or combobox — and again on the item they focus. */
export function stubMenuDomApis() {
  Element.prototype.hasPointerCapture ??= () => false
  Element.prototype.setPointerCapture ??= () => undefined
  Element.prototype.releasePointerCapture ??= () => undefined
  Element.prototype.scrollIntoView ??= () => undefined
}

/** CSS Custom Highlight is absent in jsdom. These slots use the same Map/Set
 * semantics as the browser; Chromium reject-non-finite rules remain the real API's. */
export function installHighlightRegistryStub() {
  if (typeof globalThis.Highlight !== 'function') {
    const Base = class implements Iterable<Range> {
      readonly #ranges = new Map<Range, number>()
      constructor(ranges: Iterable<Range> = []) {
        for (const range of ranges) this.add(range)
      }
      [Symbol.iterator]() {
        return this.#ranges.keys()
      }
      get size() {
        return this.#ranges.size
      }
      has(range: Range) {
        return this.#ranges.has(range)
      }
      add(range: Range) {
        if (range.collapsed) throw new DOMException('Invalid range', 'InvalidStateError')
        this.#ranges.set(range, this.#ranges.size)
        return this
      }
      delete(range: Range) {
        return this.#ranges.delete(range)
      }
      clear() {
        this.#ranges.clear()
      }
      ranges(): Range[] {
        return [...this.#ranges.keys()].sort((a, b) => a.compareBoundaryPoints(Range.START_TO_START, b))
      }
    }
    ;(globalThis as any).Highlight = Base
  }
  storedHighlights.clear()
  if (!(globalThis.CSS as any)?.highlights) {
    ;(globalThis as any).CSS = { ...(globalThis as any).CSS, highlights: new Map<string, Highlight>() }
  }
}

function testHighlight(name: string): Range[] {
  const value = (globalThis.CSS as any)?.highlights?.get(name)
  return value ? value.ranges() : []
}
export const storedHighlights = new Map<string, Range[]>()
export function findHitsWithin(root: Element): Range[] {
  return testHighlight('hermes-find')
    .filter(range => root.contains(range.startContainer))
    .sort((a, b) => a.compareBoundaryPoints(Range.START_TO_START, b))
}
export function activeFindHitsWithin(root: Element): Range[] {
  return testHighlight('hermes-find-active')
    .filter(range => root.contains(range.startContainer))
    .sort((a, b) => a.compareBoundaryPoints(Range.START_TO_START, b))
}
export function findHitTextsWithin(root: Element): string[] {
  return findHitsWithin(root).map(range => range.toString())
}
export function activeFindHitTexts(root: Element): string[] {
  return activeFindHitsWithin(root).map(range => range.toString())
}
export function activeFindRange(root: Element): Range | undefined {
  return activeFindHitsWithin(root)[0]
}
