/**
 * The row being read stays where it is on screen whatever happens around it, and is not followed when it is
 * itself what moved. The real hook over random changes; jsdom has no layout, so row heights, the scroll
 * range and the resize observer are stubbed with what a browser would report.
 */
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { useCardWindow, useScrollerElement } from './virtual-cards'

const VIEWPORT_PX = 600

/** mulberry32: a small seeded generator, so a failing seed replays. */
function random(seed: number) {
  let state = seed

  return () => {
    state = (state + 0x6d2b79f5) | 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)

    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t

    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const heights = new Map<string, number>()
const observers = new Set<{ report: () => void }>()

function Column({ items }: { items: Array<{ id: string }> }) {
  const [attach, scroller] = useScrollerElement()

  return (
    <div data-scroller="" ref={attach}>
      <List items={items} scroller={scroller} />
    </div>
  )
}

function List({ items, scroller }: { items: Array<{ id: string }>; scroller: HTMLElement | null }) {
  const { sizer, slots, totalSize } = useCardWindow(items, scroller)

  return (
    <div data-sizer="" ref={sizer} style={{ height: `${totalSize}px` }}>
      {slots.map(slot => (
        <div data-id={slot.item.id} data-index={slot.index} key={slot.item.id} ref={slot.measure} style={slot.style} />
      ))}
    </div>
  )
}

const proto = HTMLElement.prototype
const real = ['clientHeight', 'offsetHeight', 'offsetWidth', 'scrollHeight', 'scrollTop'] as const
const saved = real.map(name => [name, Object.getOwnPropertyDescriptor(proto, name)] as const)

beforeEach(() => {
  vi.useFakeTimers()
  let top = 0

  const isScroller = (element: HTMLElement) => element.dataset.scroller !== undefined

  const range = (element: HTMLElement) =>
    Math.max(0, parseFloat(element.querySelector<HTMLElement>('[data-sizer]')!.style.height) - VIEWPORT_PX)

  const size = (element: HTMLElement) =>
    isScroller(element) ? VIEWPORT_PX : (heights.get(element.dataset.id ?? '') ?? 0)

  const define = (name: string, get: (element: HTMLElement) => number, set?: (element: HTMLElement, to: number) => void) =>
    Object.defineProperty(proto, name, {
      configurable: true,
      get(this: HTMLElement) {
        return get(this)
      },
      set(this: HTMLElement, to: number) {
        set?.(this, to)
      }
    })

  define('clientHeight', size)
  define('offsetHeight', size)
  define('offsetWidth', () => 256)
  define('scrollHeight', element => (isScroller(element) ? range(element) + VIEWPORT_PX : 0))
  // As a browser does it: never past the end, and a scroll event on the next frame.
  define(
    'scrollTop',
    element => (isScroller(element) ? (top = Math.min(top, range(element))) : 0),
    (element, to) => {
      top = Math.max(0, Math.min(to, range(element)))
      setTimeout(() => element.dispatchEvent(new Event('scroll')), 16)
    }
  )

  // Reports the size of everything observed, when the test says a frame has been laid out.
  vi.stubGlobal(
    'ResizeObserver',
    class {
      private readonly seen = new Set<Element>()

      constructor(private readonly callback: (entries: Array<{ target: Element }>) => void) {
        observers.add(this)
      }

      disconnect() {
        observers.delete(this)
      }

      observe(element: Element) {
        this.seen.add(element)
      }

      report() {
        this.callback([...this.seen].filter(element => element.isConnected).map(target => ({ target })))
      }

      unobserve(element: Element) {
        this.seen.delete(element)
      }
    }
  )
})

afterEach(() => {
  cleanup()
  observers.clear()
  heights.clear()
  vi.unstubAllGlobals()
  vi.useRealTimers()

  for (const [name, descriptor] of saved) {
    if (descriptor) {
      Object.defineProperty(proto, name, descriptor)
    } else {
      delete (proto as unknown as Record<string, unknown>)[name]
    }
  }
})

/** Let scroll events, size reports and the virtualizer's "no longer scrolling" timer run out. */
async function settle() {
  for (let i = 0; i < 4; i += 1) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60)
      observers.forEach(observer => observer.report())
    })
  }
}

it.each(Array.from({ length: 40 }, (_, seed) => seed))('the row being read stays put (seed %i)', async seed => {
  const next = random(seed)
  const below = (n: number) => Math.floor(next() * n)
  let made = 0

  const row = () => {
    const id = `row-${(made += 1)}`

    heights.set(id, 40 + below(200))

    return { id }
  }

  let items = Array.from({ length: 60 + below(200) }, row)
  const view = render(<Column items={items} />)
  const scroller = view.container.querySelector<HTMLElement>('[data-scroller]')!
  const trail: string[] = []

  /** The mounted rows as drawn: where each is relative to the top of the viewport. */
  const drawn = () =>
    [...scroller.querySelectorAll<HTMLElement>('[data-id]')].map(element => {
      const y = parseFloat(/translateY\(([-\d.]+)px\)/.exec(element.style.transform)![1]!) - scroller.scrollTop

      return { end: y + heights.get(element.dataset.id!)!, id: element.dataset.id!, y }
    })

  const inView = () =>
    drawn()
      .filter(at => at.end > 0 && at.y < VIEWPORT_PX)
      .sort((a, b) => a.y - b.y)

  const scrollTo = async (top: number) => {
    await act(async () => {
      scroller.scrollTop = top
      await vi.advanceTimersByTimeAsync(20)
    })
    await settle()
  }

  await settle()

  for (let step = 0; step < 14; step += 1) {
    if (step % 3 === 0) {
      // Near the top, anywhere, and at the very end.
      await scrollTo([1 + below(900), below(scroller.scrollHeight), scroller.scrollHeight][below(3)]!)
    }

    const top = scroller.scrollTop
    const before = inView()
    const reading = before[0]!
    const at = items.findIndex(item => item.id === reading.id)
    const near = () => Math.max(0, Math.min(items.length, at - 12 + below(24)))
    const anywhere = () => below(items.length + 1)
    const list = [...items]
    const kind = ['insert', 'insert', 'remove', 'remove it and insert', 'move another', 'move it', 'sort', 'filter'][below(8)]!
    let follows = reading.id

    if (kind === 'insert') {
      const spot = below(2) ? near() : anywhere()

      list.splice(spot, 0, ...Array.from({ length: 1 + below(12) }, row))
    } else if (kind === 'remove' && at > 0) {
      const count = Math.min(at, 1 + below(5))

      list.splice(below(at - count + 1), count)
    } else if (kind === 'remove it and insert') {
      list.splice(at, 1)
      list.splice(Math.max(0, at - below(9)), 0, row())
      follows = before[1]?.id ?? ''
    } else if (kind === 'move another') {
      // Not one in view: which of two cards that swapped places on screen moved is anyone's guess.
      const candidates = list.filter(item => !before.some(seen => seen.id === item.id))
      const other = candidates[below(candidates.length)]!

      list.splice(list.indexOf(other), 1)
      list.splice(below(2) ? list.findIndex(item => item.id === reading.id) : 0, 0, other)
    } else if (kind === 'move it') {
      const [moved] = list.splice(at, 1)

      list.splice(below(2) ? 0 : list.length, 0, moved!)
      follows = before[1]?.id ?? ''
    } else if (kind === 'sort') {
      list.sort(() => next() - 0.5)
      follows = ''
    } else if (kind === 'filter') {
      list.splice(0, list.length, ...items.filter(() => next() < 0.7))
      follows = before.find(seen => list.some(item => item.id === seen.id))?.id ?? ''
    }

    trail.push(`${kind} reading ${reading.id} (#${at} of ${items.length}) at ${top}`)
    items = list
    await act(async () => view.rerender(<Column items={items} />))

    const verify = (when: string) => {
      const why = `${when}\n${trail.join('\n')}`

      if (kind === 'sort') {
        // Sorted anew: there is no place to keep, so the scroll bar stays, but for what the rows just above the
        // viewport turn out taller or shorter than estimated.
        expect(Math.abs(scroller.scrollTop - Math.min(top, scroller.scrollHeight - VIEWPORT_PX)), why).toBeLessThan(
          8 * 150
        )
      } else if (follows && top > 0) {
        const was = before.find(seen => seen.id === follows)!
        const now = drawn().find(seen => seen.id === follows)
        // At either end of the list there may be nothing left to scroll by.
        const atEdge = scroller.scrollTop <= 0 || scroller.scrollTop >= scroller.scrollHeight - VIEWPORT_PX - 1

        if (now && !atEdge) {
          expect(Math.abs(now.y - was.y), why).toBeLessThan(1.5)
        }

        expect(now !== undefined || atEdge, why).toBe(true)
      }

      expect(inView().length, why).toBeGreaterThan(0)
    }

    // What is painted for the change itself, and once late size reports are in.
    verify('at once')
    await settle()

    if (kind !== 'sort') {
      verify('settled')
    }
  }
})
