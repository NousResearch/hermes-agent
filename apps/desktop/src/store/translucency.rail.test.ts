// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

const resized = vi.hoisted(() => {
  Object.defineProperty(globalThis.navigator, 'platform', { configurable: true, value: 'MacIntel' })

  const observers = new Map<() => void, Set<Element>>()

  globalThis.ResizeObserver = class {
    #targets = new Set<Element>()

    constructor(callback: () => void) {
      observers.set(callback, this.#targets)
    }

    disconnect() {
      this.#targets.clear()
    }

    observe(target: Element) {
      this.#targets.add(target)
    }

    unobserve(target: Element) {
      this.#targets.delete(target)
    }
  } as unknown as typeof ResizeObserver

  return (target: Element) => observers.forEach((targets, callback) => targets.has(target) && callback())
})

import { trackGlassRail } from './translucency'

const rootVar = (name: string) => document.documentElement.style.getPropertyValue(name)
const edge = () => rootVar('--glass-rail-edge')

afterEach(() => document.body.replaceChildren())

// The store applies Glass when it loads, before the sidebar mounts, and the global nav beside the
// sidebar then moves it without changing its width.
it('puts the Glass edge on a sidebar that mounts later and follows it when it slides', () => {
  expect(edge()).toBe('0px')

  let right = 541
  document.body.innerHTML = '<div data-slot="layout-tree"><div data-slot="sidebar"></div></div>'
  const rail = document.querySelector<HTMLElement>('[data-slot="sidebar"]')!
  vi.spyOn(rail, 'getBoundingClientRect').mockImplementation(() => new DOMRect(right - 340, 0, 340, 900))

  trackGlassRail(rail)
  expect(edge()).toBe('541px')

  right = 421
  resized(rail.parentElement!)
  expect(edge()).toBe('421px')
})

// The redesign's frame is inset from the window: the material stays inside it.
it('publishes the frame around the sidebar so the Glass stops at it', () => {
  document.body.innerHTML = '<div data-slot="layout-tree"><div data-slot="sidebar"></div></div>'
  const rail = document.querySelector<HTMLElement>('[data-slot="sidebar"]')!
  const frame = new DOMRect(180, 6, window.innerWidth - 186, window.innerHeight - 42)
  vi.spyOn(rail, 'getBoundingClientRect').mockReturnValue(new DOMRect(181, 7, 340, 600))
  vi.spyOn(rail.parentElement!, 'getBoundingClientRect').mockReturnValue(frame)

  trackGlassRail(rail)
  expect(edge()).toBe('521px')
  expect(rootVar('--glass-frame-start')).toBe('180px')
  expect(rootVar('--glass-frame-top')).toBe('6px')
  expect(rootVar('--glass-frame-bottom')).toBe('36px')
})
