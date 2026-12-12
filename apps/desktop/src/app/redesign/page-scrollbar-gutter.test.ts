// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { installPageScrollbarGutter, PAGE_SCROLLBAR_GUTTER_PROPERTY } from './page-scrollbar-gutter'

const SRC = resolve(process.cwd(), 'src')

/** jsdom has no layout: the probe scroller reports the box a browser would, the gutter between. */
function stubScrollerBox(gutter: { px: number }) {
  const isProbeScroller = (el: HTMLElement) => el.parentElement?.dataset.slot === 'page-scrollbar-probe'
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockImplementation(function (this: HTMLElement) {
    return isProbeScroller(this) ? 96 : 0
  })
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) {
    return isProbeScroller(this) ? 96 - gutter.px : 0
  })
}

let observed: ResizeObserverCallback | null = null

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  document.documentElement.style.removeProperty(PAGE_SCROLLBAR_GUTTER_PROPERTY)
  document.body.replaceChildren()
  observed = null
})

function stubResizeObserver() {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(callback: ResizeObserverCallback) {
        observed = callback
      }

      observe() {}

      disconnect() {}
    }
  )
}

const token = () => document.documentElement.style.getPropertyValue(PAGE_SCROLLBAR_GUTTER_PROPERTY)

describe('the page scrollbar gutter token', () => {
  it('is what a scrollbar-gutter: stable page scroller really reserves, 0 under overlay scrollbars', () => {
    // HADESK-733: a page stage gave back the stylesheet's 14px scrollbar even where overlay
    // scrollbars reserve nothing, so Library and the agent pages laid out 14px wider per side.
    const gutter = { px: 14 }
    stubResizeObserver()
    stubScrollerBox(gutter)

    installPageScrollbarGutter()
    expect(token()).toBe('14px')

    // The OS switches to overlay scrollbars (or zoom rescales a native one): the probe's content box
    // changes, its observer fires and the token follows.
    gutter.px = 0
    observed?.([], {} as ResizeObserver)
    expect(token()).toBe('0px')
  })

  it('is what every page stylesheet gives back, never the fixed scrollbar size', () => {
    const sheets = [
      'app/redesign/portal-pages.css',
      'app/agent-settings/agent-settings.css',
      'app/messaging/messaging.css',
      'app/redesign/portal-layout.css'
    ]

    const givesBackSize = sheets.flatMap(sheet =>
      readFileSync(resolve(SRC, sheet), 'utf8')
        .replace(/\/\*[\s\S]*?\*\//g, '')
        .split(';')
        .filter(
          decl => /(--page-stage-scrollbar|padding[\w-]*)\s*:/.test(decl) && /--portal-page-scrollbar-size\b/.test(decl)
        )
        .map(decl => `${sheet}: ${decl.replace(/\s+/g, ' ').trim()}`)
    )

    expect(givesBackSize).toEqual([])
  })
})
