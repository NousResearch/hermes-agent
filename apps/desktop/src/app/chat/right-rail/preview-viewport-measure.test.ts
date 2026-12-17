// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { measureViewportInPage } from './preview-viewport'

// jsdom has no layout: give each element the box a browser would.
function layOut(width: number, boxes: Record<string, { left: number; right: number }>) {
  const doc = document.documentElement
  vi.spyOn(doc, 'clientWidth', 'get').mockReturnValue(width)
  vi.spyOn(doc, 'scrollWidth', 'get').mockReturnValue(width + 180)
  vi.stubGlobal('matchMedia', (query: string) => ({ matches: Number(/(\d+)px/.exec(query)?.[1]) <= width }))
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
    const box = boxes[this.id] ?? { left: 0, right: width }

    return { bottom: 50, height: 50, left: box.left, right: box.right, top: 0, width: box.right - box.left } as DOMRect
  })
}

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  document.body.innerHTML = ''
  document.documentElement.removeAttribute('dir')
})

describe('the overflow measurement names the element causing it', () => {
  it('on a right-to-left page, past the left edge', () => {
    document.documentElement.setAttribute('dir', 'rtl')
    document.body.innerHTML = '<main id="page"><div id="promo">Sale</div></main>'
    layOut(390, { page: { left: 0, right: 390 }, promo: { left: -180, right: 390 } })

    const seen = JSON.parse(measureViewportInPage())

    expect(seen.overflowX).toBe(180)
    expect(seen.offenders).toEqual([{ left: -180, right: 390, what: 'div#promo "Sale"' }])
  })

  it('on a left-to-right page, past the right edge', () => {
    document.body.innerHTML = '<main id="page"><div id="promo">Sale</div></main>'
    layOut(390, { page: { left: 0, right: 390 }, promo: { left: 0, right: 570 } })

    expect(JSON.parse(measureViewportInPage()).offenders).toEqual([{ left: 0, right: 570, what: 'div#promo "Sale"' }])
  })
})
