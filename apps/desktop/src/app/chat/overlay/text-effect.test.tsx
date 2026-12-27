// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { playTextEffect } from './text-effect'

class FakeHighlight extends Set<Range> {}

const registry = new Map<string, FakeHighlight>()
const nativeRangeRect = Range.prototype.getBoundingClientRect

function rect(left: number, top: number, width: number, height: number) {
  return { bottom: top + height, height, left, right: left + width, top, width, x: left, y: top } as DOMRect
}

/** Words laid out by their text: "near*" sit on the point, "far*" well outside the radius. */
function wordRect(this: Range) {
  const text = this.toString()

  return text.startsWith('near') ? rect(100, 100, 30, 16) : rect(900, 700, 30, 16)
}

function painted() {
  return [...registry.values()].flatMap(highlight => [...highlight].map(range => range.toString())).sort()
}

function mount(html: string) {
  const surface = globalThis.document.createElement('div')
  surface.innerHTML = `<div data-slot="composer-bounds"><div data-slot="aui_assistant-message-content">${html}</div></div>`
  globalThis.document.body.append(surface)

  return surface
}

const PROSE = `
  <div class="aui-md">
    <p>near1 <a href="#">nearLink</a> <code>nearCode</code> <button>nearButton</button> far1</p>
    <p hidden>nearHidden</p>
    <input value="nearInput" />
    <p style="visibility:hidden">nearInvisible</p>
  </div>
  <p>nearOutside</p>
  <div data-tool-row><div class="aui-md">nearTool</div></div>
`

beforeEach(() => {
  vi.useFakeTimers({
    toFake: ['setTimeout', 'clearTimeout', 'requestAnimationFrame', 'cancelAnimationFrame', 'performance']
  })
  registry.clear()
  vi.stubGlobal('Highlight', FakeHighlight)
  vi.stubGlobal('CSS', { highlights: registry })
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue(rect(0, 0, 400, 400))
  Range.prototype.getBoundingClientRect = wordRect
  vi.stubGlobal('matchMedia', () => ({ matches: false }))
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  Range.prototype.getBoundingClientRect = nativeRangeRect
  globalThis.document.body.innerHTML = ''
  globalThis.document.documentElement.removeAttribute('data-reduced-effects')
})

function mockCanvas() {
  const draw = vi.fn()
  const ctx = { clearRect: vi.fn(), scale: vi.fn(), fillText: draw }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(ctx as unknown as CanvasRenderingContext2D)
  Range.prototype.getBoundingClientRect = function () {
    return rect(100 + this.startOffset * 8, 100, 8 * (this.endOffset - this.startOffset), 16)
  }
  return draw
}

describe('playTextEffect', () => {
  it('skips decorative text effects when the app-local reduction is enabled', () => {
    const draw = mockCanvas()
    const surface = mount('<div class="aui-md">abc</div>')
    globalThis.document.documentElement.setAttribute('data-reduced-effects', '')
    const cancel = playTextEffect(surface, { mode: 'scatter', x: 115, y: 108 }, 320)
    vi.advanceTimersByTime(400)
    expect(draw.mock.calls).toHaveLength(0)
    expect(surface.querySelector('canvas')).toBeNull()
    expect(registry.size).toBe(0)
    expect(surface.textContent).toBe('abc')
    cancel()
  })

  it('restores the original text when reduction is enabled during scatter', () => {
    const draw = mockCanvas()
    const surface = mount('<div class="aui-md">abc</div>')
    playTextEffect(surface, { mode: 'scatter', x: 115, y: 108 }, 320)
    vi.advanceTimersByTime(400)
    expect(draw.mock.calls.length).toBeGreaterThan(0)
    const draws = draw.mock.calls.length

    globalThis.document.documentElement.setAttribute('data-reduced-effects', '')
    vi.advanceTimersByTime(32)

    expect(draw.mock.calls).toHaveLength(draws)
    expect(surface.querySelector('canvas')).toBeNull()
    expect(registry.size).toBe(0)
    expect(surface.textContent).toBe('abc')
  })

  it('cancels only the interrupted pane, including when the entire message is replaced', () => {
    mockCanvas()
    const a = mount('<div class="aui-md">abc</div>')
    const b = mount('<div class="aui-md">xyz</div>')
    const options = { mode: 'scatter', x: 115, y: 108 } as const
    const early = playTextEffect(a, options, 320)
    playTextEffect(b, options, 320)
    early()
    const stop = playTextEffect(a, options, 320)
    vi.advanceTimersByTime(400)
    expect(painted()).toEqual(['a', 'b', 'c', 'x', 'y', 'z'])
    a.querySelector('.aui-md')!.remove()
    vi.advanceTimersByTime(32)
    expect(a.querySelector('canvas')).toBeNull()
    stop()
    expect(painted()).toEqual(['x', 'y', 'z'])
    b.dispatchEvent(new Event('scroll'))
    expect(registry.size).toBe(0)
    expect(b.querySelector('canvas')).toBeNull()
  })

  it('bounds scatter and skips text clipped behind a pinned prompt', () => {
    mockCanvas()
    const surface = mount(
      `<div class="aui-md"><div data-sticky-prompt-clip style="--sticky-prompt-clip: 120">z</div>${'abc '.repeat(150)}</div>`
    )
    Range.prototype.getBoundingClientRect = () => rect(100, 100, 10, 16)
    playTextEffect(surface, { mode: 'scatter', x: 115, y: 108, durationMs: 60_000 }, 320)
    vi.advanceTimersByTime(400)
    expect(painted()).not.toContain('z')
    expect(painted()).toHaveLength(360)
    vi.advanceTimersByTime(5600)
    expect(registry.size).toBe(0)
    expect(surface.querySelector('canvas')).toBeNull()
  })

  it('seeks past offscreen lines of unbroken prose before probing scatter glyphs', () => {
    mockCanvas()
    const prefix = '風'.repeat(5400)
    const surface = mount(`<div class="aui-md">${prefix}か\u3099月${'水'.repeat(3500)}</div>`)
    const measure = vi.spyOn(Range.prototype, 'getBoundingClientRect').mockImplementation(function (this: Range) {
      // The first in-band UTF-16 offset falls on the combining mark.
      const row = (offset: number) => Math.floor((offset - prefix.length - 1) / 24) * 20
      const top = row(this.startOffset) + 100
      const bottom = row(this.endOffset - 1) + 116
      return rect(100, top, 16, bottom - top)
    })
    const cancel = playTextEffect(surface, { mode: 'scatter', x: 108, y: 108, radius: 10 }, 320)
    vi.advanceTimersByTime(400)
    expect(painted()).toEqual(expect.arrayContaining(['月', 'か\u3099']))
    expect(measure.mock.calls.length).toBeLessThan(1100)
    cancel()
  })

  it('scatters whole graphemes above the composer without rewriting prose, then restores them', () => {
    const text = 'Ae\u0301👩‍🚀'
    const surface = mount(
      `<div class="aui-md">${text}<code>code</code><a>link</a><span contenteditable>draft</span></div>`
    )
    const node = surface.querySelector('.aui-md')!.firstChild
    const draw = mockCanvas()
    const before = surface.innerHTML
    const cancel = playTextEffect(surface, { mode: 'scatter', x: 115, y: 108, durationMs: 1000 }, 300)
    vi.advanceTimersByTime(400)
    expect(painted()).toEqual(['A', 'e\u0301', '👩‍🚀'])
    expect(
      draw.mock.calls
        .slice(-3)
        .map(([letter]) => letter)
        .sort()
    ).toEqual(painted())
    for (const [, , y] of draw.mock.calls.slice(-3)) {
      expect(y).toBeGreaterThan(240)
      expect(y).toBeLessThan(300)
    }
    expect(surface.querySelector('canvas')?.getAttribute('aria-hidden')).toBe('true')
    vi.advanceTimersByTime(545)
    expect(painted().length).toBeLessThan(3)
    expect(painted().length).toBeGreaterThan(0)
    vi.advanceTimersByTime(55)
    expect(registry.size).toBe(0)
    expect(surface.innerHTML).toBe(before)
    expect(surface.querySelector('.aui-md')!.firstChild).toBe(node)
    cancel()
  })

  it('keeps reduced motion static even when scatter is requested', () => {
    vi.stubGlobal('matchMedia', () => ({ matches: true }))
    const surface = mount(PROSE)
    playTextEffect(surface, { mode: 'scatter', x: 115, y: 108 }, 300)
    expect(painted()).toEqual(['near1'])
    expect(surface.querySelector('canvas')).toBeNull()
    vi.advanceTimersByTime(500)
    expect(registry.size).toBe(0)
  })

  it('never accents another pane, even at identical screen coordinates', () => {
    const surface = mount(PROSE)
    mount('<div class="aui-md">nearOther</div>')
    playTextEffect(surface, { x: 115, y: 108 })
    expect(painted()).toEqual(['near1'])
  })

  it('finds prose at an older scroll position with more than 64 newer messages', () => {
    const others = '<div class="aui-md">other</div>'.repeat(100)
    const surface = mount(`${others}<div class="aui-md">nearOld</div>${others}`)
    surface.querySelectorAll('.aui-md').forEach((root, i) => {
      root.getBoundingClientRect = () => rect(0, 100 + (i - 100) * 80, 400, 60)
    })
    playTextEffect(surface, { x: 115, y: 108 })
    expect(painted()).toEqual(['nearOld'])
  })

  it.each([1, 400])('finds a clipped tall cell beside a shorter one (offscreen lines: %i)', lines => {
    const rows = '<tr><td>one</td><td>two</td></tr>'.repeat(100)
    const middle = `<tr><td>${'above<br>'.repeat(lines)}nearBottom</td><td>short</td></tr>`
    const surface = mount(`<div class="aui-md"><table>${rows}${middle}${rows}<tr><td>last</td></tr></table></div>`)
    surface.querySelector('.aui-md')!.getBoundingClientRect = () => rect(0, -2200, 400, 4320)
    surface.querySelectorAll('tr').forEach((row, i) => {
      const top = (i - 100) * 20 + (i <= 100 ? -200 : 100)
      row.getBoundingClientRect = () => rect(0, top, 400, i === 100 ? 320 : 20)
    })
    const measure = vi.spyOn(Range.prototype, 'getBoundingClientRect').mockImplementation(function (this: Range) {
      const row = this.startContainer.parentElement!.closest('tr')!
      const { top } = row.getBoundingClientRect()
      return this.toString() === 'nearBottom' ? rect(100, 100, 30, 16) : rect(210, top, 40, 16)
    })
    playTextEffect(surface, { x: 115, y: 108 })
    expect(painted()).toEqual(['nearBottom'])
    expect(measure.mock.calls.length).toBeLessThan(350)
  })

  it('keeps the next row in budget when a clipped row has exactly 300 text nodes', () => {
    const clipped = `<tr><td>${'line<br>'.repeat(298)}end</td><td>short</td></tr>`
    const surface = mount(`<div class="aui-md"><table>${clipped}<tr><td>nearBelow</td></tr></table></div>`)
    surface.querySelector('.aui-md')!.getBoundingClientRect = () => rect(0, -5960, 400, 6100)
    surface.querySelector('tr')!.getBoundingClientRect = () => rect(0, -5960, 400, 5980)
    Range.prototype.getBoundingClientRect = function () {
      if (this.toString() === 'nearBelow') {
        return rect(100, 100, 30, 16)
      }
      return rect(0, this.toString() === 'end' ? 0 : -20, 40, 16)
    }
    playTextEffect(surface, { x: 115, y: 108 })
    expect(painted()).toEqual(['nearBelow'])
  })

  it('seeks into a tall text block without measuring every offscreen word', () => {
    const prefix = 'earlier '.repeat(4000)
    const above = '<p>older paragraph</p>'.repeat(1000)
    const surface = mount(`<div class="aui-md">${above}${prefix}nearMiddle ${'later '.repeat(4000)}</div>`)
    surface.querySelector('.aui-md')!.getBoundingClientRect = () => rect(0, -23900, 400, 32016)
    const measure = vi.spyOn(Range.prototype, 'getBoundingClientRect').mockImplementation(function (this: Range) {
      if (this.startContainer.parentElement?.tagName === 'P') {
        return rect(0, -8000, 100, 16)
      }
      const top = 100 + Math.floor((this.startOffset - prefix.length) / 64) * 16
      const bottom = 116 + Math.floor((this.endOffset - prefix.length) / 64) * 16
      return this.toString() === 'nearMiddle' ? rect(100, 100, 30, 16) : rect(0, top, 40, bottom - top)
    })
    playTextEffect(surface, { x: 115, y: 108 })
    expect(painted()).toEqual(['nearMiddle'])
    expect(measure.mock.calls.length).toBeLessThan(700)
  })

  it('ripples only visible prose words near the point, then cleans up', () => {
    const surface = mount(PROSE)
    const before = globalThis.document.body.innerHTML
    const seen = new Set<string>()

    playTextEffect(surface, { durationMs: 600, x: 115, y: 108 })

    for (let t = 0; t < 600; t += 16) {
      painted().forEach(word => seen.add(word))
      vi.advanceTimersByTime(16)
    }

    expect([...seen]).toEqual(['near1'])
    expect(globalThis.document.body.innerHTML).toBe(before)
    vi.advanceTimersByTime(20)
    expect(registry.size).toBe(0)
  })

  it('caps duration at two seconds', () => {
    const surface = mount(PROSE)
    const timeout = vi.spyOn(globalThis, 'setTimeout')
    playTextEffect(surface, { durationMs: 60_000, x: 115, y: 108 })

    expect(timeout).toHaveBeenCalledWith(expect.any(Function), 2000)
    vi.advanceTimersByTime(2000)
    expect(registry.size).toBe(0)
  })

  it('cancels its own ranges without disturbing another instance', () => {
    const surface = mount(
      `<div class="discovery-landing-heading"><h1 class="discovery-welcome-title">near title</h1></div>`
    )
    vi.stubGlobal('matchMedia', () => ({ matches: true }))

    const cancelA = playTextEffect(surface, { x: 115, y: 108 })
    playTextEffect(surface, { x: 115, y: 108 })
    expect(painted()).toEqual(['near', 'near'])

    cancelA()
    cancelA()
    expect(painted()).toEqual(['near'])
  })

  it('paints a static accent under reduced motion without scheduling frames', () => {
    vi.stubGlobal('matchMedia', () => ({ matches: true }))
    const raf = vi.spyOn(globalThis, 'requestAnimationFrame')
    const surface = mount(PROSE)

    playTextEffect(surface, { durationMs: 2000, x: 115, y: 108 })
    expect(painted()).toEqual(['near1'])
    expect(raf).not.toHaveBeenCalled()
    vi.advanceTimersByTime(500)
    expect(registry.size).toBe(0)
  })

  it('is a no-op without highlight support or nearby text', () => {
    const surface = mount(PROSE)

    expect(playTextEffect(surface, { x: 800, y: 800, radius: 10 })).toBeTypeOf('function')
    expect(registry.size).toBe(0)

    vi.stubGlobal('CSS', {})
    expect(() => playTextEffect(surface, { x: 115, y: 108 })()).not.toThrow()
  })
})
