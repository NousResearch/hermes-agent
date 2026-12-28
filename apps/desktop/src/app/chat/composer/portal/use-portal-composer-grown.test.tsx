// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { RICH_INPUT_SLOT } from '../rich-editor'

import { usePortalComposerGrown } from './use-portal-composer-grown'

const LINE = 20
const SINGLE_ROW = 200

/** The hook measures unwrapped text with a probe span; make its width proportional to the string. */
function makeEditor(text: string, scrollHeight: number) {
  const editor = window.document.createElement('div')

  // The real editor carries this slot; the composer's plain-text serializer keys off it.
  editor.dataset.slot = RICH_INPUT_SLOT
  editor.textContent = text
  Object.defineProperty(editor, 'clientWidth', { configurable: true, value: SINGLE_ROW })
  Object.defineProperty(editor, 'scrollHeight', { configurable: true, value: scrollHeight })
  window.window.document.body.appendChild(editor)

  return editor
}

function mount(editor: HTMLDivElement, attachments = 0, forced = false) {
  const ref = { current: editor }

  return renderHook(
    ({ count, forced }: { count: number; forced: boolean }) => usePortalComposerGrown(ref, count, forced),
    { initialProps: { count: attachments, forced } }
  )
}

function typeInto(editor: HTMLElement, text: string, scrollHeight: number) {
  editor.textContent = text
  Object.defineProperty(editor, 'scrollHeight', { configurable: true, value: scrollHeight })
  editor.dispatchEvent(new Event('input'))
}

beforeEach(() => {
  vi.spyOn(window, 'getComputedStyle').mockImplementation((() => ({
    fontFamily: 'sans-serif',
    fontSize: '14px',
    fontStyle: 'normal',
    fontWeight: '400',
    letterSpacing: '0px',
    lineHeight: `${LINE}px`
  })) as unknown as typeof window.getComputedStyle)
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    const width = this.tagName === 'SPAN' ? (this.textContent?.length ?? 0) * 10 : 0

    return { bottom: 0, height: 0, left: 0, right: width, top: 0, width, x: 0, y: 0, toJSON: () => ({}) } as DOMRect
  })
})

afterEach(() => {
  window.window.document.body.innerHTML = ''
  vi.restoreAllMocks()
})

describe('usePortalComposerGrown', () => {
  it('expands while the editor would wrap inside the narrow single-row column', () => {
    const editor = makeEditor('a wrapped draft', LINE * 2)
    const { result } = mount(editor)

    expect(result.current).toBe(true)
  })

  it('stays expanded when the same text only fits in the expanded card (no oscillation)', () => {
    const editor = makeEditor('x'.repeat(40), LINE * 2)
    const { result } = mount(editor)

    expect(result.current).toBe(true)

    // Unwrapped 25 chars = 250px: fits the expanded card, still wider than the latched 1-row
    // track minus hysteresis (176px), so it must NOT collapse and re-wrap.
    act(() => typeInto(editor, 'y'.repeat(25), LINE))

    expect(result.current).toBe(true)
  })

  it('collapses when the draft is cleared', () => {
    const editor = makeEditor('x'.repeat(40), LINE * 2)
    const { result } = mount(editor)

    expect(result.current).toBe(true)

    act(() => typeInto(editor, '', LINE))

    expect(result.current).toBe(false)
  })

  it('collapses once the unwrapped line is comfortably shorter than the single-row track', () => {
    const editor = makeEditor('x'.repeat(40), LINE * 2)
    const { result } = mount(editor)

    expect(result.current).toBe(true)

    // 10 chars = 100px, under 200 − 24.
    act(() => typeInto(editor, 'ten chars!', LINE))

    expect(result.current).toBe(false)
  })

  it('treats a known single-line newline draft as needing the grown row', () => {
    const editor = makeEditor('x'.repeat(40), LINE * 2)
    const { result } = mount(editor)

    act(() => typeInto(editor, 'short\nexplicit', LINE))

    expect(result.current).toBe(true)
  })

  it('keeps a short Shift+Enter draft grown: the line break is a <br>, not a newline character', () => {
    const editor = makeEditor('x'.repeat(40), LINE * 2)
    const { result } = mount(editor)

    expect(result.current).toBe(true)

    // What the contenteditable actually holds after Shift+Enter. `textContent` is 'shortexplicit'
    // (130px, under 200 − 24), so a text-only newline check collapses the row; the two lines then
    // overflow the single row and it grows again, forever.
    act(() => {
      editor.innerHTML = 'short<br>explicit'
      Object.defineProperty(editor, 'scrollHeight', { configurable: true, value: LINE * 2 })
      editor.dispatchEvent(new Event('input'))
    })

    expect(result.current).toBe(true)
  })

  it('collapses a short one-line draft left with a single trailing <br>', () => {
    const editor = makeEditor('x'.repeat(40), LINE * 2)
    const { result } = mount(editor)

    expect(result.current).toBe(true)

    // Deleting the second line back leaves `short<br>`: still one painted line.
    act(() => {
      editor.innerHTML = 'short<br>'
      Object.defineProperty(editor, 'scrollHeight', { configurable: true, value: LINE })
      editor.dispatchEvent(new Event('input'))
    })

    expect(result.current).toBe(false)
  })

  it('a width measured while dictating (the field spans the whole card) never becomes the 1-row width', () => {
    const card = window.document.createElement('div')
    const editor = makeEditor('', LINE)

    card.appendChild(editor)
    window.document.body.appendChild(card)

    const { result } = mount(editor)

    // Dictation: the body is a full-width column, and the transcript lands while it still is.
    act(() => {
      card.dataset.dictating = ''
      Object.defineProperty(editor, 'clientWidth', { configurable: true, value: 600 })
      typeInto(editor, 'y'.repeat(40), LINE * 2)
    })
    expect(result.current).toBe(true)

    // Dictation over, back in the narrow track: 400px of text still does not fit 200px.
    act(() => {
      delete card.dataset.dictating
      Object.defineProperty(editor, 'clientWidth', { configurable: true, value: SINGLE_ROW })
      editor.dispatchEvent(new Event('input'))
    })
    expect(result.current).toBe(true)
  })

  it('grows for attachments and returns to measurement after they are removed', () => {
    const editor = makeEditor('', LINE)
    const { rerender, result } = mount(editor)

    expect(result.current).toBe(false)

    rerender({ count: 1, forced: false })
    expect(result.current).toBe(true)

    rerender({ count: 0, forced: false })
    expect(result.current).toBe(false)
  })

  it('stops measuring while a plugin control forces the card, and measures again once it clears', () => {
    const editor = makeEditor('', LINE)
    const { rerender, result } = mount(editor, 0, true)

    // A contribution takes the two-row card on its own; the hook itself still reports no measurement.
    expect(result.current).toBe(false)

    // While forced the editor is not observed: a draft that would wrap leaves no trace.
    act(() => typeInto(editor, 'x'.repeat(40), LINE * 2))
    expect(result.current).toBe(false)

    // Releasing the force re-attaches the observers and measures that same draft immediately.
    rerender({ count: 0, forced: false })
    expect(result.current).toBe(true)

    // Forcing again tears measurement down: clearing the draft while forced cannot collapse it.
    rerender({ count: 0, forced: true })
    expect(result.current).toBe(false)
    act(() => typeInto(editor, '', LINE))
    expect(result.current).toBe(false)

    // And an attachment still takes the card the moment measurement resumes.
    rerender({ count: 1, forced: false })
    expect(result.current).toBe(true)
  })

  it('does not expand an empty or single-line draft at 90% text size where min-height exceeds 1.85 line-heights', () => {
    vi.spyOn(window, 'getComputedStyle').mockImplementation((() => ({
      borderBottomWidth: '0px',
      borderTopWidth: '0px',
      boxSizing: 'border-box',
      fontFamily: 'sans-serif',
      fontSize: '12.27px',
      fontStyle: 'normal',
      fontWeight: '400',
      letterSpacing: '0px',
      lineHeight: '18px',
      minHeight: '36px',
      paddingBottom: '7px',
      paddingTop: '7px'
    })) as unknown as typeof window.getComputedStyle)

    const editor = makeEditor('', 36)
    const { result } = mount(editor)

    expect(result.current).toBe(false)

    // Short 1-line draft still sits at the 36px min-height floor; must not expand.
    act(() => typeInto(editor, 'hello', 36))
    expect(result.current).toBe(false)

    // A genuine 2-line wrap (2 * 18px + 14px padding = 50px) expands and then collapses cleanly.
    act(() => typeInto(editor, 'a wrapped draft that spans two lines', 50))
    expect(result.current).toBe(true)

    act(() => typeInto(editor, '', 36))
    expect(result.current).toBe(false)
  })

  it('keeps the resting single-row width when an overflowing paste adds a scrollbar before expansion', () => {
    const editor = makeEditor('', LINE)
    const { result } = mount(editor)

    expect(result.current).toBe(false)

    // Simulate a large paste overflowing the capped editor on a classic-scrollbar platform,
    // shrinking clientWidth on the input frame before the expanded layout commits.
    Object.defineProperty(editor, 'offsetWidth', { configurable: true, value: SINGLE_ROW })
    Object.defineProperty(editor, 'clientWidth', { configurable: true, value: SINGLE_ROW - 14 })
    act(() => typeInto(editor, 'line\n'.repeat(20), 400))

    expect(result.current).toBe(true)

    // 17 chars = 170px: fits within resting SINGLE_ROW - 24 (176px), but would have failed to
    // collapse if the scrollbar-shrunk width (186 - 24 = 162px) had overwritten the latch.
    act(() => typeInto(editor, 'a'.repeat(17), LINE))

    expect(result.current).toBe(false)
  })

  it('latches the narrower track when a resize makes a resting draft wrap', () => {
    // 30 chars = 300px: one line in the 400px track.
    const editor = makeEditor('z'.repeat(30), LINE)
    Object.defineProperty(editor, 'clientWidth', { configurable: true, value: 400 })
    const { result } = mount(editor)

    expect(result.current).toBe(false)

    // The window narrows the track to 250px (no scrollbar) and the same draft wraps.
    Object.defineProperty(editor, 'offsetWidth', { configurable: true, value: 250 })
    Object.defineProperty(editor, 'clientWidth', { configurable: true, value: 250 })
    act(() => typeInto(editor, 'z'.repeat(30), LINE * 2))

    expect(result.current).toBe(true)

    // Grown at full width the draft fits again; 300px is wider than 250 - 24, so it must stay
    // grown rather than collapse and re-wrap every frame.
    act(() => typeInto(editor, 'z'.repeat(30), LINE))

    expect(result.current).toBe(true)
  })

  it('skips DOM probe layout while typing forward in an already-grown composer, and still collapses on delete', () => {
    const editor = makeEditor('', LINE)
    const { result } = mount(editor)

    // Wrap into grown state with a 25-char line (250px > 200 - 24).
    const seed = 'a'.repeat(25)
    act(() => typeInto(editor, seed, LINE * 2))
    expect(result.current).toBe(true)

    // First grown measurement proves `seed` is too wide and caches the prefix.
    const rectSpy = vi.mocked(HTMLElement.prototype.getBoundingClientRect)
    rectSpy.mockClear()
    act(() => typeInto(editor, `${seed}b`, LINE * 2))
    expect(rectSpy).toHaveBeenCalledTimes(1)

    // Subsequent forward characters extend the too-wide prefix and must perform ZERO DOM probes.
    rectSpy.mockClear()
    act(() => typeInto(editor, `${seed}bc`, LINE * 2))
    act(() => typeInto(editor, `${seed}bcd`, LINE * 2))
    act(() => typeInto(editor, `${seed}bcde`, LINE * 2))
    expect(rectSpy).not.toHaveBeenCalled()
    expect(result.current).toBe(true)

    // Deleting back below the hysteresis width still probes and collapses cleanly.
    act(() => typeInto(editor, 'a'.repeat(10), LINE))
    expect(rectSpy).toHaveBeenCalledTimes(1)
    expect(result.current).toBe(false)
  })
  describe('with a canvas to measure on', () => {
    /** Set per test: how far the canvas disagrees with the page, in px. */
    let error = 0
    const measureText = vi.fn((text: string) => ({ width: text.length * 10 + error }))

    beforeEach(() => {
      error = 0
      measureText.mockClear()
      vi.stubGlobal(
        'OffscreenCanvas',
        class {
          getContext = () => ({ font: '', letterSpacing: '', measureText })
        }
      )
      vi.mocked(window.getComputedStyle).mockImplementation((() => ({
        font: '400 14px sans-serif',
        letterSpacing: 'normal',
        lineHeight: `${LINE}px`
      })) as unknown as typeof window.getComputedStyle)
    })

    afterEach(() => vi.unstubAllGlobals())

    // The module keeps its first context, so every case shares `measureText`.
    it.each([0, 20, -20])(
      'collapses at the same character when the canvas is %ipx off, without probing before',
      off => {
        error = off
        const editor = makeEditor('x'.repeat(40), LINE * 2)
        const { result } = mount(editor)
        const append = vi.spyOn(window.document.body, 'appendChild')

        expect(result.current).toBe(true)

        // 200px track: nothing at or under 176px may stay grown, nothing over it may collapse.
        for (let length = 39; length >= 18; length -= 1) {
          act(() => typeInto(editor, 'x'.repeat(length), LINE))
          expect(result.current, `${length} chars`).toBe(true)

          if (length > 22) {
            expect(append, `${length} chars`).not.toHaveBeenCalled()
          }
        }

        act(() => typeInto(editor, 'x'.repeat(17), LINE))
        expect(result.current).toBe(false)
        expect(append).toHaveBeenCalled()
      }
    )

    it('asks the page when the font cannot be written as a canvas font', () => {
      vi.mocked(window.getComputedStyle).mockImplementation((() => ({
        font: '',
        letterSpacing: 'normal',
        lineHeight: `${LINE}px`
      })) as unknown as typeof window.getComputedStyle)
      const editor = makeEditor('x'.repeat(40), LINE * 2)
      const { result } = mount(editor)

      act(() => typeInto(editor, 'x'.repeat(30), LINE))
      expect(measureText).not.toHaveBeenCalled()
      expect(result.current).toBe(true)
      act(() => typeInto(editor, 'x'.repeat(10), LINE))
      expect(result.current).toBe(false)
    })
  })

  it.each([
    ['text on the second line', 'a<br>b', true],
    ['two breaks', 'a<br><br>', true],
    ['a break before any text', '<br>b', true],
    ['a chip on the second line', 'a<br><span data-ref-text="@file:`x`">x</span>', true],
    ['an emptied second line', 'a<br>', false],
    ['a wrapped single line', '<div>a<br></div>', true],
    ['no break', 'a', false]
  ])('%s: grown stays %s', (_name, html, stays) => {
    const editor = makeEditor('x'.repeat(40), LINE * 2)
    const { result } = mount(editor)

    act(() => {
      editor.innerHTML = html
      // Chromium leaves an empty text node behind a deleted last character.
      editor.append('')
      editor.dispatchEvent(new Event('input'))
    })

    expect(result.current).toBe(stays)
  })
})
