import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { Field, FieldHint } from '@/components/ui/field'
import {
  Sheet,
  SheetCloseButton,
  SheetContent,
  SheetDescription,
  SheetFooter,
  SheetHeader,
  SheetTitle,
  useSheetExitPayload
} from '@/components/ui/sheet'
import {
  collectSheetRevealTargets,
  parseTranslateX,
  SHEET_CLOSE_BUTTON_LEAD_MS,
  SHEET_CLOSE_ENTER_DELAY_MS,
  SHEET_CLOSE_ENTER_MS,
  SHEET_CLOSE_ENTER_STROKE_GAP_MS,
  SHEET_CLOSE_EXIT_FADE_MS,
  SHEET_CLOSE_EXIT_STROKE_GAP_MS,
  SHEET_CLOSE_EXIT_STROKE_MS,
  SHEET_CLOSE_STROKE_LENGTH,
  SHEET_ENTER_EASE,
  SHEET_ENTER_MS,
  SHEET_EXIT_EASE,
  SHEET_EXIT_MS,
  SHEET_LINE_BASE_DELAY_MS,
  SHEET_LINE_DURATION_MS,
  SHEET_SCRIM_ENTER_MS,
  SHEET_SCRIM_EXIT_MS,
  SHEET_WIPE_DELAY_MS,
  SHEET_WIPE_DURATION_MS,
  SHEET_WIPE_EASE,
  sheetLineDelayMs
} from '@/components/ui/sheet-motion'
import { I18nProvider } from '@/i18n'

interface RecordedAnimation {
  animation: FakeAnimation
  element: Element
  keyframes: Keyframe[]
  options: KeyframeAnimationOptions
}

interface FakeAnimation {
  cancel: ReturnType<typeof vi.fn>
  finish: () => void
  oncancel: ((this: Animation, ev: AnimationPlaybackEvent) => unknown) | null
  onfinish: ((this: Animation, ev: AnimationPlaybackEvent) => unknown) | null
  pause: ReturnType<typeof vi.fn>
  play: ReturnType<typeof vi.fn>
  playState: AnimationPlayState
}

function installFakeAnimate() {
  const recorded: RecordedAnimation[] = []
  const original = Element.prototype.animate

  const spy = vi.fn(function (
    this: Element,
    keyframes: Keyframe[] | PropertyIndexedKeyframes | null,
    options?: number | KeyframeAnimationOptions
  ) {
    const fake: FakeAnimation = {
      cancel: vi.fn(() => {
        fake.playState = 'idle'
      }),
      finish: () => {
        fake.playState = 'finished'
        fake.onfinish?.call(fake as unknown as Animation, {} as AnimationPlaybackEvent)
      },
      oncancel: null,
      onfinish: null,
      pause: vi.fn(() => {
        fake.playState = 'paused'
      }),
      play: vi.fn(() => {
        fake.playState = 'running'
      }),
      playState: 'running'
    }

    recorded.push({
      animation: fake,
      element: this,
      keyframes: Array.isArray(keyframes) ? keyframes : [],
      options: typeof options === 'number' ? { duration: options } : (options ?? {})
    })

    return fake as unknown as Animation
  })

  Element.prototype.animate = spy as unknown as typeof Element.prototype.animate

  return {
    recorded,
    restore: () => {
      Element.prototype.animate = original
    }
  }
}

function stubReducedMotion(reduced: boolean) {
  const original = window.matchMedia

  window.matchMedia = vi.fn((query: string) => ({
    addEventListener: vi.fn(),
    addListener: vi.fn(),
    dispatchEvent: vi.fn(),
    matches: query === '(prefers-reduced-motion: reduce)' ? reduced : false,
    media: query,
    onchange: null,
    removeEventListener: vi.fn(),
    removeListener: vi.fn()
  })) as typeof window.matchMedia

  return () => {
    window.matchMedia = original
  }
}

describe('sheetLineDelayMs', () => {
  it('eases out delays so gaps shrink monotonically toward the bottom', () => {
    const delays = Array.from({ length: 11 }, (_, i) => sheetLineDelayMs(i, 11))

    expect(delays[0]).toBe(SHEET_LINE_BASE_DELAY_MS)
    expect(delays[10]).toBeCloseTo(90 + 35 * 10 * 0.75, 5)

    for (let i = 1; i < delays.length - 1; i += 1) {
      const prevGap = delays[i]! - delays[i - 1]!
      const nextGap = delays[i + 1]! - delays[i]!

      expect(nextGap).toBeLessThan(prevGap)
    }
  })

  it('handles zero or one line without returning NaN', () => {
    expect(sheetLineDelayMs(0, 0)).toBe(SHEET_LINE_BASE_DELAY_MS)
    expect(sheetLineDelayMs(0, 1)).toBe(SHEET_LINE_BASE_DELAY_MS)
  })
})

describe('parseTranslateX', () => {
  it('reads horizontal offsets from 2d and 3d CSS matrix strings', () => {
    expect(parseTranslateX('none')).toBe(0)
    expect(parseTranslateX('')).toBe(0)
    expect(parseTranslateX('matrix(1, 0, 0, 1, 184.5, 0)')).toBe(184.5)
    expect(parseTranslateX('matrix3d(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 240, 0, 0, 1)')).toBe(240)
  })
})

describe('collectSheetRevealTargets', () => {
  it('collects title, visible description, field children, fieldsets, disclosures and footer in DOM order', () => {
    const { container } = render(
      <div>
        <div data-sheet-scroll="">
          <div data-slot="sheet-header">
            <h2 data-slot="sheet-title">Edit routine</h2>
            <p className="sr-only" data-slot="sheet-description">
              Hidden description
            </p>
          </div>
          <Field htmlFor="name" label="Name">
            <input id="name" />
            <FieldHint>Shown below input</FieldHint>
          </Field>
          <fieldset data-sheet-reveal="children">
            <legend>Frequency</legend>
            <div>Controls</div>
          </fieldset>
          <details>
            <summary>Advanced</summary>
            <Field htmlFor="inner" label="Hidden inside collapsed details">
              <input id="inner" />
            </Field>
          </details>
        </div>
        <div data-sheet-footer="">
          <button type="button">Save</button>
        </div>
      </div>
    )

    const root = container.firstElementChild as HTMLElement
    const { footer, lines, scroll } = collectSheetRevealTargets(root)

    expect(scroll).toBe(root.querySelector('[data-sheet-scroll]'))
    expect(footer).toBe(root.querySelector('[data-sheet-footer]'))
    expect(lines.map(el => el.tagName.toLowerCase())).toEqual(['h2', 'label', 'input', 'p', 'legend', 'div', 'details'])
  })

  it('deduplicates nested reveal matches so a wrapped title is not animated twice', () => {
    const { container } = render(
      <div>
        <div data-sheet-reveal="line">
          <h2 data-slot="sheet-title">Gmail</h2>
          <p>Read and send email</p>
        </div>
        <div data-sheet-scroll="">
          <div data-sheet-reveal="children">
            <section>Card 1</section>
            <section>Card 2</section>
          </div>
        </div>
      </div>
    )

    const root = container.firstElementChild as HTMLElement
    const { lines } = collectSheetRevealTargets(root)

    expect(lines.map(el => el.tagName.toLowerCase())).toEqual(['div', 'section', 'section'])
  })
})

describe('SheetContent right-side motion', () => {
  let fakeAnimate: ReturnType<typeof installFakeAnimate>
  let restoreMedia: () => void

  beforeEach(() => {
    fakeAnimate = installFakeAnimate()
    restoreMedia = stubReducedMotion(false)
  })

  afterEach(() => {
    cleanup()
    fakeAnimate.restore()
    restoreMedia()
  })

  it('runs enter slide+fade, scrim, line stagger, footer, wipe mask, and drawn close × animations', () => {
    render(
      <I18nProvider>
        <Sheet open>
          <SheetContent side="right">
            <div data-sheet-scroll="">
              <SheetHeader>
                <SheetTitle>Edit routine</SheetTitle>
                <SheetDescription>Changes apply from the next run.</SheetDescription>
              </SheetHeader>
              <Field htmlFor="r-name" label="Name">
                <input id="r-name" />
              </Field>
            </div>
            <SheetFooter>
              <button type="button">Cancel</button>
              <button type="button">Save</button>
            </SheetFooter>
          </SheetContent>
        </Sheet>
      </I18nProvider>
    )

    const content = screen.getByRole('dialog')
    const overlay = globalThis.document.querySelector('[data-slot="sheet-overlay"]') as HTMLElement
    const scroll = content.querySelector('[data-sheet-scroll]') as HTMLElement
    const footer = content.querySelector('[data-slot="sheet-footer"]') as HTMLElement
    const svg = content.querySelector('[data-slot="sheet-close-icon"]') as SVGSVGElement
    const stroke0 = svg.querySelector('[data-sheet-close-stroke="0"]') as SVGLineElement
    const stroke1 = svg.querySelector('[data-sheet-close-stroke="1"]') as SVGLineElement

    const findAnim = (el: Element) => fakeAnimate.recorded.find(entry => entry.element === el)

    const sheetAnim = findAnim(content)
    expect(sheetAnim?.options).toMatchObject({ duration: SHEET_ENTER_MS, easing: SHEET_ENTER_EASE })
    expect(sheetAnim?.keyframes).toEqual([
      { opacity: 0, transform: 'translateX(100%)' },
      { opacity: 1, transform: 'translateX(0)' }
    ])

    const overlayAnim = findAnim(overlay)
    expect(overlayAnim?.options).toMatchObject({ duration: SHEET_SCRIM_ENTER_MS, easing: 'ease-out' })

    // 4 lines above footer: title, description, label, input.
    const titleAnim = findAnim(content.querySelector('[data-slot="sheet-title"]')!)
    const inputAnim = findAnim(content.querySelector('#r-name')!)
    const footerAnim = findAnim(footer)

    expect(titleAnim?.options).toMatchObject({
      delay: SHEET_LINE_BASE_DELAY_MS,
      duration: SHEET_LINE_DURATION_MS,
      easing: SHEET_ENTER_EASE
    })
    expect(footerAnim?.options.delay).toBe(inputAnim?.options.delay)

    const wipeAnim = findAnim(scroll)
    expect(scroll.dataset.sheetWiping).toBe('true')
    expect(wipeAnim?.keyframes).toEqual([{ '--wipe': '0%' }, { '--wipe': '140%' }])
    expect(wipeAnim?.options).toMatchObject({
      delay: SHEET_WIPE_DELAY_MS,
      duration: SHEET_WIPE_DURATION_MS,
      easing: SHEET_WIPE_EASE
    })

    act(() => {
      wipeAnim?.animation.finish()
    })
    expect(scroll.dataset.sheetWiping).toBeUndefined()

    expect(findAnim(svg)?.options).toMatchObject({
      delay: SHEET_CLOSE_ENTER_DELAY_MS,
      duration: SHEET_CLOSE_ENTER_MS,
      easing: 'ease-out'
    })
    expect(findAnim(stroke0)?.options).toMatchObject({
      delay: SHEET_CLOSE_ENTER_DELAY_MS,
      duration: SHEET_CLOSE_ENTER_MS
    })
    expect(findAnim(stroke1)?.options).toMatchObject({
      delay: SHEET_CLOSE_ENTER_DELAY_MS + SHEET_CLOSE_ENTER_STROKE_GAP_MS,
      duration: SHEET_CLOSE_ENTER_MS
    })
  })

  it('erases the × and leads sheet exit by 70ms when closed via ×, but exits immediately on Escape', () => {
    const onExitComplete = vi.fn()

    function Harness({ initialOpen = true }: { initialOpen?: boolean }) {
      return (
        <I18nProvider>
          <Sheet defaultOpen={initialOpen}>
            <SheetContent onExitComplete={onExitComplete} side="right">
              <SheetHeader>
                <SheetTitle>Details</SheetTitle>
              </SheetHeader>
            </SheetContent>
          </Sheet>
        </I18nProvider>
      )
    }

    render(<Harness />)
    const content = screen.getByRole('dialog')
    const overlay = globalThis.document.querySelector('[data-slot="sheet-overlay"]') as HTMLElement
    const svg = content.querySelector('[data-slot="sheet-close-icon"]') as SVGSVGElement
    const stroke0 = svg.querySelector('[data-sheet-close-stroke="0"]') as SVGLineElement
    const stroke1 = svg.querySelector('[data-sheet-close-stroke="1"]') as SVGLineElement

    const enterCount = fakeAnimate.recorded.length
    fireEvent.click(screen.getByRole('button', { name: 'Close' }))

    const exitEntries = fakeAnimate.recorded.slice(enterCount)
    const byEl = (el: Element) => exitEntries.find(entry => entry.element === el)

    expect(byEl(svg)?.options).toMatchObject({ duration: SHEET_CLOSE_EXIT_FADE_MS, easing: 'ease-in' })
    expect(byEl(stroke0)?.options).toMatchObject({
      delay: 0,
      duration: SHEET_CLOSE_EXIT_STROKE_MS,
      easing: 'ease-in'
    })
    expect(byEl(stroke0)?.keyframes[1]).toEqual({ strokeDashoffset: SHEET_CLOSE_STROKE_LENGTH })
    expect(byEl(stroke1)?.options).toMatchObject({
      delay: SHEET_CLOSE_EXIT_STROKE_GAP_MS,
      duration: SHEET_CLOSE_EXIT_STROKE_MS,
      easing: 'ease-in'
    })

    const sheetExit = byEl(content)
    const scrimExit = byEl(overlay)
    expect(sheetExit?.options).toMatchObject({
      delay: SHEET_CLOSE_BUTTON_LEAD_MS,
      duration: SHEET_EXIT_MS,
      easing: SHEET_EXIT_EASE
    })
    expect(scrimExit?.options).toMatchObject({
      delay: SHEET_CLOSE_BUTTON_LEAD_MS,
      duration: SHEET_SCRIM_EXIT_MS,
      easing: 'ease-in'
    })
    expect(screen.getByRole('dialog')).toBeTruthy()
    expect(onExitComplete).not.toHaveBeenCalled()

    act(() => {
      sheetExit?.animation.finish()
    })
    expect(onExitComplete).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('dialog')).toBeNull()

    // Now verify Escape close has 0ms lead and no × erase animation.
    fakeAnimate.recorded.length = 0
    cleanup()
    onExitComplete.mockClear()

    render(<Harness />)
    const content2 = screen.getByRole('dialog')
    const svg2 = content2.querySelector('[data-slot="sheet-close-icon"]') as SVGSVGElement
    const beforeEsc = fakeAnimate.recorded.length

    fireEvent.keyDown(content2, { key: 'Escape' })
    const escEntries = fakeAnimate.recorded.slice(beforeEsc)

    expect(escEntries.find(entry => entry.element === svg2)).toBeUndefined()
    expect(escEntries.find(entry => entry.element === content2)?.options).toMatchObject({
      delay: 0,
      duration: SHEET_EXIT_MS,
      easing: SHEET_EXIT_EASE
    })
  })

  it('wires custom SheetCloseButton (ConnectionSheet pattern) to the same 70ms × erase exit', () => {
    const onClose = vi.fn()
    const { rerender } = render(
      <I18nProvider>
        <Sheet onOpenChange={next => !next && onClose()} open>
          <SheetContent showCloseButton={false} side="right">
            <SheetCloseButton aria-label="Close" onClick={onClose} />
            <SheetHeader>
              <SheetTitle>Slack</SheetTitle>
            </SheetHeader>
          </SheetContent>
        </Sheet>
      </I18nProvider>
    )

    const content = screen.getByRole('dialog')
    const svg = content.querySelector('[data-slot="sheet-close-icon"]') as SVGSVGElement
    const beforeClick = fakeAnimate.recorded.length

    fireEvent.click(screen.getByRole('button', { name: 'Close' }))
    expect(onClose).toHaveBeenCalledTimes(1)

    rerender(
      <I18nProvider>
        <Sheet onOpenChange={next => !next && onClose()} open={false}>
          <SheetContent showCloseButton={false} side="right">
            <SheetCloseButton aria-label="Close" onClick={onClose} />
            <SheetHeader>
              <SheetTitle>Slack</SheetTitle>
            </SheetHeader>
          </SheetContent>
        </Sheet>
      </I18nProvider>
    )

    const exitEntries = fakeAnimate.recorded.slice(beforeClick)
    expect(exitEntries.find(entry => entry.element === svg)?.options.duration).toBe(SHEET_CLOSE_EXIT_FADE_MS)
    expect(exitEntries.find(entry => entry.element === content)?.options.delay).toBe(SHEET_CLOSE_BUTTON_LEAD_MS)
  })

  it('reverses smoothly from the live computed transform when closed mid-enter or reopened mid-exit', () => {
    const onExitComplete = vi.fn()
    const renderControlled = (open: boolean) => (
      <I18nProvider>
        <Sheet open={open}>
          <SheetContent onExitComplete={onExitComplete} side="right">
            <div data-sheet-scroll="">
              <SheetHeader>
                <SheetTitle>Routine</SheetTitle>
              </SheetHeader>
            </div>
          </SheetContent>
        </Sheet>
      </I18nProvider>
    )

    const { rerender } = render(renderControlled(true))
    const content = screen.getByRole('dialog')
    const overlay = globalThis.document.querySelector('[data-slot="sheet-overlay"]') as HTMLElement
    const scroll = content.querySelector('[data-sheet-scroll]') as HTMLElement
    const title = content.querySelector('[data-slot="sheet-title"]') as HTMLElement
    const enterAnims = [...fakeAnimate.recorded]
    const revealEls = new Set<Element>([title, scroll])
    const panelEnter = enterAnims.filter(entry => entry.element === content || entry.element === overlay)
    const revealEnter = enterAnims.filter(entry => revealEls.has(entry.element))

    expect(revealEnter).toHaveLength(2)

    // Simulate closing mid-enter at tx=180px, opacity=0.62, scrim=0.55.
    const computedSpy = vi.spyOn(window, 'getComputedStyle').mockImplementation((el: Element) => {
      if (el === content) {
        return { opacity: '0.62', transform: 'matrix(1, 0, 0, 1, 180, 0)' } as CSSStyleDeclaration
      }

      if (el === overlay) {
        return { opacity: '0.55' } as CSSStyleDeclaration
      }

      return { opacity: '1', strokeDashoffset: '0', transform: 'none' } as CSSStyleDeclaration
    })

    const beforeClose = fakeAnimate.recorded.length
    rerender(renderControlled(false))

    for (const entry of panelEnter) {
      expect(entry.animation.cancel).toHaveBeenCalled()
    }

    // The unfinished line reveal and wipe freeze where they are instead of snapping to fully shown.
    for (const entry of revealEnter) {
      expect(entry.animation.cancel).not.toHaveBeenCalled()
      expect(entry.animation.playState).toBe('paused')
    }

    expect(scroll.dataset.sheetWiping).toBe('true')

    const exitEntries = fakeAnimate.recorded.slice(beforeClose)
    const exitEntry = exitEntries.find(entry => entry.element === content)
    expect(exitEntry?.keyframes[0]).toEqual({ opacity: 0.62, transform: 'translateX(180px)' })
    expect(exitEntries.filter(entry => revealEls.has(entry.element))).toEqual([])

    // Simulate reopening mid-exit at tx=260px, opacity=0.4.
    computedSpy.mockImplementation((el: Element) => {
      if (el === content) {
        return { opacity: '0.4', transform: 'matrix(1, 0, 0, 1, 260, 0)' } as CSSStyleDeclaration
      }

      if (el === overlay) {
        return { opacity: '0.35' } as CSSStyleDeclaration
      }

      return { opacity: '1', strokeDashoffset: '0', transform: 'none' } as CSSStyleDeclaration
    })

    const beforeReopen = fakeAnimate.recorded.length
    rerender(renderControlled(true))

    expect(exitEntry?.animation.cancel).toHaveBeenCalled()
    expect(onExitComplete).not.toHaveBeenCalled()

    const reopenEntries = fakeAnimate.recorded.slice(beforeReopen)
    const reopenEntry = reopenEntries.find(entry => entry.element === content)
    expect(reopenEntry?.keyframes[0]).toEqual({ opacity: 0.4, transform: 'translateX(260px)' })
    expect(reopenEntry?.keyframes[1]).toEqual({ opacity: 1, transform: 'translateX(0)' })

    // The frozen reveal plays on from where it stopped; nothing restarts from hidden.
    expect(reopenEntries.filter(entry => revealEls.has(entry.element))).toEqual([])

    for (const entry of revealEnter) {
      expect(entry.animation.play).toHaveBeenCalledTimes(1)
      expect(entry.animation.playState).toBe('running')
    }

    expect(scroll.dataset.sheetWiping).toBe('true')

    // A close that runs to the end drops the reveal and its wipe mask with the sheet.
    rerender(renderControlled(false))
    const finalExit = fakeAnimate.recorded.findLast(entry => entry.element === content)

    act(() => {
      finalExit?.animation.finish()
    })

    expect(onExitComplete).toHaveBeenCalledTimes(1)

    for (const entry of revealEnter) {
      expect(entry.animation.cancel).toHaveBeenCalled()
    }

    expect(scroll.dataset.sheetWiping).toBeUndefined()

    computedSpy.mockRestore()
  })

  it('leaves a finished reveal alone when the sheet closes and reopens mid-exit', () => {
    const renderControlled = (open: boolean) => (
      <I18nProvider>
        <Sheet open={open}>
          <SheetContent side="right">
            <div data-sheet-scroll="">
              <SheetHeader>
                <SheetTitle>Routine</SheetTitle>
              </SheetHeader>
            </div>
          </SheetContent>
        </Sheet>
      </I18nProvider>
    )

    const { rerender } = render(renderControlled(true))
    const content = screen.getByRole('dialog')
    const revealEls = new Set<Element>([
      content.querySelector('[data-slot="sheet-title"]')!,
      content.querySelector('[data-sheet-scroll]')!
    ])
    const revealEnter = fakeAnimate.recorded.filter(entry => revealEls.has(entry.element))

    act(() => {
      for (const entry of revealEnter) {
        entry.animation.finish()
      }
    })

    rerender(renderControlled(false))
    const beforeReopen = fakeAnimate.recorded.length
    rerender(renderControlled(true))

    // play() on a finished animation rewinds it, which would blank every line and wipe again.
    for (const entry of revealEnter) {
      expect(entry.animation.pause).not.toHaveBeenCalled()
      expect(entry.animation.play).not.toHaveBeenCalled()
    }

    expect(fakeAnimate.recorded.slice(beforeReopen).filter(entry => revealEls.has(entry.element))).toEqual([])
  })

  it('carries a half-drawn × from its live state through an Escape close and a reopen', () => {
    const renderControlled = (open: boolean) => (
      <I18nProvider>
        <Sheet open={open}>
          <SheetContent side="right">
            <SheetHeader>
              <SheetTitle>Routine</SheetTitle>
            </SheetHeader>
          </SheetContent>
        </Sheet>
      </I18nProvider>
    )

    const { rerender } = render(renderControlled(true))
    const content = screen.getByRole('dialog')
    const svg = content.querySelector('[data-slot="sheet-close-icon"]') as SVGSVGElement
    const stroke0 = svg.querySelector('[data-sheet-close-stroke="0"]') as SVGLineElement
    const stroke1 = svg.querySelector('[data-sheet-close-stroke="1"]') as SVGLineElement
    const closeEls = new Set<Element>([svg, stroke0, stroke1])
    const enterClose = fakeAnimate.recorded.filter(entry => closeEls.has(entry.element))

    // The × is still drawing: faded to 0.3, first stroke 10/16 drawn, second not started.
    const computedSpy = vi.spyOn(window, 'getComputedStyle').mockImplementation((el: Element) => {
      if (el === svg) {
        return { opacity: '0.3' } as CSSStyleDeclaration
      }

      if (el === stroke0) {
        return { strokeDashoffset: '6' } as CSSStyleDeclaration
      }

      if (el === stroke1) {
        return { strokeDashoffset: '16' } as CSSStyleDeclaration
      }

      return { opacity: '1', strokeDashoffset: '0', transform: 'none' } as CSSStyleDeclaration
    })

    const beforeClose = fakeAnimate.recorded.length
    rerender(renderControlled(false))
    const closeEntries = fakeAnimate.recorded.slice(beforeClose).filter(entry => closeEls.has(entry.element))
    const keyframesOf = (entries: RecordedAnimation[], el: Element) =>
      entries.find(entry => entry.element === el)?.keyframes

    for (const entry of enterClose) {
      expect(entry.animation.cancel).toHaveBeenCalled()
    }

    // Escape erases nothing: the × stays exactly as drawn so far while the sheet leaves.
    expect(keyframesOf(closeEntries, svg)).toEqual([{ opacity: 0.3 }, { opacity: 0.3 }])
    expect(keyframesOf(closeEntries, stroke0)).toEqual([{ strokeDashoffset: 6 }, { strokeDashoffset: 6 }])
    expect(keyframesOf(closeEntries, stroke1)).toEqual([{ strokeDashoffset: 16 }, { strokeDashoffset: 16 }])

    const beforeReopen = fakeAnimate.recorded.length
    rerender(renderControlled(true))
    const reopenEntries = fakeAnimate.recorded.slice(beforeReopen).filter(entry => closeEls.has(entry.element))

    for (const entry of closeEntries) {
      expect(entry.animation.cancel).toHaveBeenCalled()
    }

    // Reopening draws on from there, at once, instead of hiding the × and redrawing it after 189ms.
    expect(keyframesOf(reopenEntries, svg)).toEqual([{ opacity: 0.3 }, { opacity: 1 }])
    expect(keyframesOf(reopenEntries, stroke0)).toEqual([{ strokeDashoffset: 6 }, { strokeDashoffset: 0 }])
    expect(keyframesOf(reopenEntries, stroke1)).toEqual([{ strokeDashoffset: 16 }, { strokeDashoffset: 0 }])

    for (const entry of reopenEntries) {
      expect(entry.options.delay ?? 0).toBe(0)
    }

    computedSpy.mockRestore()
  })

  it('makes a closing sheet inert, so its retained form takes no keys while it slides out, and live again on reopen', () => {
    const renderControlled = (open: boolean) => (
      <I18nProvider>
        <Sheet open={open}>
          <SheetContent side="right">
            <SheetHeader>
              <SheetTitle>Routine</SheetTitle>
            </SheetHeader>
            <form>
              <input aria-label="Name" />
              <button type="submit">Save</button>
            </form>
          </SheetContent>
        </Sheet>
      </I18nProvider>
    )

    const { rerender } = render(renderControlled(true))
    const content = screen.getByRole('dialog')

    expect(content.hasAttribute('inert')).toBe(false)

    rerender(renderControlled(false))
    expect(screen.getByRole('dialog', { hidden: true })).toBe(content)
    expect(content.hasAttribute('inert')).toBe(true)

    rerender(renderControlled(true))
    expect(content.hasAttribute('inert')).toBe(false)
  })

  it('useSheetExitPayload follows the live payload, keeps the last one through the exit, then releases it', () => {
    function PayloadHarness({ live }: { live: { title: string } | null }) {
      const { payload, release } = useSheetExitPayload(live)

      return (
        <I18nProvider>
          <output data-testid="retained">{payload?.title ?? ''}</output>
          <Sheet open={live !== null}>
            <SheetContent onExitComplete={release} side="right">
              <SheetHeader>{payload ? <SheetTitle>{payload.title}</SheetTitle> : null}</SheetHeader>
            </SheetContent>
          </Sheet>
        </I18nProvider>
      )
    }

    const { rerender } = render(<PayloadHarness live={{ title: 'Gmail' }} />)
    const retained = () => screen.getByTestId('retained').textContent

    expect(screen.getByRole('dialog').textContent).toContain('Gmail')

    rerender(<PayloadHarness live={{ title: 'Slack' }} />)
    expect(screen.getByRole('dialog').textContent).toContain('Slack')

    // Closed: the body keeps the last payload while the panel slides away.
    rerender(<PayloadHarness live={null} />)
    const content = screen.getByRole('dialog')
    expect(content.textContent).toContain('Slack')
    expect(retained()).toBe('Slack')

    act(() => {
      fakeAnimate.recorded.findLast(entry => entry.element === content)?.animation.finish()
    })

    expect(screen.queryByRole('dialog')).toBeNull()
    expect(retained()).toBe('')

    rerender(<PayloadHarness live={{ title: 'Notion' }} />)
    expect(screen.getByRole('dialog').textContent).toContain('Notion')
  })

  it('skips all motion and unmounts immediately under prefers-reduced-motion: reduce', () => {
    restoreMedia()
    restoreMedia = stubReducedMotion(true)
    const onExitComplete = vi.fn()

    const renderControlled = (open: boolean) => (
      <I18nProvider>
        <Sheet open={open}>
          <SheetContent onExitComplete={onExitComplete} side="right">
            <div data-sheet-scroll="">
              <SheetHeader>
                <SheetTitle>Instant</SheetTitle>
              </SheetHeader>
            </div>
          </SheetContent>
        </Sheet>
      </I18nProvider>
    )

    const { rerender } = render(renderControlled(true))
    const content = screen.getByRole('dialog')
    const scroll = content.querySelector('[data-sheet-scroll]') as HTMLElement

    expect(fakeAnimate.recorded).toHaveLength(0)
    expect(scroll.dataset.sheetWiping).toBeUndefined()

    rerender(renderControlled(false))
    expect(fakeAnimate.recorded).toHaveLength(0)
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(onExitComplete).toHaveBeenCalledTimes(1)
  })

  it('leaves bottom, left, and mobile sidebar sheets untouched', () => {
    render(
      <I18nProvider>
        <Sheet open>
          <SheetContent side="bottom">
            <SheetHeader>
              <SheetTitle>Bottom sheet</SheetTitle>
            </SheetHeader>
          </SheetContent>
        </Sheet>
        <Sheet open>
          <SheetContent data-sidebar="sidebar" data-slot="sidebar" side="right">
            <SheetHeader>
              <SheetTitle>Mobile sidebar</SheetTitle>
            </SheetHeader>
          </SheetContent>
        </Sheet>
      </I18nProvider>
    )

    expect(fakeAnimate.recorded).toHaveLength(0)
    expect(globalThis.document.querySelector('[data-slot="sheet-close-icon"]')).toBeNull()
  })
})
