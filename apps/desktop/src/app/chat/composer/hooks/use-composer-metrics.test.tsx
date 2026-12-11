import { act, cleanup, render } from '@testing-library/react'
import { StrictMode, useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { COMPOSER_HEIGHT_VAR, COMPOSER_SURFACE_HEIGHT_VAR, THREAD_SETTLED_CLEARANCE_VAR } from '@/app/chat/surface-vars'

import { COMPOSER_MINIMAL_PX } from '../composer-utils'

import { useComposerMetrics } from './use-composer-metrics'

const draft = vi.hoisted(() => ({ text: '' }))
let dockHeight = 320
let dockWidth = 480
let surfaceHeight = 72

vi.mock('@assistant-ui/react', () => ({
  useAuiState: (selector: (state: { composer: { text: string } }) => unknown) => selector({ composer: draft })
}))

// Keep upstream's real shared-observer lifecycle in the StrictMode proof.
const observers: FakeResizeObserver[] = []

class FakeResizeObserver implements ResizeObserver {
  readonly targets = new Set<Element>()

  constructor(readonly callback: ResizeObserverCallback) {
    observers.push(this)
  }

  disconnect() {
    this.targets.clear()
  }

  observe(target: Element) {
    this.targets.add(target)
  }

  unobserve(target: Element) {
    this.targets.delete(target)
  }
}

const syncMetrics = () => {
  for (const observer of observers) {
    const entries = [...observer.targets].map(target => ({ target }) as ResizeObserverEntry)

    if (entries.length > 0) {
      observer.callback(entries, observer)
    }
  }
}

const rect = (height: number, width: number): DOMRect =>
  ({ bottom: height, height, left: 0, right: width, toJSON: () => ({}), top: 0, width, x: 0, y: 0 }) as DOMRect

function MetricsHarness({
  poppedOut = false,
  running,
  surfaceKey = 'session-a',
  sessionKey = surfaceKey
}: {
  poppedOut?: boolean
  running: boolean
  surfaceKey?: string
  sessionKey?: string
}) {
  const composerDockRef = useRef<HTMLDivElement | null>(null)
  const composerRef = useRef<HTMLFormElement | null>(null)
  const composerSurfaceRef = useRef<HTMLDivElement | null>(null)
  const editorRef = useRef<HTMLDivElement | null>(null)

  const fit = useComposerMetrics({
    composerDockRef,
    composerRef,
    composerSurfaceRef,
    editorRef,
    poppedOut,
    running,
    surfaceKey,
    sessionKey
  })

  return (
    <div data-chat-surface>
      <div data-slot="composer-dock" ref={composerDockRef} />
      <form data-fit={JSON.stringify(fit)} data-slot="composer-root" ref={composerRef} />
      <div data-slot="composer-surface" ref={composerSurfaceRef} />
      <div data-slot="composer-editor" ref={editorRef} />
    </div>
  )
}

const renderHarness = (running: boolean) => render(<MetricsHarness running={running} />)

const surfaceOf = (container: HTMLElement) => container.querySelector<HTMLElement>('[data-chat-surface]')!

const mockComposerRects = () =>
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    const slot = this.dataset.slot

    if (slot === 'composer-dock') {
      return rect(dockHeight, dockWidth)
    }

    if (slot === 'composer-root') {
      return rect(80, dockWidth)
    }

    if (slot === 'composer-surface') {
      return rect(surfaceHeight, 480)
    }

    return rect(28, 480)
  })

describe('useComposerMetrics', () => {
  beforeEach(() => {
    draft.text = ''
    vi.stubGlobal('ResizeObserver', FakeResizeObserver)
  })

  afterEach(() => {
    cleanup()
    draft.text = ''
    dockHeight = 320
    dockWidth = 480
    surfaceHeight = 72
    vi.restoreAllMocks()
    window.document.documentElement.style.removeProperty('--browser-ui-scale')
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.unstubAllGlobals()
    delete window.document.documentElement.dataset.hermesDesktopHost
  })

  // Native Desktop collapses its composer at main's fixed widths and never
  // splits the row into one column, whatever --composer-control-size resolves
  // to (a theme's larger base font size grows that rem token).
  it("keeps main's collapse widths in native Desktop whatever the control-size token measures", () => {
    mockComposerRects()

    const fitAt = (width: number) => {
      dockWidth = width

      const style = vi.spyOn(window, 'getComputedStyle').mockReturnValue({
        getPropertyValue: (name: string) => (name === '--composer-control-size' ? '30px' : '')
      } as unknown as CSSStyleDeclaration)

      const { container, unmount } = renderHarness(false)

      const fit = JSON.parse(container.querySelector<HTMLElement>('[data-slot="composer-root"]')!.dataset.fit!) as {
        minimal: boolean
        singleColumn: boolean
      }

      unmount()
      style.mockRestore()

      return fit
    }

    expect(fitAt(COMPOSER_MINIMAL_PX + 1)).toMatchObject({ minimal: false, singleColumn: false })
    expect(fitAt(COMPOSER_MINIMAL_PX - 1)).toMatchObject({ minimal: true, singleColumn: false })
    expect(fitAt(60)).toMatchObject({ minimal: true, singleColumn: false })
  })

  it('uses a single control column below the two-touch-target budget', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    dockWidth = 80
    mockComposerRects()
    vi.spyOn(window, 'getComputedStyle').mockReturnValue({
      getPropertyValue: () => '44px'
    } as unknown as CSSStyleDeclaration)
    const { container } = renderHarness(false)
    expect(JSON.parse(container.querySelector<HTMLElement>('[data-slot="composer-root"]')!.dataset.fit!)).toMatchObject(
      {
        minimal: true,
        singleColumn: true
      }
    )
    vi.restoreAllMocks()
  })

  it('collapses extra controls earlier when touch targets consume more width', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    dockWidth = COMPOSER_MINIMAL_PX + 1
    mockComposerRects()

    const minimalAt = (controlPx: number) => {
      const style = vi.spyOn(window, 'getComputedStyle').mockReturnValue({
        getPropertyValue: (name: string) => (name === '--composer-control-size' ? `${controlPx}px` : '')
      } as unknown as CSSStyleDeclaration)

      // Just past the point where desktop-size controls still fit.
      const { container, unmount } = renderHarness(false)

      const { minimal } = JSON.parse(
        container.querySelector<HTMLElement>('[data-slot="composer-root"]')!.dataset.fit!
      ) as {
        minimal: boolean
      }

      unmount()
      style.mockRestore()

      return minimal
    }

    expect(minimalAt(24)).toBe(false)
    expect(minimalAt(44)).toBe(true)
  })

  it('retains the running dock clearance when the turn settles, then releases it for the next run', () => {
    mockComposerRects()

    const view = renderHarness(true)
    const surface = surfaceOf(view.container)

    act(() => syncMetrics())
    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('320px')

    dockHeight = 120
    view.rerender(<MetricsHarness running={false} />)
    act(() => syncMetrics())

    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('120px')
    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('320px')

    view.rerender(<MetricsHarness running />)

    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('0px')
  })

  it('keeps the running floor active when status cleanup shrinks the dock before settlement', () => {
    mockComposerRects()

    const view = renderHarness(true)
    const surface = surfaceOf(view.container)

    act(() => syncMetrics())
    dockHeight = 120
    act(() => syncMetrics())

    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('120px')
    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('320px')

    view.rerender(<MetricsHarness running={false} />)

    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('320px')
  })

  it('releases stale settled clearance when an idle hard newline expands without a resize delivery', () => {
    mockComposerRects()

    const view = renderHarness(true)
    const surface = surfaceOf(view.container)

    act(() => syncMetrics())
    dockHeight = 120
    view.rerender(<MetricsHarness running={false} />)
    act(() => syncMetrics())

    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('320px')

    dockHeight = 200
    draft.text = 'first line\nsecond line'
    view.rerender(<MetricsHarness running={false} />)

    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('200px')
    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('0px')
  })

  it('does not carry a settled clearance into another idle session', () => {
    mockComposerRects()

    const view = renderHarness(true)
    const surface = surfaceOf(view.container)

    act(() => syncMetrics())
    dockHeight = 120
    view.rerender(<MetricsHarness running={false} />)
    act(() => syncMetrics())

    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('320px')

    view.rerender(<MetricsHarness running={false} surfaceKey="session-b" />)

    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('0px')
  })

  it('resets wrapped draft expansion on a session change while keeping the surface mounted', () => {
    draft.text = 'A wrapped draft'
    mockComposerRects()
    const view = renderHarness(false)
    const editor = view.container.querySelector<HTMLElement>('[data-slot="composer-editor"]')!
    let contentHeight = 56
    Object.defineProperty(editor, 'scrollHeight', { get: () => contentHeight })
    const stacked = () =>
      JSON.parse(view.container.querySelector<HTMLElement>('[data-slot="composer-root"]')!.dataset.fit!).stacked

    act(syncMetrics)
    expect(stacked()).toBe(true)

    // Nonempty -> nonempty does not trip the emptiness edge. The upstream
    // session reset must survive independently of this PR's clearance key.
    draft.text = 'Short draft'
    contentHeight = 28
    view.rerender(<MetricsHarness running={false} sessionKey="session-b" />)

    expect(stacked()).toBe(false)
    expect(view.container.querySelector('[data-slot="composer-editor"]')).toBe(editor)
  })

  it('republishes the dock height after StrictMode replays the cleanup', () => {
    dockHeight = 200
    surfaceHeight = 120
    mockComposerRects()

    const view = render(
      <StrictMode>
        <MetricsHarness running={false} />
      </StrictMode>
    )

    act(() => syncMetrics())

    const surface = surfaceOf(view.container)

    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('200px')
    expect(surface.style.getPropertyValue(COMPOSER_SURFACE_HEIGHT_VAR)).toBe('120px')

    view.rerender(
      <StrictMode>
        <MetricsHarness running />
      </StrictMode>
    )
    dockHeight = 80
    act(() => syncMetrics())
    view.rerender(
      <StrictMode>
        <MetricsHarness running={false} />
      </StrictMode>
    )
    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('200px')

    view.unmount()
    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('')
    expect(surface.style.getPropertyValue(COMPOSER_SURFACE_HEIGHT_VAR)).toBe('')
    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('')
  })

  it('skips the write when the bucketed height is unchanged within one mount', () => {
    dockHeight = 200
    surfaceHeight = 120
    mockComposerRects()

    const { container } = render(<MetricsHarness running={false} />)

    act(() => syncMetrics())

    const setProperty = vi.spyOn(surfaceOf(container).style, 'setProperty')

    act(() => syncMetrics())

    expect(setProperty).not.toHaveBeenCalled()
  })

  it('clears retained clearance while a floating composer still follows its progressive width fit', () => {
    mockComposerRects()

    const view = renderHarness(true)
    const surface = surfaceOf(view.container)

    dockHeight = 120
    view.rerender(<MetricsHarness running={false} />)
    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('320px')

    view.rerender(<MetricsHarness poppedOut running={false} />)
    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('0px')
    expect(surface.style.getPropertyValue(COMPOSER_SURFACE_HEIGHT_VAR)).toBe('0px')
    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('0px')

    for (const width of [600, 480, 300, 240, 160, 600]) {
      dockWidth = width
      act(() => syncMetrics())
      expect(
        JSON.parse(view.container.querySelector<HTMLElement>('[data-slot="composer-root"]')!.dataset.fit!)
      ).toEqual({
        compactPill: width < 560,
        foldVoice: width < 260,
        minimal: width < 180,
        singleColumn: false,
        stacked: width < 320,
        tight: width < 320
      })
      expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('0px')
    }

    view.rerender(<MetricsHarness running={false} />)
    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('120px')
    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('0px')
  })

  it('distinguishes a taller writing area from text wrapping and still collapses an emptied draft', () => {
    draft.text = 'Hello'
    dockHeight = 180
    surfaceHeight = 148
    mockComposerRects()
    const { container, rerender } = renderHarness(false)
    const editor = container.querySelector<HTMLElement>('[data-slot="composer-editor"]')!
    editor.style.minHeight = '72px'
    let contentHeight = 72
    Object.defineProperty(editor, 'scrollHeight', { get: () => contentHeight })

    const stacked = () =>
      JSON.parse(container.querySelector<HTMLElement>('[data-slot="composer-root"]')!.dataset.fit!).stacked

    act(syncMetrics)
    expect(stacked()).toBe(false)
    contentHeight = 96
    act(syncMetrics)
    expect(stacked()).toBe(true)

    draft.text = ''
    contentHeight = 72
    rerender(<MetricsHarness running={false} />)
    act(syncMetrics)
    expect(stacked()).toBe(false)
  })

  it('converts measured heights and fit width from screen px to CSS px under Webapp UI scale and resyncs on zoom change', () => {
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.5')

    let onZoomChanged: (() => void) | undefined
    const unsubscribe = vi.fn()
    Object.assign(window, {
      hermesDesktop: {
        zoom: {
          onChanged: (callback: () => void) => {
            onZoomChanged = callback

            return unsubscribe
          }
        }
      }
    })

    dockHeight = 300
    surfaceHeight = 180
    dockWidth = (COMPOSER_MINIMAL_PX - 1) * 1.5
    mockComposerRects()
    const { container, unmount } = renderHarness(false)

    act(syncMetrics)

    const surface = surfaceOf(container)
    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('200px')
    expect(surface.style.getPropertyValue(COMPOSER_SURFACE_HEIGHT_VAR)).toBe('120px')
    const fit = () => JSON.parse(container.querySelector<HTMLElement>('[data-slot="composer-root"]')!.dataset.fit!)
    expect(fit()).toMatchObject({ minimal: true })

    window.document.documentElement.style.setProperty('--browser-ui-scale', '1')
    act(() => onZoomChanged?.())

    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('304px')
    expect(surface.style.getPropertyValue(COMPOSER_SURFACE_HEIGHT_VAR)).toBe('184px')
    expect(fit()).toMatchObject({ minimal: false })

    unmount()
    expect(unsubscribe).toHaveBeenCalledTimes(1)
  })

  it('uses one layout snapshot per element when zoom boxes change within a sync', () => {
    mockComposerRects()
    const view = renderHarness(true)
    const surface = surfaceOf(view.container)

    window.document.documentElement.style.setProperty('--browser-ui-scale', '2')

    // WebKit can still report the previous zoom's box in the task that sets
    // the new scale. Conversion must use that box, not a second layout read.
    for (const [slot, height, width] of [
      ['composer-dock', 320, 480],
      ['composer-root', 80, 480],
      ['composer-surface', 72, 480]
    ] as const) {
      const element = view.container.querySelector<HTMLElement>(`[data-slot="${slot}"]`)!
      Object.defineProperties(element, {
        offsetHeight: { configurable: true, value: height },
        offsetWidth: { configurable: true, value: width }
      })
      Object.defineProperty(element, 'getBoundingClientRect', {
        configurable: true,
        value: vi
          .fn()
          .mockReturnValueOnce(rect(height * 1.5, width * 1.5))
          .mockReturnValue(rect(height * 2, width * 2))
      })
    }

    act(syncMetrics)
    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('320px')
    expect(surface.style.getPropertyValue(COMPOSER_SURFACE_HEIGHT_VAR)).toBe('72px')
    expect(
      JSON.parse(view.container.querySelector<HTMLElement>('[data-slot="composer-root"]')!.dataset.fit!)
    ).toMatchObject({
      compactPill: true,
      stacked: false
    })
  })

  it('retains CSS-pixel clearance through scaled status cleanup and settlement, then releases it for the next run', () => {
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.5')
    dockHeight = 480
    mockComposerRects()
    const view = renderHarness(true)
    const surface = surfaceOf(view.container)

    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('320px')
    dockHeight = 180
    act(syncMetrics)
    expect(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)).toBe('120px')
    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('320px')

    view.rerender(<MetricsHarness running={false} />)
    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('320px')
    view.rerender(<MetricsHarness running />)
    expect(surface.style.getPropertyValue(THREAD_SETTLED_CLEARANCE_VAR)).toBe('0px')
  })
})
