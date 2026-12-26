import { act, cleanup, render } from '@testing-library/react'
import { Profiler, type ProfilerOnRenderCallback, useState } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { group, split } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { $collapsedTreeSides, $hiddenTreePanes, $layoutTree, setTreeSideCollapsed } from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes, setPaneRouteCollapsed } from '@/components/pane-shell/tree/store-route-collapse'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE } from '@/lib/renderer-loop-pause'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { installWindowStateBridge, setDocumentHidden, type WindowStateBridge } from '../../test/window-state'

import { PortalStatusGlyph } from './portal-status-glyph'

interface ReducedMotionStub {
  setMatches: (matches: boolean) => void
}

function installReducedMotion(initial: boolean): ReducedMotionStub {
  let matches = initial
  const listeners = new Set<(event: MediaQueryListEvent) => void>()

  vi.stubGlobal(
    'matchMedia',
    vi.fn((query: string) => ({
      addEventListener: (_event: string, listener: (event: MediaQueryListEvent) => void) => {
        listeners.add(listener)
      },
      get matches() {
        return query === '(prefers-reduced-motion: reduce)' ? matches : false
      },
      media: query,
      onchange: null,
      removeEventListener: (_event: string, listener: (event: MediaQueryListEvent) => void) => {
        listeners.delete(listener)
      }
    }))
  )

  return {
    setMatches: next => {
      matches = next

      for (const listener of listeners) {
        listener({ matches: next, media: '(prefers-reduced-motion: reduce)' } as MediaQueryListEvent)
      }
    }
  }
}

let windowState: WindowStateBridge
let reducedMotion: ReducedMotionStub

describe('PortalStatusGlyph', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    setDocumentHidden(false)
    window.document.documentElement.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)
    window.document.documentElement.style.removeProperty('--portal-motion-spin')
    window.document.documentElement.style.removeProperty('--portal-motion-orbit')
    reducedMotion = installReducedMotion(false)
    windowState = installWindowStateBridge()
  })

  afterEach(() => {
    cleanup()
    setDocumentHidden(false)
    window.document.documentElement.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)
    window.document.documentElement.style.removeProperty('--portal-motion-spin')
    window.document.documentElement.style.removeProperty('--portal-motion-orbit')
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    vi.useRealTimers()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('drives rotation on a low-rate clock without React re-renders per tick', () => {
    let updateCommits = 0

    const onRender: ProfilerOnRenderCallback = (_id, phase) => {
      if (phase !== 'mount') {
        updateCommits += 1
      }
    }

    const { container } = render(
      <Profiler id="portal-status-glyph" onRender={onRender}>
        <PortalStatusGlyph state="working" />
      </Profiler>
    )

    const svg = container.querySelector<SVGSVGElement>('[data-glyph="spinner"]')

    expect(svg).not.toBeNull()
    expect(vi.getTimerCount()).toBe(1)

    const initialTransform = svg!.style.transform

    expect(initialTransform).toMatch(/^rotate\(\d+deg\)$/)

    void act(() => {
      vi.advanceTimersByTime(100)
    })

    const afterTick = svg!.style.transform

    expect(afterTick).toMatch(/^rotate\(\d+deg\)$/)
    expect(afterTick).not.toBe(initialTransform)

    void act(() => {
      vi.advanceTimersByTime(1_000)
    })
    expect(updateCommits).toBe(0)
  })

  it('shares one clock across staggered glyphs with immediate phase alignment and stops when all unmount', () => {
    const staticView = render(
      <>
        <PortalStatusGlyph state="done" />
        <PortalStatusGlyph state="failed" />
        <PortalStatusGlyph state="needs-input" />
        <PortalStatusGlyph state="unread" />
        <PortalStatusGlyph state="idle" />
      </>
    )

    expect(vi.getTimerCount()).toBe(0)
    staticView.unmount()

    const first = render(<PortalStatusGlyph state="working" />)

    expect(vi.getTimerCount()).toBe(1)

    void act(() => {
      vi.advanceTimersByTime(40)
    })

    const second = render(
      <>
        <PortalStatusGlyph state="stalled" />
        <PortalStatusGlyph state="delegating" />
      </>
    )

    // Still a single shared timer for all three mounted live glyphs.
    expect(vi.getTimerCount()).toBe(1)

    const spinA = first.container.querySelector<SVGSVGElement>('[data-glyph="spinner"]')!
    const spinB = second.container.querySelector<SVGSVGElement>('[data-glyph="spinner"]')!
    const orbit = second.container.querySelector<SVGSVGElement>('[data-glyph="orbit"]')!

    // Staggered mount joins at the last shared tick's phase immediately, before the next tick fires.
    expect(spinB.style.transform).toBe(spinA.style.transform)

    const orbitBefore = orbit.style.transform

    void act(() => {
      vi.advanceTimersByTime(100)
    })

    expect(spinA.style.transform).toBe(spinB.style.transform)
    expect(orbit.style.transform).not.toBe(orbitBefore)

    first.unmount()
    expect(vi.getTimerCount()).toBe(1)

    second.unmount()
    expect(vi.getTimerCount()).toBe(0)
    expect(windowState.off).toHaveBeenCalledTimes(1)
  })

  it('stops when minimized or document-hidden and resumes when visible', () => {
    const { container } = render(<PortalStatusGlyph state="working" />)
    const svg = container.querySelector<SVGSVGElement>('[data-glyph="spinner"]')!

    expect(vi.getTimerCount()).toBe(1)

    act(() => windowState.emit({ isMinimized: true, isVisible: false }))
    expect(vi.getTimerCount()).toBe(0)

    const frozenWhileMinimized = svg.style.transform

    void act(() => {
      vi.advanceTimersByTime(500)
    })
    expect(svg.style.transform).toBe(frozenWhileMinimized)

    act(() => windowState.emit({ isMinimized: false, isVisible: true }))
    expect(vi.getTimerCount()).toBe(1)

    void act(() => {
      vi.advanceTimersByTime(100)
    })
    expect(svg.style.transform).not.toBe(frozenWhileMinimized)

    act(() => {
      setDocumentHidden(true)
      window.document.dispatchEvent(new Event('visibilitychange'))
    })
    expect(vi.getTimerCount()).toBe(0)

    const frozenWhileHidden = svg.style.transform

    void act(() => {
      vi.advanceTimersByTime(500)
    })
    expect(svg.style.transform).toBe(frozenWhileHidden)

    act(() => {
      setDocumentHidden(false)
      window.document.dispatchEvent(new Event('visibilitychange'))
    })
    expect(vi.getTimerCount()).toBe(1)
  })

  it('stops on :root[data-renderer-animations-paused], hidden panes, removal of last active sibling, and reduced motion', async () => {
    // 1. Pre-existing root pause attribute prevents the clock from starting.
    window.document.documentElement.setAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE, '')
    const rootPaused = render(<PortalStatusGlyph state="working" />)

    expect(vi.getTimerCount()).toBe(0)

    await act(async () => {
      window.document.documentElement.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)
      await Promise.resolve()
    })
    expect(vi.getTimerCount()).toBe(1)

    await act(async () => {
      window.document.documentElement.setAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE, '')
      await Promise.resolve()
    })
    expect(vi.getTimerCount()).toBe(0)
    rootPaused.unmount()
    window.document.documentElement.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)

    // 2. Lone glyph in a hidden keep-alive pane mounts no clock; showing resumes and hiding stops it.
    const paneView = render(
      <PaneVisibleContext.Provider value={false}>
        <PortalStatusGlyph state="delegating" />
      </PaneVisibleContext.Provider>
    )

    expect(vi.getTimerCount()).toBe(0)

    paneView.rerender(
      <PaneVisibleContext.Provider value={true}>
        <PortalStatusGlyph state="delegating" />
      </PaneVisibleContext.Provider>
    )
    expect(vi.getTimerCount()).toBe(1)

    paneView.rerender(
      <PaneVisibleContext.Provider value={false}>
        <PortalStatusGlyph state="delegating" />
      </PaneVisibleContext.Provider>
    )
    expect(vi.getTimerCount()).toBe(0)

    // 3. Removing the last visible sibling while a hidden-pane glyph remains stops the clock immediately.
    const visibleSibling = render(<PortalStatusGlyph state="working" />)

    expect(vi.getTimerCount()).toBe(1)
    visibleSibling.unmount()
    expect(vi.getTimerCount()).toBe(0)
    paneView.unmount()

    // 4. prefers-reduced-motion: reduce stays still and clears inline transform on live toggle.
    reducedMotion.setMatches(true)
    const rmView = render(<PortalStatusGlyph state="working" />)
    const rmSvg = rmView.container.querySelector<SVGSVGElement>('[data-glyph="spinner"]')!

    expect(vi.getTimerCount()).toBe(0)
    expect(rmSvg.style.transform).toBe('')

    act(() => reducedMotion.setMatches(false))
    expect(vi.getTimerCount()).toBe(1)
    expect(rmSvg.style.transform).toMatch(/^rotate\(\d+deg\)$/)

    act(() => reducedMotion.setMatches(true))
    expect(vi.getTimerCount()).toBe(0)
    expect(rmSvg.style.transform).toBe('')
  })

  it('reads turn periods from the CSS motion tokens', () => {
    window.document.documentElement.style.setProperty('--portal-motion-spin', '400ms')
    window.document.documentElement.style.setProperty('--portal-motion-orbit', '1s')

    const { container } = render(
      <>
        <PortalStatusGlyph state="working" />
        <PortalStatusGlyph state="delegating" />
      </>
    )
    const spin = container.querySelector<SVGSVGElement>('[data-glyph="spinner"]')!
    const orbit = container.querySelector<SVGSVGElement>('[data-glyph="orbit"]')!

    const spinStart = Number(/rotate\((\d+)deg\)/.exec(spin.style.transform)?.[1])
    const orbitStart = Number(/rotate\((\d+)deg\)/.exec(orbit.style.transform)?.[1])

    // After 100ms, a 400ms spin advances ~90deg (at 83ms tick: ~75deg) vs ~25deg at 1.2s,
    // and a 1s orbit advances ~30deg (at 83ms tick) vs ~14deg at 2.2s.
    void act(() => {
      vi.advanceTimersByTime(83)
    })

    const spinAfter = Number(/rotate\((\d+)deg\)/.exec(spin.style.transform)?.[1])
    const orbitAfter = Number(/rotate\((\d+)deg\)/.exec(orbit.style.transform)?.[1])
    const spinDelta = (spinAfter - spinStart + 360) % 360
    const orbitDelta = (orbitAfter - orbitStart + 360) % 360

    expect(spinDelta).toBeGreaterThan(60)
    expect(orbitDelta).toBeGreaterThan(22)
  })

  it('clears inline rotation and stops the clock when transitioning from live to static', () => {
    const { container, rerender } = render(<PortalStatusGlyph state="working" />)
    const svg = container.querySelector<SVGSVGElement>('svg')!

    void act(() => {
      vi.advanceTimersByTime(300)
    })
    expect(svg.style.transform).toMatch(/^rotate\(\d+deg\)$/)
    expect(vi.getTimerCount()).toBe(1)

    rerender(<PortalStatusGlyph state="done" />)

    expect(vi.getTimerCount()).toBe(0)
    expect(container.querySelector<SVGSVGElement>('svg')!.style.transform).toBe('')
  })

  it('stops the clock when a layout track is route-collapsed or side-collapsed and resumes on restore', () => {
    stubResizeObserver()
    stubMenuDomApis()
    $hiddenTreePanes.set(new Set())
    $collapsedTreeSides.set(new Set())
    $routeCollapsedPanes.set(new Set())

    let showGlyph = false
    let rerenderSidebar: (() => void) | null = null

    function SidebarProbe() {
      const [, setTick] = useState(0)

      rerenderSidebar = () => setTick(n => n + 1)

      return showGlyph ? <PortalStatusGlyph state="working" /> : null
    }

    const disposers = [
      registry.register({
        area: 'panes',
        data: { placement: 'left', width: '320px' },
        id: 'sessions',
        render: () => <SidebarProbe />,
        title: 'Sessions'
      }),
      registry.register({
        area: 'panes',
        data: { placement: 'main', uncloseable: true },
        id: 'workspace',
        render: () => <p>Stage</p>,
        title: 'Workspace'
      })
    ]

    $layoutTree.set(split('row', [group(['sessions'], { id: 'side' }), group(['workspace'], { id: 'main' })]))

    try {
      const { container } = render(
        <MemoryRouter>
          <I18nProvider configClient={null} initialLocale="en">
            <LayoutTreeRoot />
          </I18nProvider>
        </MemoryRouter>
      )

      // Drain LayoutTreeRoot's own mount-time timers so only the glyph clock is counted below.
      void act(() => {
        vi.advanceTimersByTime(1_000)
      })
      const baseTimers = vi.getTimerCount()

      act(() => {
        showGlyph = true
        rerenderSidebar?.()
      })

      const svg = container.querySelector<SVGSVGElement>('[data-glyph="spinner"]')!

      expect(svg).not.toBeNull()
      expect(vi.getTimerCount()).toBe(baseTimers + 1)

      // Route-collapsing the sidebar hides its track with display:none and parks the clock.
      act(() => setPaneRouteCollapsed('sessions', true))
      expect(vi.getTimerCount()).toBe(baseTimers)
      expect(svg.style.transform).toBe('')

      void act(() => {
        vi.advanceTimersByTime(300)
      })
      expect(vi.getTimerCount()).toBe(baseTimers)
      expect(svg.style.transform).toBe('')

      act(() => setPaneRouteCollapsed('sessions', false))
      expect(vi.getTimerCount()).toBe(baseTimers + 1)
      const afterRouteRestore = svg.style.transform

      expect(afterRouteRestore).toMatch(/^rotate\(\d+deg\)$/)

      void act(() => {
        vi.advanceTimersByTime(100)
      })
      expect(svg.style.transform).not.toBe(afterRouteRestore)

      // Side-collapsing the left column also parks the clock and resumes on expand.
      act(() => setTreeSideCollapsed('left', true))
      expect(vi.getTimerCount()).toBe(baseTimers)
      expect(svg.style.transform).toBe('')

      void act(() => {
        vi.advanceTimersByTime(300)
      })
      expect(vi.getTimerCount()).toBe(baseTimers)
      expect(svg.style.transform).toBe('')

      act(() => setTreeSideCollapsed('left', false))
      expect(vi.getTimerCount()).toBe(baseTimers + 1)
      const afterSideRestore = svg.style.transform

      expect(afterSideRestore).toMatch(/^rotate\(\d+deg\)$/)

      void act(() => {
        vi.advanceTimersByTime(100)
      })
      expect(svg.style.transform).not.toBe(afterSideRestore)
    } finally {
      cleanup()
      disposers.forEach(dispose => dispose())
      $layoutTree.set(null)
      $collapsedTreeSides.set(new Set())
      $routeCollapsedPanes.set(new Set())
      $hiddenTreePanes.set(new Set())
    }
  })
})
