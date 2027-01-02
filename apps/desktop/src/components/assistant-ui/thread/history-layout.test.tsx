import { act, render } from '@testing-library/react'
import { useRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useKeybinds } from '@/app/hooks/use-keybinds'
import { $focusedStoredSessionId } from '@/store/session-focus'

import { captureHistoryAnchors, restoreHistoryAnchors, useHistoryLayout } from './history-layout'
import { useTranscriptEdgePaging } from './use-transcript-edge-paging'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'dark', setMode: () => undefined })
}))

const box = (top: number, height: number) => ({ top, bottom: top + height, height }) as DOMRect
const geometry = (node: Element, top: number, height: number) =>
  vi.spyOn(node, 'getBoundingClientRect').mockImplementation(() => box(top, height))

afterEach(() => vi.restoreAllMocks())

describe('bounded history reading anchors', () => {
  it('preserves a visible tool occurrence even when the fold identity changes and the far edge evicts', () => {
    const viewport = globalThis.document.createElement('div')
    const group = globalThis.document.createElement('div')
    group.dataset.slot = 'aui_message-group'
    const old = globalThis.document.createElement('div')
    old.dataset.messageId = 'history-row-1'
    const tool = globalThis.document.createElement('div')
    tool.dataset.historyAnchor = 'tool-stable'
    old.append(tool)
    group.append(old)
    viewport.append(group)
    geometry(viewport, 100, 400)
    geometry(group, 110, 500)
    geometry(old, 110, 500)
    geometry(tool, 130, 100)
    viewport.scrollTop = 300
    const anchors = captureHistoryAnchors(viewport)
    expect(anchors[0]).toMatchObject({ key: 'tool-stable', top: 30 })
    old.dataset.messageId = 'history-row-9'
    geometry(tool, 250, 100)
    expect(restoreHistoryAnchors(viewport, anchors)).toBe(true)
    expect(viewport.scrollTop).toBe(420)
  })

  it('never restores a different duplicate tool occurrence', () => {
    const viewport = globalThis.document.createElement('div')
    viewport.innerHTML =
      '<div data-slot="aui_message-group"><div data-history-anchor="tool-repeat"></div><div data-history-anchor="tool-repeat"></div></div>'
    geometry(viewport, 0, 400)
    geometry(viewport.firstElementChild!, 0, 300)
    for (const node of viewport.querySelectorAll('[data-history-anchor]')) {
      geometry(node, 20, 50)
    }
    expect(captureHistoryAnchors(viewport)).toEqual([])
  })

  it('captures on publication, corrects delayed DOM layout, then releases on user input', async () => {
    const observers: Array<() => void> = []
    const observe = vi.fn()
    const disconnect = vi.fn()
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(fn: () => void) {
          observers.push(fn)
        }
        observe = observe
        disconnect = disconnect
      }
    )
    vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => window.setTimeout(() => fn(0), 0))
    vi.stubGlobal('cancelAnimationFrame', (id: number) => window.clearTimeout(id))
    let capture!: () => void
    function Harness({ page }: { page: readonly unknown[] }) {
      const viewport = useRef<HTMLDivElement>(null)
      const content = useRef<HTMLDivElement>(null)
      capture = useHistoryLayout({
        enabled: true,
        sessionKey: 's',
        page,
        viewport,
        content,
        beforeRestore: () => {}
      }).capture
      return (
        <div data-testid="viewport" ref={viewport}>
          <div ref={content}>
            <div data-slot="aui_message-group">
              <div data-message-id="held" data-testid="held" />
            </div>
          </div>
        </div>
      )
    }
    const mounted = render(<Harness page={[1]} />)
    const viewport = mounted.getByTestId('viewport')
    const held = mounted.getByTestId('held')
    geometry(viewport, 0, 300)
    geometry(held.parentElement!, 0, 300)
    let top = 50
    vi.spyOn(held, 'getBoundingClientRect').mockImplementation(() => box(top - viewport.scrollTop, 60))
    viewport.scrollTop = 25
    act(() => capture())
    // The old viewport anchor is measured at +25, not at request start.
    top = 150
    mounted.rerender(<Harness page={[2]} />)
    expect(viewport.scrollTop).toBe(125)
    top = 190
    await act(async () => {
      observers.at(-1)?.()
      await new Promise(resolve => setTimeout(resolve, 5))
    })
    expect(viewport.scrollTop).toBe(165)
    act(() => {
      viewport.dispatchEvent(new Event('wheel'))
    })
    expect(disconnect).toHaveBeenCalled()
    mounted.unmount()
    vi.unstubAllGlobals()
  })

  it.each([
    ['PageUp', -1],
    ['PageDown', 1]
  ] as const)('composer %s cancels a held history anchor before delayed resize', (key, direction) => {
    const observers: Array<() => void> = []
    const disconnect = vi.fn()
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(fn: () => void) {
          observers.push(fn)
        }
        observe() {}
        disconnect = disconnect
      }
    )
    let nextFrame = 0
    const frames = new Map<number, FrameRequestCallback>()
    vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => {
      frames.set(++nextFrame, fn)
      return nextFrame
    })
    vi.stubGlobal('cancelAnimationFrame', (id: number) => frames.delete(id))
    const flushFrames = () => {
      for (const [id, fn] of [...frames]) {
        if (frames.delete(id)) {
          fn(0)
        }
      }
    }

    const focus = vi.spyOn($focusedStoredSessionId, 'get').mockReturnValue('s')
    const beforeRestore = vi.fn()
    const stopScroll = vi.fn()
    const returnToLatest = vi.fn()
    let capture!: () => void
    function Harness({ page }: { page: readonly unknown[] }) {
      useKeybinds({
        archiveSelectedSession: () => undefined,
        openNewSessionTab: () => undefined,
        requestGateway: <T,>() => Promise.resolve(undefined as T),
        startFreshSession: () => undefined,
        toggleCommandCenter: () => undefined,
        toggleSelectedPin: () => undefined
      })
      const viewport = useRef<HTMLDivElement>(null)
      const content = useRef<HTMLDivElement>(null)
      const history = useHistoryLayout({ enabled: true, sessionKey: 's', page, viewport, content, beforeRestore })
      capture = history.capture
      const loadSettledRef = useRef(true)
      const restoreFromBottomRef = useRef<number | null>(null)
      const cancelRestoreRef = useRef<(() => void) | null>(null)
      useTranscriptEdgePaging({
        scrollRef: viewport,
        sessionKey: 's',
        paneVisible: true,
        hiddenCount: 0,
        olderAvailable: true,
        isAtBottom: false,
        isHistorical: true,
        newerAvailable: true,
        loadSettledRef,
        restoreFromBottomRef,
        cancelRestoreRef,
        stopScroll,
        showEarlier: () => undefined,
        expandNewerWindow: () => undefined,
        requestToLatest: returnToLatest,
        onNewerRequested: () => undefined,
        releaseHistoryLayout: history.release
      })
      return (
        <>
          <div data-testid="viewport" ref={viewport}>
            <div ref={content}>
              <div data-slot="aui_message-group">
                <div data-message-id="held" data-testid="held" />
              </div>
            </div>
          </div>
          {/* jsdom has no isContentEditable: an editable textarea in the same
              composer slots exercises the real global keybind route. */}
          <div data-slot="composer-root">
            <textarea data-slot="composer-rich-input" data-testid="composer" />
          </div>
        </>
      )
    }

    const tree = (page: readonly unknown[]) => (
      <MemoryRouter>
        <Harness page={page} />
      </MemoryRouter>
    )
    const mounted = render(tree([1]))
    try {
      const viewport = mounted.getByTestId('viewport')
      const held = mounted.getByTestId('held')
      const composer = mounted.getByTestId('composer')
      geometry(viewport, 0, 300)
      geometry(held.parentElement!, 0, 300)
      Object.defineProperties(viewport, { scrollHeight: { value: 2000 }, clientHeight: { value: 300 } })
      let top = 400
      vi.spyOn(held, 'getBoundingClientRect').mockImplementation(() => box(top - viewport.scrollTop, 60))
      viewport.scrollTop = 350
      act(() => capture())
      top = 475
      mounted.rerender(tree([2]))
      act(flushFrames)
      expect(viewport.scrollTop).toBe(425)

      const resize = observers.at(-1)!
      top = 520
      act(() => {
        resize()
        flushFrames()
      })
      expect(viewport.scrollTop).toBe(470) // unrelated layout is still anchored

      // Leave both a queued frame and an observer callback that can be delivered
      // after release; neither may restore the earlier reader position.
      top = 560
      act(() => resize())
      composer.focus()
      expect(globalThis.document.activeElement).toBe(composer)
      const press = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, code: key, key })
      act(() => {
        composer.dispatchEvent(press)
      })
      expect(press.defaultPrevented).toBe(true)
      const destination = 470 + direction * 300
      expect(viewport.scrollTop).toBe(destination)
      const restores = beforeRestore.mock.calls.length
      act(() => {
        flushFrames()
        resize()
        flushFrames()
      })
      expect(viewport.scrollTop).toBe(destination)
      expect(disconnect).toHaveBeenCalledTimes(1)
      expect(beforeRestore).toHaveBeenCalledTimes(restores)
      expect(returnToLatest).not.toHaveBeenCalled()
    } finally {
      mounted.unmount()
      focus.mockRestore()
      vi.unstubAllGlobals()
    }
  })
})
