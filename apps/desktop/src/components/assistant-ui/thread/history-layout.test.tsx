import { act, render } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { captureHistoryAnchors, restoreHistoryAnchors, useHistoryLayout } from './history-layout'

const box = (top: number, height: number) => ({ top, bottom: top + height, height }) as DOMRect
const geometry = (node: Element, top: number, height: number) =>
  vi.spyOn(node, 'getBoundingClientRect').mockImplementation(() => box(top, height))

afterEach(() => vi.restoreAllMocks())

describe('bounded history reading anchors', () => {
  it('preserves a visible tool occurrence even when the fold identity changes and the far edge evicts', () => {
    const viewport = document.createElement('div')
    const group = document.createElement('div')
    group.dataset.slot = 'aui_message-group'
    const old = document.createElement('div')
    old.dataset.messageId = 'history-row-1'
    const tool = document.createElement('div')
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
    const viewport = document.createElement('div')
    viewport.innerHTML =
      '<div data-slot="aui_message-group"><div data-history-anchor="tool-repeat"></div><div data-history-anchor="tool-repeat"></div></div>'
    geometry(viewport, 0, 400)
    geometry(viewport.firstElementChild!, 0, 300)
    for (const node of viewport.querySelectorAll('[data-history-anchor]')) geometry(node, 20, 50)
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
        <div ref={viewport} data-testid="viewport">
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
})
