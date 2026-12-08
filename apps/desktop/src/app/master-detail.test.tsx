import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $paneStates } from '@/store/panes'

import { DetailColumn, DetailPane, ListColumn, MasterDetail } from './master-detail'

function rect(width: number, height = 600): DOMRect {
  return {
    bottom: height,
    height,
    left: 0,
    right: width,
    toJSON: () => ({}),
    top: 0,
    width,
    x: 0,
    y: 0
  } as DOMRect
}

beforeEach(() => {
  window.localStorage.clear()
  $paneStates.set({})
  window.document.documentElement.style.removeProperty('--browser-ui-scale')
})

afterEach(() => {
  cleanup()
  $paneStates.set({})
  window.document.documentElement.style.removeProperty('--browser-ui-scale')
  vi.restoreAllMocks()
})

async function flushFrame() {
  const { promise, resolve } = Promise.withResolvers<void>()
  requestAnimationFrame(() => resolve())

  await act(async () => {
    await promise
  })
}

describe('MasterDetail and DetailPane resize under Webapp CSS zoom', () => {
  it('previews the MasterDetail column with a CSS var and commits once on release', async () => {
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')

    const { container } = render(
      <RootTooltipProvider>
        <MasterDetail resizeId="skills-split" split="wide">
          <ListColumn>List</ListColumn>
          <DetailColumn>Detail</DetailColumn>
        </MasterDetail>
      </RootTooltipProvider>
    )

    const grid = container.querySelector<HTMLElement>('.master-detail > div')!
    const list = grid.children[0] as HTMLElement
    const sash = container.querySelector<HTMLElement>('.cursor-col-resize')!

    // Layout widths: grid = 1000px, list = 320px (screen px at 1.25 = 1250 and 400).
    Object.defineProperty(grid, 'currentCSSZoom', { configurable: true, value: 1.25 })
    Object.defineProperty(grid, 'getBoundingClientRect', { configurable: true, value: () => rect(1250) })
    Object.defineProperty(list, 'getBoundingClientRect', { configurable: true, value: () => rect(400) })

    // Drag right by +50 screen px = +40 CSS px -> 320 + 40 = 360px (not 450px).
    fireEvent.pointerDown(sash, { button: 0, clientX: 400, pointerId: 1 })
    fireEvent.pointerMove(window, { clientX: 450, pointerId: 1 })

    // Mid-gesture: no store commit; the track reads the drag-only var.
    expect($paneStates.get()['skills-split']?.widthOverride).toBeUndefined()
    await flushFrame()
    expect(grid.style.getPropertyValue('--md-split')).toBe('var(--md-split-drag)')
    expect(grid.style.getPropertyValue('--md-split-drag')).toBe('360px')

    fireEvent.pointerUp(window, { clientX: 450, pointerId: 1 })

    // The temporary var is dropped; the persisted override owns the track now.
    expect(grid.style.getPropertyValue('--md-split')).toBe('360px')
    expect(grid.style.getPropertyValue('--md-split-drag')).toBe('')
    expect($paneStates.get()['skills-split']?.widthOverride).toBe(360)
  })

  it('scales DetailPane vertical drag delta and max viewport cap by UI zoom', async () => {
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')
    Object.defineProperty(window, 'innerHeight', { configurable: true, value: 1000 })

    const { container } = render(
      <RootTooltipProvider>
        <DetailPane defaultHeight={200} id="mcp-editor" title="Config">
          <div>Editor</div>
        </DetailPane>
      </RootTooltipProvider>
    )

    const sash = container.querySelector<HTMLElement>('.cursor-row-resize')!
    const section = container.querySelector<HTMLElement>('section')!
    Object.defineProperty(sash, 'currentCSSZoom', { configurable: true, value: 1.25 })

    // Drag up by -100 screen px = -80 CSS px -> 200 + 80 = 280px (not 300px).
    fireEvent.pointerDown(sash, { button: 0, clientY: 800, pointerId: 1 })
    expect(section.style.getPropertyValue('--detail-pane-h')).toBe('200px')
    fireEvent.pointerMove(window, { clientY: 700, pointerId: 1 })

    expect($paneStates.get()['mcp-editor']?.heightOverride).toBeUndefined()
    await flushFrame()
    expect(section.style.getPropertyValue('--detail-pane-h')).toBe('280px')

    fireEvent.pointerUp(window, { clientY: 700, pointerId: 1 })
    expect(section.style.getPropertyValue('--detail-pane-h')).toBe('')
    expect($paneStates.get()['mcp-editor']?.heightOverride).toBe(280)

    // Drag far up: max is 70% of layout viewport height (1000 / 1.25 * 0.7 = 560px, not 700px).
    fireEvent.pointerDown(sash, { button: 0, clientY: 800, pointerId: 1 })
    fireEvent.pointerMove(window, { clientY: -200, pointerId: 1 })
    await flushFrame()
    expect(section.style.getPropertyValue('--detail-pane-h')).toBe('560px')
    fireEvent.pointerUp(window, { clientY: -200, pointerId: 1 })
    expect($paneStates.get()['mcp-editor']?.heightOverride).toBe(560)
  })

  it('writes the split width to the store once per gesture, not once per pointermove', () => {
    const { container } = render(
      <RootTooltipProvider>
        <MasterDetail resizeId="skills-split" split="wide">
          <ListColumn>List</ListColumn>
          <DetailColumn>Detail</DetailColumn>
        </MasterDetail>
      </RootTooltipProvider>
    )

    const grid = container.querySelector<HTMLElement>('.master-detail > div')!
    const list = grid.children[0] as HTMLElement
    const sash = container.querySelector<HTMLElement>('.cursor-col-resize')!

    Object.defineProperty(grid, 'getBoundingClientRect', { configurable: true, value: () => rect(600) })
    Object.defineProperty(list, 'getBoundingClientRect', { configurable: true, value: () => rect(200) })

    const commits: Array<number | undefined> = []
    const stop = $paneStates.listen(states => commits.push(states['skills-split']?.widthOverride))

    try {
      fireEvent.pointerDown(sash, { button: 0, clientX: 400, pointerId: 1 })
      fireEvent.pointerMove(window, { clientX: 420, pointerId: 1 })
      fireEvent.pointerMove(window, { clientX: 430, pointerId: 1 })
      fireEvent.pointerMove(window, { clientX: 440, pointerId: 1 })

      expect(commits).toEqual([])

      fireEvent.pointerUp(window, { clientX: 440, pointerId: 1 })
      expect(commits).toEqual([240])

      // Pointer loss commits the previewed width too.
      fireEvent.pointerDown(sash, { button: 0, clientX: 400, pointerId: 1 })
      fireEvent.pointerMove(window, { clientX: 460, pointerId: 1 })
      fireEvent.pointerCancel(window)
      expect(commits).toEqual([240, 260])
    } finally {
      stop()
    }
  })

  it('keeps the persisted split width when a gesture settles at the same value', () => {
    $paneStates.set({ 'skills-split': { open: false, widthOverride: 200 } })

    const { container } = render(
      <RootTooltipProvider>
        <MasterDetail resizeId="skills-split" split="wide">
          <ListColumn>List</ListColumn>
          <DetailColumn>Detail</DetailColumn>
        </MasterDetail>
      </RootTooltipProvider>
    )

    const grid = container.querySelector<HTMLElement>('.master-detail > div')!
    const list = grid.children[0] as HTMLElement
    const sash = container.querySelector<HTMLElement>('.cursor-col-resize')!

    Object.defineProperty(grid, 'getBoundingClientRect', { configurable: true, value: () => rect(600) })
    Object.defineProperty(list, 'getBoundingClientRect', { configurable: true, value: () => rect(200) })

    // Click without moving: the temporary drag var is cleared, persisted width stays.
    fireEvent.pointerDown(sash, { button: 0, clientX: 400, pointerId: 1 })
    fireEvent.pointerUp(window, { pointerId: 1 })
    expect(grid.style.getPropertyValue('--md-split')).toBe('200px')

    // Drag away and back to the starting width: the store write is a no-op, and the
    // persisted var must still be restored instead of falling back to the default track.
    fireEvent.pointerDown(sash, { button: 0, clientX: 400, pointerId: 1 })
    fireEvent.pointerMove(window, { clientX: 450, pointerId: 1 })
    fireEvent.pointerMove(window, { clientX: 400, pointerId: 1 })
    fireEvent.pointerUp(window, { clientX: 400, pointerId: 1 })

    expect(grid.style.getPropertyValue('--md-split')).toBe('200px')
    expect(grid.style.getPropertyValue('--md-split-drag')).toBe('')
    expect($paneStates.get()['skills-split']?.widthOverride).toBe(200)
  })

  it('cancels an in-flight split drag on unmount without committing', () => {
    const { container, unmount } = render(
      <RootTooltipProvider>
        <MasterDetail resizeId="skills-split" split="wide">
          <ListColumn>List</ListColumn>
          <DetailColumn>Detail</DetailColumn>
        </MasterDetail>
      </RootTooltipProvider>
    )

    const grid = container.querySelector<HTMLElement>('.master-detail > div')!
    const list = grid.children[0] as HTMLElement
    const sash = container.querySelector<HTMLElement>('.cursor-col-resize')!

    Object.defineProperty(grid, 'getBoundingClientRect', { configurable: true, value: () => rect(600) })
    Object.defineProperty(list, 'getBoundingClientRect', { configurable: true, value: () => rect(200) })

    fireEvent.pointerDown(sash, { button: 0, clientX: 400, pointerId: 1 })
    fireEvent.pointerMove(window, { clientX: 460, pointerId: 1 })

    unmount()
    expect($paneStates.get()['skills-split']?.widthOverride).toBeUndefined()
    expect(grid.style.getPropertyValue('--md-split-drag')).toBe('')

    // The gesture's window listeners are gone: a late release must not commit.
    fireEvent.pointerUp(window, { pointerId: 1 })
    expect($paneStates.get()['skills-split']?.widthOverride).toBeUndefined()
  })

  it('cancels an in-flight detail drag on unmount without committing', () => {
    const { container, unmount } = render(
      <RootTooltipProvider>
        <DetailPane defaultHeight={200} id="mcp-editor" title="Config">
          <div>Editor</div>
        </DetailPane>
      </RootTooltipProvider>
    )

    const sash = container.querySelector<HTMLElement>('.cursor-row-resize')!
    fireEvent.pointerDown(sash, { button: 0, clientY: 800, pointerId: 1 })
    fireEvent.pointerMove(window, { clientY: 700, pointerId: 1 })
    expect($paneStates.get()['mcp-editor']?.heightOverride).toBeUndefined()

    unmount()
    fireEvent.pointerUp(window, { pointerId: 1 })
    expect($paneStates.get()['mcp-editor']?.heightOverride).toBeUndefined()
  })
})
