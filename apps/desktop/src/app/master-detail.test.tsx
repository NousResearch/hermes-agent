import { cleanup, fireEvent, render } from '@testing-library/react'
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

describe('MasterDetail and DetailPane resize under Webapp CSS zoom', () => {
  it('scales MasterDetail column sash width and pointer delta by UI zoom', () => {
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
    fireEvent.pointerUp(window, { clientX: 450, pointerId: 1 })

    expect($paneStates.get()['skills-split']?.widthOverride).toBe(360)
  })

  it('scales DetailPane vertical drag delta and max viewport cap by UI zoom', () => {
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
    Object.defineProperty(sash, 'currentCSSZoom', { configurable: true, value: 1.25 })

    // Drag up by -100 screen px = -80 CSS px -> 200 + 80 = 280px (not 300px).
    fireEvent.pointerDown(sash, { button: 0, clientY: 800, pointerId: 1 })
    fireEvent.pointerMove(window, { clientY: 700, pointerId: 1 })
    expect($paneStates.get()['mcp-editor']?.heightOverride).toBe(280)

    // Drag far up: max is 70% of layout viewport height (1000 / 1.25 * 0.7 = 560px, not 700px).
    fireEvent.pointerMove(window, { clientY: -200, pointerId: 1 })
    fireEvent.pointerUp(window, { clientY: -200, pointerId: 1 })
    expect($paneStates.get()['mcp-editor']?.heightOverride).toBe(560)
  })
})
