// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $portalPinnedSectionOpen } from '@/store/agent-sidebar-preferences'

import { SimplifiedPinnedSessions } from './simplified-pinned-sessions'

vi.mock('./simplified-session-list', () => ({ SimplifiedSessionList: () => <ul data-testid="pinned-rows" /> }))

type Props = ComponentProps<typeof SimplifiedPinnedSessions>

const STORAGE_KEY = 'hermes.desktop.portalSidebar.pinnedHeight.global.v1'
const COLUMN_HEIGHT_PX = 600

/** Pinned inside the sections column the sash measures. jsdom has no layout, so the column's height
 *  and the section's own box are declared on the elements before a drag. */
const renderPinned = (columnHeight = COLUMN_HEIGHT_PX) => {
  const tree = (
    <div className="portal-sidebar-sections">
      <SimplifiedPinnedSessions {...({ sessions: [] } as unknown as Props)} />
    </div>
  )

  const view = render(tree)
  const column = view.container.querySelector('.portal-sidebar-sections') as HTMLElement

  Object.defineProperty(column, 'clientHeight', { configurable: true, value: columnHeight })

  return view
}

const section = () => screen.getByRole('region', { name: 'Pinned' })
const handle = () => screen.queryByTestId('portal-pinned-resize')

const drag = (from: number, to: number) => {
  fireEvent.pointerDown(handle() as HTMLElement, { button: 0, clientY: from, pointerId: 1 })
  fireEvent.pointerMove(window, { clientY: to, pointerId: 1 })
  fireEvent.pointerUp(window, { pointerId: 1 })
}

describe('Pinned ↔ Agents resize', () => {
  beforeEach(() => {
    $portalPinnedSectionOpen.set(true)
  })

  afterEach(() => {
    cleanup()
    $portalPinnedSectionOpen.set(true)
    localStorage.clear()
  })

  it('offers a sash on Pinned’s bottom edge', () => {
    renderPinned()

    expect(handle()).not.toBeNull()
    expect(handle()?.getAttribute('role')).toBe('separator')
  })

  it('follows the pointer, clamps to the column minus the Agents floor and persists', () => {
    renderPinned()
    section().getBoundingClientRect = () => ({ height: 200 } as DOMRect)

    drag(300, 360)
    expect(section().style.maxHeight).toBe('260px')
    expect(localStorage.getItem(STORAGE_KEY)).toBe('260')

    // Past the bottom: Agents keeps its 6rem floor.
    drag(300, 10_000)
    expect(section().style.maxHeight).toBe(`${COLUMN_HEIGHT_PX - 96}px`)

    // Past the top: Pinned keeps its caption plus one row.
    drag(300, 0)
    expect(section().style.maxHeight).toBe('72px')
  })

  it('nudges with the arrow keys and returns to the stock cap on double-click', () => {
    renderPinned()
    section().getBoundingClientRect = () => ({ height: 240 } as DOMRect)

    fireEvent.keyDown(handle() as HTMLElement, { key: 'ArrowDown' })
    expect(section().style.maxHeight).toBe('256px')

    fireEvent.doubleClick(handle() as HTMLElement)
    expect(section().style.maxHeight).toBe('')
    expect(localStorage.getItem(STORAGE_KEY)).toBe('null')
  })

  it('stands down while Pinned is collapsed, even with a height dragged earlier', () => {
    renderPinned()
    section().getBoundingClientRect = () => ({ height: 200 } as DOMRect)
    drag(300, 360)
    expect(section().style.maxHeight).toBe('260px')

    cleanup()
    $portalPinnedSectionOpen.set(false)
    renderPinned()

    expect(handle()).toBeNull()
    expect(section().style.maxHeight).toBe('')
  })
})
