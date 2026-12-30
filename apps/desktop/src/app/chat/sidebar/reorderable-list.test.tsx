// @vitest-environment jsdom
import type * as DndKit from '@dnd-kit/core'
import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ESCAPE_PRIORITY, isTopEscapeLayer } from '@/lib/escape-layers'

const captured: {
  collisionDetection?: DndKit.CollisionDetection
  onDragCancel?: () => void
  onDragEnd?: (event: { active: { id: string }; activatorEvent: Event; over: null }) => void
  onDragStart?: (event: { active: { id: string } }) => void
} = {}

vi.mock('@dnd-kit/core', async importOriginal => ({
  ...(await importOriginal<typeof DndKit>()),
  DndContext: ({
    children,
    collisionDetection,
    onDragCancel,
    onDragEnd,
    onDragStart
  }: {
    children: React.ReactNode
    collisionDetection: DndKit.CollisionDetection
    onDragCancel?: () => void
    onDragEnd?: (event: { active: { id: string }; activatorEvent: Event; over: null }) => void
    onDragStart?: (event: { active: { id: string } }) => void
  }) => {
    captured.collisionDetection = collisionDetection
    captured.onDragStart = onDragStart
    captured.onDragEnd = onDragEnd
    captured.onDragCancel = onDragCancel

    return <div>{children}</div>
  }
}))

vi.mock('@dnd-kit/sortable', () => ({
  arrayMove: vi.fn(),
  SortableContext: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  useSortable: vi.fn(),
  verticalListSortingStrategy: vi.fn()
}))

import { ReorderableList } from './reorderable-list'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('ReorderableList drag Escape layer (HADESK-169)', () => {
  it('claims ESCAPE_PRIORITY.drag while dragging so Esc does not leak to lower layers, and releases on cancel/end/unmount', () => {
    const { unmount } = render(
      <ReorderableList ids={['a', 'b']} onReorder={vi.fn()}>
        <div>item</div>
      </ReorderableList>
    )

    expect(isTopEscapeLayer(ESCAPE_PRIORITY.overlay)).toBe(true)
    expect(isTopEscapeLayer(ESCAPE_PRIORITY.drag - 1)).toBe(true)

    captured.onDragStart?.({ active: { id: 'a' } })
    expect(isTopEscapeLayer(ESCAPE_PRIORITY.overlay)).toBe(false)
    expect(isTopEscapeLayer(ESCAPE_PRIORITY.drag - 1)).toBe(false)

    captured.onDragCancel?.()
    expect(isTopEscapeLayer(ESCAPE_PRIORITY.overlay)).toBe(true)
    expect(isTopEscapeLayer(ESCAPE_PRIORITY.drag - 1)).toBe(true)

    captured.onDragStart?.({ active: { id: 'a' } })
    expect(isTopEscapeLayer(ESCAPE_PRIORITY.drag - 1)).toBe(false)

    unmount()
    expect(isTopEscapeLayer(ESCAPE_PRIORITY.drag - 1)).toBe(true)
  })
})

describe('ReorderableList collision detection', () => {
  it('rejects a pointer outside the list without changing in-list or keyboard sorting', () => {
    render(
      <ReorderableList ids={['a', 'b']} onReorder={vi.fn()}>
        <div>item</div>
      </ReorderableList>
    )
    const first = { bottom: 132, height: 32, left: 0, right: 200, top: 100, width: 200 }
    const second = { ...first, bottom: 168, top: 136 }
    const args = {
      active: { data: { current: undefined }, id: 'a', rect: { current: { initial: first, translated: first } } },
      collisionRect: second,
      droppableContainers: [
        {
          data: { current: undefined },
          disabled: false,
          id: 'a',
          key: 'a',
          node: { current: null },
          rect: { current: first }
        },
        {
          data: { current: undefined },
          disabled: false,
          id: 'b',
          key: 'b',
          node: { current: null },
          rect: { current: second }
        }
      ],
      droppableRects: new Map([
        ['a', first],
        ['b', second]
      ])
    }

    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 400, y: 150 } })).toEqual([])
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 100, y: 200 } })).toEqual([])
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 100, y: 134 } })?.[0]?.id).toBe('b')
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: null })?.[0]?.id).toBe('b')
  })

  it('keeps sorting across enclosing sidebar horizontal padding and small vertical overshoot, then cuts off outside', () => {
    const rect = (box: { bottom: number; left: number; right: number; top: number }) =>
      ({ ...box, height: box.bottom - box.top, width: box.right - box.left, x: box.left, y: box.top }) as DOMRect

    const { container } = render(
      <div data-slot="sidebar">
        <ReorderableList ids={['a', 'b']} onReorder={vi.fn()}>
          <div data-row="a">a</div>
          <div data-row="b">b</div>
        </ReorderableList>
      </div>
    )
    const sidebar = container.querySelector<HTMLElement>('[data-slot="sidebar"]')!
    const rowA = container.querySelector<HTMLElement>('[data-row="a"]')!
    const rowB = container.querySelector<HTMLElement>('[data-row="b"]')!

    vi.spyOn(sidebar, 'getBoundingClientRect').mockReturnValue(rect({ bottom: 400, left: 0, right: 248, top: 0 }))

    const first = { bottom: 132, height: 32, left: 24, right: 224, top: 100, width: 200 }
    const second = { ...first, bottom: 168, top: 136 }
    const args = {
      active: { data: { current: undefined }, id: 'a', rect: { current: { initial: first, translated: first } } },
      collisionRect: second,
      droppableContainers: [
        {
          data: { current: undefined },
          disabled: false,
          id: 'a',
          key: 'a',
          node: { current: rowA },
          rect: { current: first }
        },
        {
          data: { current: undefined },
          disabled: false,
          id: 'b',
          key: 'b',
          node: { current: rowB },
          rect: { current: second }
        }
      ],
      droppableRects: new Map([
        ['a', first],
        ['b', second]
      ])
    }

    // Drift into the sidebar's 24px left/right padding keeps reordering active.
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 12, y: 150 } })?.[0]?.id).toBe('b')
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 236, y: 150 } })?.[0]?.id).toBe('b')
    // Crossing the sidebar's horizontal edge into a workspace pane (LTR or RTL) stops reordering.
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 260, y: 150 } })).toEqual([])
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: -4, y: 150 } })).toEqual([])

    // Small vertical overshoot past the first/last row keeps edge reordering reliable.
    expect(
      captured.collisionDetection?.({ ...args, collisionRect: first, pointerCoordinates: { x: 120, y: 92 } })?.[0]?.id
    ).toBe('a')
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 120, y: 180 } })?.[0]?.id).toBe('b')
    // Dragging clearly above or below the list rejects sorting.
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 120, y: 76 } })).toEqual([])
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 120, y: 192 } })).toEqual([])
  })

  it('clips vertical bounds to the scroll container so scrolled-out rows behind headers cannot match', () => {
    const rect = (box: { bottom: number; left: number; right: number; top: number }) =>
      ({ ...box, height: box.bottom - box.top, width: box.right - box.left, x: box.left, y: box.top }) as DOMRect

    const { container } = render(
      <div data-slot="sidebar">
        <div data-scroller="" style={{ overflowY: 'auto' }}>
          <ReorderableList ids={['offscreen-top', 'visible', 'offscreen-bottom']} onReorder={vi.fn()}>
            <div data-row="offscreen-top">top</div>
            <div data-row="visible">visible</div>
            <div data-row="offscreen-bottom">bottom</div>
          </ReorderableList>
        </div>
      </div>
    )
    const sidebar = container.querySelector<HTMLElement>('[data-slot="sidebar"]')!
    const scroller = container.querySelector<HTMLElement>('[data-scroller]')!
    const rowTop = container.querySelector<HTMLElement>('[data-row="offscreen-top"]')!
    const rowMid = container.querySelector<HTMLElement>('[data-row="visible"]')!
    const rowBot = container.querySelector<HTMLElement>('[data-row="offscreen-bottom"]')!

    vi.spyOn(sidebar, 'getBoundingClientRect').mockReturnValue(rect({ bottom: 400, left: 0, right: 248, top: 0 }))
    vi.spyOn(scroller, 'getBoundingClientRect').mockReturnValue(rect({ bottom: 300, left: 0, right: 248, top: 120 }))

    const topRect = { bottom: -168, height: 32, left: 24, right: 224, top: -200, width: 200 }
    const midRect = { bottom: 200, height: 32, left: 24, right: 224, top: 168, width: 200 }
    const botRect = { bottom: 532, height: 32, left: 24, right: 224, top: 500, width: 200 }
    const args = {
      active: {
        data: { current: undefined },
        id: 'visible',
        rect: { current: { initial: midRect, translated: midRect } }
      },
      collisionRect: midRect,
      droppableContainers: [
        {
          data: { current: undefined },
          disabled: false,
          id: 'offscreen-top',
          key: 'offscreen-top',
          node: { current: rowTop },
          rect: { current: topRect }
        },
        {
          data: { current: undefined },
          disabled: false,
          id: 'visible',
          key: 'visible',
          node: { current: rowMid },
          rect: { current: midRect }
        },
        {
          data: { current: undefined },
          disabled: false,
          id: 'offscreen-bottom',
          key: 'offscreen-bottom',
          node: { current: rowBot },
          rect: { current: botRect }
        }
      ],
      droppableRects: new Map([
        ['offscreen-top', topRect],
        ['visible', midRect],
        ['offscreen-bottom', botRect]
      ])
    }

    // Pointer over Pinned/header above the scroll viewport (y=80) or footer below it (y=340)
    // must not match scrolled-out rows even though their raw droppableRects span -200..532.
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 120, y: 80 } })).toEqual([])
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 120, y: 340 } })).toEqual([])
    // Pointer inside the visible scroll viewport still sorts normally.
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 120, y: 180 } })?.[0]?.id).toBe('visible')
  })
})
