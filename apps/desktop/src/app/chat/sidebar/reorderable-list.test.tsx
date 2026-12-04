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
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 100, y: 180 } })).toEqual([])
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: { x: 100, y: 134 } })?.[0]?.id).toBe('b')
    expect(captured.collisionDetection?.({ ...args, pointerCoordinates: null })?.[0]?.id).toBe('b')
  })
})
