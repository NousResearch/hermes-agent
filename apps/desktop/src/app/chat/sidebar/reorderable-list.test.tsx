// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ESCAPE_PRIORITY, isTopEscapeLayer } from '@/lib/escape-layers'

const captured: {
  onDragCancel?: () => void
  onDragEnd?: (event: { active: { id: string }; activatorEvent: Event; over: null }) => void
  onDragStart?: (event: { active: { id: string } }) => void
} = {}

vi.mock('@dnd-kit/core', () => ({
  closestCenter: vi.fn(),
  DndContext: ({
    children,
    onDragCancel,
    onDragEnd,
    onDragStart
  }: {
    children: React.ReactNode
    onDragCancel?: () => void
    onDragEnd?: (event: { active: { id: string }; activatorEvent: Event; over: null }) => void
    onDragStart?: (event: { active: { id: string } }) => void
  }) => {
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
