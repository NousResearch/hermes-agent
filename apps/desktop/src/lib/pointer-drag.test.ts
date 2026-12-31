// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { startPointerDrag } from './pointer-drag'

/** jsdom has no PointerEvent; a MouseEvent with a pointerId stands in for one. */
function pointer(type: string, { buttons, pointerId = 1 }: { buttons?: number; pointerId?: number } = {}) {
  const event = new MouseEvent(type, {
    bubbles: true,
    buttons: buttons ?? (type === 'pointermove' ? 1 : 0),
    clientX: 10,
    clientY: 10
  })

  Object.defineProperty(event, 'pointerId', { value: pointerId })
  window.dispatchEvent(event)
}

let stop: (() => void) | null = null

afterEach(() => {
  stop?.()
  stop = null
})

function drag(pointerId = 1) {
  const onMove = vi.fn()
  const onEnd = vi.fn()
  const onCancel = vi.fn()

  stop = startPointerDrag(onMove, { onCancel, onEnd, pointerId })

  return { onCancel, onEnd, onMove }
}

describe('startPointerDrag', () => {
  it('completes on the owning pointer’s release', () => {
    const { onCancel, onEnd, onMove } = drag()

    pointer('pointermove')
    pointer('pointerup')

    expect(onMove).toHaveBeenCalledTimes(1)
    expect(onEnd).toHaveBeenCalledTimes(1)
    expect(onCancel).not.toHaveBeenCalled()
  })

  it('reports a system cancel as a cancel, never as a completion, and stops tracking', () => {
    const { onCancel, onEnd, onMove } = drag()

    pointer('pointermove')
    pointer('pointercancel')
    pointer('pointermove')
    pointer('pointerup')

    expect(onCancel).toHaveBeenCalledTimes(1)
    expect(onEnd).not.toHaveBeenCalled()
    expect(onMove).toHaveBeenCalledTimes(1)
  })

  it('treats a move with no button held as a cancel, not a jump', () => {
    const { onCancel, onEnd, onMove } = drag()

    pointer('pointermove', { buttons: 0 })
    pointer('pointerup')

    expect(onMove).not.toHaveBeenCalled()
    expect(onCancel).toHaveBeenCalledTimes(1)
    expect(onEnd).not.toHaveBeenCalled()
  })

  it('ignores every event from a pointer other than the one that pressed', () => {
    const { onCancel, onEnd, onMove } = drag(1)

    // A second pointer moving first must not claim the gesture.
    pointer('pointermove', { pointerId: 2 })
    pointer('pointerup', { pointerId: 2 })
    pointer('pointercancel', { pointerId: 2 })

    expect(onMove).not.toHaveBeenCalled()
    expect(onEnd).not.toHaveBeenCalled()
    expect(onCancel).not.toHaveBeenCalled()

    pointer('pointermove', { pointerId: 1 })
    pointer('pointerup', { pointerId: 1 })

    expect(onMove).toHaveBeenCalledTimes(1)
    expect(onEnd).toHaveBeenCalledTimes(1)
  })
})
