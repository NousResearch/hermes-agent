// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $computerUseInputGeneration,
  $liveCopilotEnabled,
  $liveCopilotPaused,
  resetLiveCopilotForTests
} from '@/store/live-copilot'
import { $messages } from '@/store/session'

import {
  COPILOT_POINTER_PAUSE_PX,
  isIgnorableCopilotPointer,
  pauseLiveCopilot,
  resumeLiveCopilot,
  stopLiveCopilot,
  useCopilotEmergencyStop
} from './use-copilot-emergency-stop'

function actingMessages() {
  $messages.set([
    {
      id: 'a1',
      parts: [{ toolCallId: 'c1', toolName: 'computer_use', type: 'tool-call' }],
      role: 'assistant'
    } as never
  ])
}

beforeEach(() => {
  resetLiveCopilotForTests()
  $liveCopilotEnabled.set(true)
  $messages.set([])
})

afterEach(() => {
  cleanup()
  resetLiveCopilotForTests()
  $messages.set([])
})

describe('useCopilotEmergencyStop', () => {
  it('pauses on Esc while computer_use is acting and haltRuns', () => {
    const haltRun = vi.fn()
    actingMessages()
    renderHook(() => useCopilotEmergencyStop({ enabled: true, haltRun }))

    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Escape' }))
    })

    expect($liveCopilotPaused.get()).toBe(true)
    expect(haltRun).toHaveBeenCalledTimes(1)
    expect($computerUseInputGeneration.get()).toBe(1)
  })

  it('ignores jitter and synthetic pointer events', () => {
    expect(isIgnorableCopilotPointer({ isTrusted: true, movementX: 0, movementY: 0 })).toBe(true)
    expect(isIgnorableCopilotPointer({ isTrusted: false, movementX: 40, movementY: 0 })).toBe(true)
    expect(isIgnorableCopilotPointer({ isTrusted: true, movementX: 12, movementY: 3 })).toBe(false)
  })

  it('pauses after a deliberate trusted pointer travel past the threshold', () => {
    const haltRun = vi.fn()
    actingMessages()
    renderHook(() => useCopilotEmergencyStop({ enabled: true, haltRun }))

    const move = (x: number, y: number, movementX: number, movementY: number) => {
      window.dispatchEvent(
        new PointerEvent('pointermove', { bubbles: true, clientX: x, clientY: y, movementX, movementY })
      )
    }

    act(() => {
      move(10, 10, 1, 0)
      move(12, 11, 2, 1)
    })

    expect($liveCopilotPaused.get()).toBe(false)

    act(() => {
      move(12 + COPILOT_POINTER_PAUSE_PX + 4, 11, COPILOT_POINTER_PAUSE_PX + 4, 0)
    })

    expect($liveCopilotPaused.get()).toBe(true)
    expect(haltRun).toHaveBeenCalledTimes(1)
  })

  it('invokes haltRun from the shared pause helper', () => {
    const haltRun = vi.fn()
    pauseLiveCopilot(haltRun)
    expect(haltRun).toHaveBeenCalledTimes(1)
    expect($liveCopilotPaused.get()).toBe(true)
  })

  it('resumes and stops from paused', () => {
    const haltRun = vi.fn()
    $liveCopilotPaused.set(true)

    resumeLiveCopilot()
    expect($liveCopilotPaused.get()).toBe(false)

    $liveCopilotPaused.set(true)
    stopLiveCopilot(haltRun)
    expect($liveCopilotEnabled.get()).toBe(false)
    expect($liveCopilotPaused.get()).toBe(false)
    expect(haltRun).toHaveBeenCalledTimes(1)
  })
})
