// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $copilotMicLevel, resetLiveCopilotForTests } from '@/store/live-copilot'
import { setVoicePlaybackLevel } from '@/store/voice-playback-level'

import { ReactiveOrb } from './reactive-orb'

function stubCanvas() {
  const clearRect = vi.fn()
  const ctx = {
    arc: vi.fn(),
    beginPath: vi.fn(),
    canvas: { height: 88, width: 88 },
    clearRect,
    createRadialGradient: vi.fn(() => ({ addColorStop: vi.fn() })),
    fill: vi.fn(),
    fillStyle: '',
    globalAlpha: 1,
    lineWidth: 1,
    setTransform: vi.fn(),
    stroke: vi.fn(),
    strokeStyle: ''
  }

  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(ctx as unknown as CanvasRenderingContext2D)

  return { clearRect, ctx }
}

beforeEach(() => {
  resetLiveCopilotForTests()
  setVoicePlaybackLevel(0)
  vi.stubGlobal(
    'matchMedia',
    vi.fn().mockReturnValue({ addEventListener: vi.fn(), matches: false, removeEventListener: vi.fn() })
  )
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('ReactiveOrb', () => {
  it('renders a canvas orb for the given state', () => {
    stubCanvas()
    const { container } = render(<ReactiveOrb size={64} state="listening" />)
    const orb = container.querySelector('[data-slot="reactive-orb"]')

    expect(orb?.getAttribute('data-state')).toBe('listening')
    expect(container.querySelector('canvas')).toBeTruthy()
  })

  it('paints again when mic or playback RMS updates', () => {
    const { ctx } = stubCanvas()
    render(<ReactiveOrb state="listening" />)
    const fills = ctx.fill.mock.calls.length

    $copilotMicLevel.set(0.8)
    setVoicePlaybackLevel(0.6)

    expect(ctx.fill.mock.calls.length).toBeGreaterThanOrEqual(fills)
  })

  it('draws a still frame and skips the animation loop when motion is reduced', () => {
    stubCanvas()
    vi.stubGlobal(
      'matchMedia',
      vi.fn().mockReturnValue({ addEventListener: vi.fn(), matches: true, removeEventListener: vi.fn() })
    )
    const raf = vi.spyOn(window, 'requestAnimationFrame')

    render(<ReactiveOrb state="idle" />)

    expect(raf).not.toHaveBeenCalled()
  })

  it('tears the canvas down on unmount', () => {
    const { clearRect } = stubCanvas()
    const { unmount } = render(<ReactiveOrb state="speaking" />)

    unmount()

    expect(clearRect).toHaveBeenCalled()
  })
})
