// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $voiceConversationStartRequest } from '@/store/composer'
import { $liveCopilotEnabled, $liveCopilotPaused, resetLiveCopilotForTests } from '@/store/live-copilot'

import { OverviewLiveCopilot } from './overview-live-copilot'

vi.mock('@/api/toolsets', () => ({
  getComputerUseStatus: vi.fn(async () => ({ ready: true }))
}))

vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
  arc: vi.fn(),
  beginPath: vi.fn(),
  canvas: { height: 72, width: 72 },
  clearRect: vi.fn(),
  createRadialGradient: vi.fn(() => ({ addColorStop: vi.fn() })),
  fill: vi.fn(),
  fillStyle: '',
  globalAlpha: 1,
  lineWidth: 1,
  setTransform: vi.fn(),
  stroke: vi.fn(),
  strokeStyle: ''
} as unknown as CanvasRenderingContext2D)

beforeEach(() => {
  resetLiveCopilotForTests()
})

afterEach(() => {
  cleanup()
  resetLiveCopilotForTests()
})

function renderCopilot() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <OverviewLiveCopilot />
    </I18nProvider>
  )
}

describe('OverviewLiveCopilot', () => {
  it('starts voice when Live Copilot is turned on', () => {
    const before = $voiceConversationStartRequest.get()
    renderCopilot()

    fireEvent.click(screen.getByRole('switch', { name: 'Live Copilot' }))

    expect($liveCopilotEnabled.get()).toBe(true)
    expect($voiceConversationStartRequest.get()).toBe(before + 1)
    expect(screen.getByText('Listening')).toBeTruthy()
  })

  it('shows Resume and Stop while paused', () => {
    $liveCopilotEnabled.set(true)
    $liveCopilotPaused.set(true)
    renderCopilot()

    expect(screen.getByText('Paused — Esc or move mouse to pause')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Resume' }))
    expect($liveCopilotPaused.get()).toBe(false)
  })
})
