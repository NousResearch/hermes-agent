import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const mocks = vi.hoisted(() => ({
  deactivateFsss: vi.fn(),
  getFsssStatus: vi.fn(),
  invalidateHermesConfig: vi.fn(),
  notify: vi.fn(),
  notifyError: vi.fn(),
  saveFsssConfig: vi.fn()
}))

vi.mock('@/hermes', () => ({
  deactivateFsss: (scope?: unknown) => mocks.deactivateFsss(scope),
  getFsssStatus: (scope?: unknown) => mocks.getFsssStatus(scope),
  saveFsssConfig: (update: unknown, scope?: unknown) => mocks.saveFsssConfig(update, scope)
}))

vi.mock('@/store/notifications', () => ({ notify: mocks.notify, notifyError: mocks.notifyError }))

// The card only reads the request scope through this hook; stub it so the
// heavy store graph (gateway/profile/session) stays out of the test.
vi.mock('./profile-scope', () => ({ useSettingsRequestScope: () => undefined }))

vi.mock('../hooks/use-config-record', () => ({ invalidateHermesConfig: mocks.invalidateHermesConfig }))

// Render the redesign (portal) shell so the group title, meta badge and card
// chrome all participate, like the live Settings → Model page.
vi.mock('@/store/shell-variant', () => ({ usePortalShell: () => true }))

import { FallbackStickyCard } from './fallback-sticky-card'

function statusFixture(overrides: Record<string, unknown> = {}) {
  return {
    active: false,
    armed_at: null,
    consecutive_failures: 0,
    duration_hours: 12,
    enabled: false,
    last_failure_at: null,
    last_success_at: null,
    remaining_seconds: 0,
    state_file: '/tmp/fsss_state.json',
    sticky_route: null,
    sticky_until: 0,
    trigger_failures: 3,
    ...overrides
  }
}

function renderCard() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    <QueryClientProvider client={client}>
      <FallbackStickyCard />
    </QueryClientProvider>
  )
}

beforeEach(() => {
  vi.stubGlobal(
    'ResizeObserver',
    class ResizeObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
  )
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()

  mocks.getFsssStatus.mockResolvedValue(statusFixture())
  mocks.saveFsssConfig.mockImplementation(async (update: Record<string, unknown>) => ({
    ...statusFixture(update),
    ok: true
  }))
  mocks.deactivateFsss.mockResolvedValue({
    ...statusFixture({ active: false, remaining_seconds: 0 }),
    cleared_streak: 0,
    cleared_window: false,
    ok: true
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

describe('FallbackStickyCard', () => {
  it('renders the stored settings in the off state', async () => {
    renderCard()

    // The switch only exists once the status query has loaded (the skeleton
    // branch shares the group title), so wait for it before asserting.
    const toggle = await screen.findByRole('switch', { name: /enable sticky session/i })
    expect(screen.getByText('Fallback sticky session')).toBeTruthy()
    expect(screen.getByText('Off')).toBeTruthy()
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(screen.getByLabelText('Trigger after')).toBeTruthy()
    expect((screen.getByLabelText('Trigger after') as HTMLInputElement).value).toBe('3')
    expect((screen.getByLabelText('Sticky window') as HTMLInputElement).value).toBe('12')
    expect(screen.queryByRole('button', { name: /deactivate now/i })).toBeNull()
  })

  it('saves the toggle and refreshes the card state', async () => {
    renderCard()

    fireEvent.click(await screen.findByRole('switch', { name: /enable sticky session/i }))

    await waitFor(() => expect(mocks.saveFsssConfig).toHaveBeenCalledWith({ enabled: true }, undefined))
    await waitFor(() =>
      expect(screen.getByRole('switch', { name: /enable sticky session/i }).getAttribute('aria-checked')).toBe('true')
    )
    expect(mocks.invalidateHermesConfig).toHaveBeenCalled()
  })

  it('commits a typed trigger count on blur', async () => {
    renderCard()

    const input = await screen.findByLabelText('Trigger after')
    fireEvent.change(input, { target: { value: '5' } })
    fireEvent.blur(input)

    await waitFor(() => expect(mocks.saveFsssConfig).toHaveBeenCalledWith({ trigger_failures: 5 }, undefined))
  })

  it('clamps the trigger count to the floor of 1', async () => {
    renderCard()

    const input = await screen.findByLabelText('Trigger after')
    fireEvent.change(input, { target: { value: '0' } })
    fireEvent.blur(input)

    await waitFor(() => expect(mocks.saveFsssConfig).toHaveBeenCalledWith({ trigger_failures: 1 }, undefined))
  })

  it('commits a typed sticky window on blur', async () => {
    renderCard()

    const input = await screen.findByLabelText('Sticky window')
    fireEvent.change(input, { target: { value: '6' } })
    fireEvent.blur(input)

    await waitFor(() => expect(mocks.saveFsssConfig).toHaveBeenCalledWith({ duration_hours: 6 }, undefined))
  })

  it('shows the armed window, its route and the countdown, and deactivates', async () => {
    mocks.getFsssStatus.mockResolvedValue(
      statusFixture({
        active: true,
        armed_at: 1_000,
        consecutive_failures: 3,
        remaining_seconds: 5_000,
        sticky_route: { model: 'qwen3', provider: 'local' },
        sticky_until: 6_000
      })
    )
    renderCard()

    expect(await screen.findByText('Armed · 1h 23m left')).toBeTruthy()
    expect(screen.getByText('Sticky window active')).toBeTruthy()
    expect(screen.getByText('Serving local/qwen3')).toBeTruthy()
    expect(screen.getByText('1h 23m')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: /deactivate now/i }))

    await waitFor(() => expect(mocks.deactivateFsss).toHaveBeenCalledWith(undefined))
    expect(mocks.notify).toHaveBeenCalledWith({ kind: 'success', message: 'Sticky window cleared.' })
  })

  it('shows the failure streak while enabled but not armed', async () => {
    mocks.getFsssStatus.mockResolvedValue(statusFixture({ consecutive_failures: 2, enabled: true }))
    renderCard()

    expect(await screen.findByText('2/3 failures')).toBeTruthy()
  })

  it('reports a failed save', async () => {
    mocks.saveFsssConfig.mockRejectedValue(new Error('boom'))
    renderCard()

    fireEvent.click(await screen.findByRole('switch', { name: /enable sticky session/i }))

    await waitFor(() =>
      expect(mocks.notifyError).toHaveBeenCalledWith(expect.any(Error), 'Could not save sticky-session settings')
    )
  })

  it('degrades away when the status endpoint is unavailable', async () => {
    mocks.getFsssStatus.mockRejectedValue(new Error('404'))
    const { container } = renderCard()

    await waitFor(() => expect(container.textContent).toBe(''))
  })

  it('shows a skeleton while the status loads', () => {
    let resolveStatus!: (value: ReturnType<typeof statusFixture>) => void
    mocks.getFsssStatus.mockReturnValue(new Promise(resolve => (resolveStatus = resolve)))
    const { container } = renderCard()

    expect(screen.queryByRole('switch')).toBeNull()
    expect(container.querySelector('[aria-hidden]')).toBeTruthy()

    act(() => resolveStatus(statusFixture()))
  })
})