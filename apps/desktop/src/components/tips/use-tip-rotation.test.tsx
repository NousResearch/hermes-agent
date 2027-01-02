import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter, type NavigateFunction, useNavigate } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { markOnboardingDecided } from '@/store/onboarding-presence'
import { $awaitingResponse, $busy, $connection } from '@/store/session'
import { $activeTip, $nextTipAt, $retiredTips, $tipsEnabled, $tipShownAt } from '@/store/tips'

import { useTipRotation } from './use-tip-rotation'

// Onboarding's due check answered "not due": first-run surfaces are free to show.
markOnboardingDecided()

vi.mock('@/store/tutorial-lifetime', () => ({ checkTutorialLifetime: vi.fn() }))

const reply = async (request: { path: string }) =>
  request.path.endsWith('/jobs')
    ? { jobs: [] }
    : {
        enabled: true,
        runtime_installed: true,
        update_available: true,
        configured_tag: 'target'
      }

const api = vi.fn(reply)

function Harness() {
  useTipRotation(en.tips)

  return <button data-tour="model-pill">Model</button>
}

function mount() {
  return render(
    <MemoryRouter>
      <Harness />
    </MemoryRouter>
  )
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.spyOn(Math, 'random').mockReturnValue(0)
  vi.spyOn(globalThis.document, 'hasFocus').mockReturnValue(true)
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 160, 32))
  // jsdom has no hit testing: nothing covers the pill, so the pill is what a point on it hits.
  window.document.elementFromPoint = () => window.document.querySelector('[data-tour="model-pill"]')
  $connection.set({ mode: 'local' } as never)
  $localModelsEnabled.set(true)
  $tipsEnabled.set(true)
  $activeTip.set(null)
  $nextTipAt.set(null)
  $retiredTips.set([])
  $tipShownAt.set({})
  $busy.set(false)
  $awaitingResponse.set(false)
  vi.clearAllMocks()
  api.mockReset().mockImplementation(reply)
  window.hermesDesktop = { api } as never
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
})
it('offers the update at the first quiet moment despite tutorial settling and cooldown', async () => {
  $nextTipAt.set(Date.now() + 6 * 60 * 60_000)
  mount()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2_000)
  })
  expect($activeTip.get()?.action?.label).toBe('Update now')
  expect(api.mock.calls.some(([request]) => 'method' in request && request.method === 'POST')).toBe(false)
})

it('does not turn the quiet-moment check into constant backend polling', async () => {
  api.mockImplementation(async request =>
    request.path.endsWith('/jobs')
      ? { jobs: [] }
      : {
          enabled: true,
          runtime_installed: true,
          update_available: false,
          configured_tag: 'target'
        }
  )
  mount()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(50_000)
  })
  expect(api.mock.calls.filter(([request]) => request.path.endsWith('/status'))).toHaveLength(1)
  expect($activeTip.get()).toBeNull()
})

it('retries a transient startup failure within a few seconds', async () => {
  api.mockRejectedValueOnce(new Error('backend starting'))
  mount()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(8_000)
  })
  expect($activeTip.get()?.action?.label).toBe('Update now')
})

it('waits for an active response and typing to stop', async () => {
  $busy.set(true)
  $awaitingResponse.set(true)
  mount()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(3_000)
  })
  expect(api).not.toHaveBeenCalled()
  $busy.set(false)
  $awaitingResponse.set(false)
  window.dispatchEvent(new KeyboardEvent('keydown', { key: 'a' }))
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4_000)
  })
  expect($activeTip.get()).toBeNull()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2_000)
  })
  expect($activeTip.get()?.action?.label).toBe('Update now')
})

it('waits for a focused chat with no menu open', async () => {
  const focus = vi.spyOn(globalThis.document, 'hasFocus').mockReturnValue(false)
  const menu = globalThis.document.createElement('div')
  menu.setAttribute('role', 'menu')
  globalThis.document.body.append(menu)
  mount()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(3_000)
  })
  focus.mockReturnValue(true)
  await act(async () => {
    await vi.advanceTimersByTimeAsync(3_000)
  })
  expect(api).not.toHaveBeenCalled()
  menu.remove()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2_000)
  })
  expect($activeTip.get()?.action?.label).toBe('Update now')
})

it('does not consume the update before the model pill is visible', async () => {
  const geometry = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect())
  mount()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(3_000)
  })
  expect(api).not.toHaveBeenCalled()
  expect($tipShownAt.get()).toEqual({})
  geometry.mockReturnValue(new DOMRect(0, 0, 160, 32))
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2_000)
  })
  expect($activeTip.get()?.action?.label).toBe('Update now')
})

it('stops the fast check when the host unmounts', async () => {
  api.mockImplementation(async request =>
    request.path.endsWith('/jobs')
      ? { jobs: [] }
      : {
          enabled: true,
          runtime_installed: true,
          update_available: false,
          configured_tag: 'target'
        }
  )
  const view = mount()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2_000)
  })
  const calls = api.mock.calls.length
  view.unmount()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(120_000)
  })
  expect(api).toHaveBeenCalledTimes(calls)
  expect(vi.getTimerCount()).toBe(0)
})

it('does not run the 1s update timer on remote connections, sleeps across the 60s cache when up to date, and pauses on blur/hidden', async () => {
  // Remote connection: zero update-timer wakes and zero elementFromPoint hits over 30s.
  $connection.set({ mode: 'remote' } as never)
  const hitTest = vi.spyOn(window.document, 'elementFromPoint')
  const remoteView = mount()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(29_000)
  })
  expect(hitTest).not.toHaveBeenCalled()
  expect(api).not.toHaveBeenCalled()
  remoteView.unmount()

  // Local connection with update_available: false -> sleeps across the 60s cache instead of hitting DOM every 1s.
  $connection.set({ mode: 'local' } as never)
  api.mockImplementation(async request =>
    request.path.endsWith('/jobs')
      ? { jobs: [] }
      : { enabled: true, runtime_installed: true, update_available: false, configured_tag: 'target' }
  )
  const localView = mount()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2_000)
  })
  hitTest.mockClear()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(50_000)
  })
  // Was ~50 calls (1/s); now <= 2 (at most one re-check at expiry).
  expect(hitTest.mock.calls.length).toBeLessThanOrEqual(2)

  // Explicit blur pauses all timers cleanly.
  act(() => {
    window.dispatchEvent(new Event('blur'))
  })
  expect(vi.getTimerCount()).toBe(0)
  localView.unmount()
})

it('does not measure the page again when the user switches chats', async () => {
  let navigate!: NavigateFunction

  function Router() {
    navigate = useNavigate()

    return <Harness />
  }

  render(
    <MemoryRouter>
      <Router />
    </MemoryRouter>
  )
  const measured = vi.mocked(HTMLElement.prototype.getBoundingClientRect)
  measured.mockClear()

  for (const chat of ['/chat-a', '/chat-b', '/chat-c']) {
    await act(async () => void navigate(chat))
  }

  expect(measured).not.toHaveBeenCalled()
})
