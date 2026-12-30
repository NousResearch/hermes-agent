import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { I18nProvider } from '@/i18n'
import { $backgroundStatusBySession, resetBackgroundPollingGuard } from '@/store/composer-status'
import { $gateway } from '@/store/gateway'
import { $liveWorkRoster, setLiveWorkRosterSource } from '@/store/live-work-roster'
import { $gatewayState } from '@/store/session'
import { nextSessionClock, resetBackgroundPollingGuardAfterRebind } from '@/store/session-gone-latch'

import { ComposerStatusStack } from './index'

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}

vi.stubGlobal('ResizeObserver', ResizeObserverStub)

const SID = 'sess-bg-sync'
const RUNNING_PROC = { command: 'pnpm dev', session_id: 'bg-1', status: 'running' }

function renderStack(visible = true, sessionId = SID) {
  return render(
    <MemoryRouter initialEntries={['/settings']}>
      <I18nProvider configClient={null} initialLocale="en">
        <PaneVisibleContext.Provider value={visible}>
          <ComposerStatusStack queue={null} sessionId={sessionId} />
        </PaneVisibleContext.Provider>
      </I18nProvider>
    </MemoryRouter>
  )
}

describe('ComposerStatusStack background process bar sync', () => {
  beforeEach(() => {
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
    $backgroundStatusBySession.set({})
    $liveWorkRoster.set({})
    $gatewayState.set('idle')
    resetBackgroundPollingGuard()
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    $gateway.set(null as never)
    $backgroundStatusBySession.set({})
    $liveWorkRoster.set({})
    $gatewayState.set('idle')
    resetBackgroundPollingGuard()
  })

  it('shows the background bar once the gateway connects/reconnects without sessionId changing', async () => {
    let connected = false

    const request = vi.fn(async (method: string) => {
      if (method === 'process.list') {
        if (!connected) {
          throw new Error('not connected')
        }

        return { processes: [RUNNING_PROC] }
      }

      if (method === 'session.control.read') {
        return { control: null }
      }

      return {}
    })

    $gateway.set({ request } as never)
    $gatewayState.set('connecting')

    renderStack(true)
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(screen.queryByText('1 Background')).toBeNull()

    connected = true
    act(() => {
      $gatewayState.set('open')
    })

    await waitFor(() => {
      expect(screen.getByText('1 Background')).toBeTruthy()
    })
  })

  it('shows the background bar after a canonical same-id session.resume rebind', async () => {
    let alive = false

    const request = vi.fn(async (method: string) => {
      if (method === 'process.list') {
        if (!alive) {
          throw new Error('session not found')
        }

        return { processes: [RUNNING_PROC] }
      }

      if (method === 'session.control.read') {
        return { control: null }
      }

      return {}
    })

    $gateway.set({ request } as never)
    $gatewayState.set('open')

    renderStack(true)
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(screen.queryByText('1 Background')).toBeNull()

    // Gateway re-attaches the same canonical session id via session.resume.
    alive = true
    act(() => {
      resetBackgroundPollingGuardAfterRebind('session.resume', { session_id: SID }, { session_id: SID })
    })

    await waitFor(() => {
      expect(screen.getByText('1 Background')).toBeTruthy()
    })
  })

  it('shows a background process started while a keep-alive tab was hidden upon reveal', async () => {
    let running = false

    const request = vi.fn(async (method: string) => {
      if (method === 'process.list') {
        return { processes: running ? [RUNNING_PROC] : [] }
      }

      if (method === 'session.control.read') {
        return { control: null }
      }

      return {}
    })

    $gateway.set({ request } as never)
    $gatewayState.set('open')

    const view = renderStack(false)
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(screen.queryByText('1 Background')).toBeNull()

    running = true
    view.rerender(
      <MemoryRouter initialEntries={['/settings']}>
        <I18nProvider configClient={null} initialLocale="en">
          <PaneVisibleContext.Provider value>
            <ComposerStatusStack queue={null} sessionId={SID} />
          </PaneVisibleContext.Provider>
        </I18nProvider>
      </MemoryRouter>
    )

    await waitFor(() => {
      expect(screen.getByText('1 Background')).toBeTruthy()
    })
  })

  it('re-reads process.list when a keep-alive tab is revealed, not when it is hidden', async () => {
    const request = vi.fn(async (method: string) => {
      if (method === 'process.list') {
        return { processes: [] }
      }

      return method === 'session.control.read' ? { control: null } : {}
    })

    const reads = () => request.mock.calls.filter(([method]) => method === 'process.list').length

    const tree = (visible: boolean) => (
      <MemoryRouter initialEntries={['/settings']}>
        <I18nProvider configClient={null} initialLocale="en">
          <PaneVisibleContext.Provider value={visible}>
            <ComposerStatusStack queue={null} sessionId={SID} />
          </PaneVisibleContext.Provider>
        </I18nProvider>
      </MemoryRouter>
    )

    $gateway.set({ request } as never)
    const view = render(tree(true))
    await waitFor(() => expect(reads()).toBe(1))

    view.rerender(tree(false))
    await act(async () => {
      await Promise.resolve()
    })
    expect(reads()).toBe(1)

    view.rerender(tree(true))
    await waitFor(() => expect(reads()).toBe(2))
  })

  it('re-syncs on window focus and visibilitychange even when no background row is shown yet', async () => {
    let running = false

    const request = vi.fn(async (method: string) => {
      if (method === 'process.list') {
        return { processes: running ? [RUNNING_PROC] : [] }
      }

      if (method === 'session.control.read') {
        return { control: null }
      }

      return {}
    })

    $gateway.set({ request } as never)
    $gatewayState.set('open')

    renderStack(true)
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(screen.queryByText('1 Background')).toBeNull()

    running = true
    act(() => {
      window.document.dispatchEvent(new Event('visibilitychange'))
    })

    await waitFor(() => {
      expect(screen.getByText('1 Background')).toBeTruthy()
    })
  })

  it('hydrates the background bar when the live-work roster reports background work for this session', async () => {
    let running = false

    const request = vi.fn(async (method: string) => {
      if (method === 'process.list') {
        return { processes: running ? [RUNNING_PROC] : [] }
      }

      if (method === 'session.control.read') {
        return { control: null }
      }

      return {}
    })

    $gateway.set({ request } as never)
    $gatewayState.set('open')

    renderStack(true)
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(screen.queryByText('1 Background')).toBeNull()

    running = true
    act(() => {
      setLiveWorkRosterSource('primary', [{ background: 1, session_id: SID, subagents: 0 }], Date.now() + 1000, [SID])
    })

    await waitFor(() => {
      expect(screen.getByText('1 Background')).toBeTruthy()
    })
  })

  it('skips a duplicate process.list when an earlier session.activate resolves after the mount seed, but refreshes on a later rebind', async () => {
    const request = vi.fn(async (method: string) => {
      if (method === 'process.list') {
        return { processes: [] }
      }

      if (method === 'session.control.read') {
        return { control: null }
      }

      return {}
    })

    $gateway.set({ request } as never)
    $gatewayState.set('open')

    const activateStartedAt = nextSessionClock()
    renderStack(true)
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })

    const countProcessList = () => request.mock.calls.filter(([method]) => method === 'process.list').length
    expect(countProcessList()).toBe(1)

    // session.activate started BEFORE the mount seed and recovered no gone latch.
    act(() => {
      resetBackgroundPollingGuardAfterRebind(
        'session.activate',
        { session_id: SID },
        { session_id: SID },
        activateStartedAt
      )
    })
    await act(async () => {
      await Promise.resolve()
    })
    expect(countProcessList()).toBe(1)

    // A later rebind starting AFTER the seed still triggers a fresh read.
    const laterRebindStartedAt = nextSessionClock()
    act(() => {
      resetBackgroundPollingGuardAfterRebind(
        'session.resume',
        { session_id: SID },
        { session_id: SID },
        laterRebindStartedAt
      )
    })
    await act(async () => {
      await Promise.resolve()
    })
    expect(countProcessList()).toBe(2)
  })
})
