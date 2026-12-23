import { act, cleanup, fireEvent, render, renderHook, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useRememberedNavigation } from '@/app/contrib/hooks/use-remembered-navigation'
import { en } from '@/i18n/en'
import { $desktopBoot, registerBootRetry } from '@/store/boot'
import { $gatewaySwitching } from '@/store/gateway-switch'
import { $desktopOnboarding } from '@/store/onboarding'
import { $introView } from '@/store/onboarding-intro'
import { markOnboardingDecided, rememberOnboardingDue, resetOnboardingDecided } from '@/store/onboarding-presence'
import { setGatewayState, setRememberedSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

import { BootFailureOverlay } from './boot-failure-overlay'
import { GatewayConnectingOverlay } from './gateway-connecting-overlay'
import { $firstRunRemoteSetupOpen, FirstRunRemoteSetupHost } from './shell-modal-hosts'

// Repro for the "remote gateway → stuck on CONNECTING, no way to settings"
// report. The connecting overlay (full-screen, pointer-events on) used
// to be shown whenever `gatewayState !== 'open' && !boot.error`. The ONLY escape
// hatch — BootFailureOverlay, which has "Use local gateway" / "Sign in" /
// "Retry" — only renders when `boot.error` is set.
//
// useGatewayBoot only calls failDesktopBoot() (which sets boot.error) when the
// INITIAL boot() throws. After the first successful connect (bootCompleted),
// any later socket drop goes through scheduleReconnect(), which loops FOREVER
// against the dead remote. So gatewayState sits at 'closed'/'error' with
// boot.error null. The fix keeps the initial-boot overlay out of post-boot
// reconnects, leaving chat/settings usable while the reconnect loop runs.

function resetStores() {
  delete window.document.documentElement.dataset.hermesDesktopHost
  $shellChoice.set(false)
  setGatewayState('idle')
  $gatewaySwitching.set(false)
  $desktopBoot.set({
    error: null,
    fakeMode: false,
    message: 'ready',
    phase: 'renderer.ready',
    progress: 100,
    running: false,
    timestamp: Date.now(),
    visible: false
  })
  $desktopOnboarding.set({
    configured: true,
    flow: { status: 'idle' },
    mode: 'oauth',
    providers: null,
    reason: null,
    requested: false,
    firstRunSkipped: false,
    manual: false,
    localEndpoint: false,
    freeTierReady: false
  })
}

beforeEach(resetStores)
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const DESKTOP_HEADLINE = 'Loading the desktop app...'
const WEBAPP_HEADLINE = 'Loading the web app...'
const SUBTITLE = 'It opens here as soon as your agent is ready. This can take a moment.'

// The loading screen's display line marks it as up; match it by its own text so the recovery
// overlay's copy never reads as a false positive.
const loadingShown = () =>
  screen.queryByText(DESKTOP_HEADLINE) !== null || screen.queryByText(WEBAPP_HEADLINE) !== null

const isRecoveryShown = () =>
  Boolean(
    screen.queryByText(en.boot.failure.useLocalGateway) ||
    screen.queryByText(/retry/i) ||
    screen.queryByText(/sign in/i)
  )

describe('connecting overlay vs recovery surface', () => {
  it.each([true, false])('only a slow remote-only boot offers an early retry or another address (Light=%s)', async light => {
    vi.useFakeTimers()
    const resetBootstrap = vi.fn().mockResolvedValue({ ok: true })
    const retry = vi.fn()
    const unregister = registerBootRetry(retry)
    vi.stubGlobal('hermesDesktop', {
      remoteOnlyBackend: light,
      cloud: { status: async () => ({ signedIn: true }), discover: async () => ({ agents: [] }) },
      getConnectionConfig: async () => ({ envOverride: false }),
      resetBootstrap
    })
    try {
      $desktopBoot.set({ ...$desktopBoot.get(), running: true, visible: true, progress: 24, phase: 'backend.remote' })
      const { container } = render(<><GatewayConnectingOverlay /><FirstRunRemoteSetupHost /></>)
      expect(isRecoveryShown()).toBe(false)
      await act(async () => { await vi.advanceTimersByTimeAsync(6000) })
      expect(isRecoveryShown()).toBe(light)
      if (light) {
        fireEvent.click(screen.getByRole('button', { name: en.install.connectExistingTitle }))
        expect(screen.getByRole('button', { name: en.install.testConnection })).toBeTruthy()
        await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Sign in with Nous Portal' })) })
        expect(screen.getByText('No cloud machines yet')).toBeTruthy()
        expect(screen.queryByRole('button', { name: en.install.testConnection })).toBeNull()
        const toggle = screen.getByRole('button', { name: 'Switch account' })
        fireEvent.keyDown(toggle, { key: 'Enter' })
        // A body portal can receive clicks even while hidden behind the setup overlay.
        const item = within(container).getByRole('menuitem', { name: 'Sign in to another account' })
        fireEvent.keyDown(item, { key: 'Escape' })
        await act(async () => { await vi.advanceTimersByTimeAsync(0) })
        expect(toggle.ownerDocument.activeElement).toBe(toggle)
        fireEvent.click(screen.getByRole('button', { name: en.common.back }))
        expect(screen.getByRole('button', { name: en.install.testConnection })).toBeTruthy()
        fireEvent.click(screen.getByRole('button', { name: en.install.backToSetup }))
        await act(async () => { fireEvent.click(screen.getByRole('button', { name: en.boot.failure.retry })) })
        expect(resetBootstrap).toHaveBeenCalledOnce()
        expect(retry).toHaveBeenCalledOnce()
        await act(async () => { await vi.advanceTimersByTimeAsync(6000) })
        await act(async () => { fireEvent.click(screen.getByRole('button', { name: en.boot.failure.retry })) })
        expect(retry).toHaveBeenCalledTimes(2)
      }
    } finally {
      unregister()
      $firstRunRemoteSetupOpen.set(false)
      vi.useRealTimers()
    }
  })

  it.each<[string, boolean, (button: HTMLElement) => void]>([
    ['click', true, button => fireEvent.pointerDown(button)],
    ['Enter', true, button => fireEvent.keyDown(button, { key: 'Enter' })],
    ['Tab then Space', true, button => {
      fireEvent.keyDown(window.document.body, { key: 'Tab' })
      button.focus()
      fireEvent.keyDown(button, { key: ' ' })
    }],
    ['typing before Retry', false, button => {
      fireEvent.keyDown(window.document.body, { key: 't' })
      fireEvent.pointerDown(button)
    }],
    ['another address', false, () => {
      fireEvent.pointerDown(screen.getByRole('button', { name: en.install.connectExistingTitle }))
    }],
    ['shortcut on Retry', false, button => fireEvent.keyDown(button, { key: 'Enter', ctrlKey: true })]
  ])('slow Light boot: %s leaves restore eligible = %s', async (_action, restore, input) => {
    vi.useFakeTimers()
    vi.stubGlobal('hermesDesktop', {
      remoteOnlyBackend: true,
      getConnectionConfig: async () => ({ envOverride: false }),
      resetBootstrap: async () => ({ ok: true })
    })
    const retry = vi.fn()
    const unregister = registerBootRetry(retry)
    const navigate = vi.fn()
    const chat = makeSessionInfo({ id: 'saved-chat', profile: 'default', connection_id: 'local' })
    setRememberedSessionId(chat.id, 'default')

    try {
      $desktopBoot.set({ ...$desktopBoot.get(), running: true, visible: true, progress: 24, phase: 'backend.remote' })
      const view = renderHook(
        (ready: boolean) =>
          useRememberedNavigation({
            activeProfile: 'default',
            locationPathname: '/',
            navigate,
            profileReady: ready,
            resumeExhaustedSessionId: null,
            resumeLastSession: true,
            routedSessionId: null,
            sessions: ready ? [chat] : []
          }),
        { initialProps: false }
      )
      render(<GatewayConnectingOverlay />)
      await act(async () => {
        await vi.advanceTimersByTimeAsync(6000)
      })
      const button = screen.getByRole('button', { name: en.boot.failure.retry })

      input(button)
      await act(async () => {
        fireEvent.click(button)
      })
      expect(retry).toHaveBeenCalledOnce()
      view.rerender(true)

      if (restore) {
        expect(navigate).toHaveBeenCalledWith('/saved-chat', { replace: true })
      } else {
        expect(navigate).not.toHaveBeenCalled()
      }
    } finally {
      unregister()
      setRememberedSessionId(null, 'default')
      vi.useRealTimers()
    }
  })

  it('post-boot socket drops do not re-cover the app with the initial loading screen', async () => {
    // 1. Initial boot succeeded: gateway opened, boot completed (no error).
    setGatewayState('open')

    let rerender!: (ui: React.ReactElement) => void
    await act(async () => {
      const result = render(
        <>
          <GatewayConnectingOverlay />
          <BootFailureOverlay />
        </>
      )

      rerender = result.rerender
    })

    expect(loadingShown()).toBe(false)

    // 2. The remote VPS socket drops (sleep/wake, remote restart, network).
    //    bootCompleted is true, so useGatewayBoot routes this through
    //    scheduleReconnect() — boot.error stays NULL.
    await act(async () => {
      setGatewayState('closed')
      rerender!(
        <>
          <GatewayConnectingOverlay />
          <BootFailureOverlay />
        </>
      )
    })

    // The initial-boot connecting overlay stays out of the way, so settings and
    // the composer remain reachable during the reconnect loop.
    expect(loadingShown()).toBe(false)
    expect(isRecoveryShown()).toBe(false)

    // 3. Reconnect loops against the dead remote: gatewayState bounces closed
    //    → error → closed. Until the escalation path sets boot.error, the app
    //    remains usable instead of modal-blocked.
    await act(async () => {
      setGatewayState('error')
      rerender!(
        <>
          <GatewayConnectingOverlay />
          <BootFailureOverlay />
        </>
      )
    })
    expect($desktopBoot.get().error).toBeNull()
    expect(loadingShown()).toBe(false)
    expect(isRecoveryShown()).toBe(false)
  })

  it('soft gateway switch keeps the shell — no fullscreen loading screen', async () => {
    setGatewayState('open')

    const { rerender } = render(
      <>
        <GatewayConnectingOverlay />
        <BootFailureOverlay />
      </>
    )

    await act(async () => {
      $gatewaySwitching.set(true)
      $desktopBoot.set({
        ...$desktopBoot.get(),
        running: true,
        visible: true,
        progress: 4,
        error: null
      })
      setGatewayState('closed')
      rerender(
        <>
          <GatewayConnectingOverlay />
          <BootFailureOverlay />
        </>
      )
    })

    expect(loadingShown()).toBe(false)
    expect(isRecoveryShown()).toBe(false)
  })

  it('FIX: confirmed reauth boot.error still surfaces the recovery overlay (not the loading screen)', async () => {
    // Transport blips no longer set boot.error (toast + background retry).
    // Confirmed OAuth reauth still does — and that recovery surface must win
    // over any residual connecting state so Sign-in / Gateway settings stay reachable.
    setGatewayState('error')
    $desktopBoot.set({
      ...$desktopBoot.get(),
      error: 'Your remote gateway session has expired. Sign in again.',
      running: false,
      visible: true
    })

    await act(async () => {
      render(
        <>
          <GatewayConnectingOverlay />
          <BootFailureOverlay />
        </>
      )
    })

    // Escape hatch is reachable; the connecting overlay bows out.
    expect(isRecoveryShown()).toBe(true)
    expect(screen.getByRole('button', { name: en.boot.failure.gatewaySettings })).toBeTruthy()
    expect(loadingShown()).toBe(false)
  })
})

// A pop-out the user opened onto a Cloud machine that is cold-starting stays behind this screen
// until its socket opens, where no toast can show: the screen itself says the machine is waking.
it('says "Waking <name>…" while a machine the window waits on is waking', async () => {
  const { notify, dismissNotification } = await import('@/store/notifications')
  const { cloudMachinesCopy } = await import('@/app/settings/cloud-machines-copy')
  const waking = cloudMachinesCopy('en').waking('Night owl')

  $desktopBoot.set({ ...$desktopBoot.get(), phase: 'renderer.boot', progress: 4, running: true, visible: true })
  setGatewayState('connecting')
  notify({ id: 'cloud-waking:night-owl', kind: 'info', message: waking })

  await act(async () => {
    render(<GatewayConnectingOverlay />)
  })

  expect(loadingShown()).toBe(true)
  expect(screen.getByText(waking)).toBeTruthy()
  dismissNotification('cloud-waking:night-owl')
})

// A Cloud machine as the primary, asleep or cold-starting at app start, is available: the start
// renders the shell at once (its row Connected) instead of covering it while the dial waits.
it('never covers the shell while the app start dials a Cloud primary', async () => {
  const { $connectionsRegistry } = await import('@/store/connection-registry-state')
  $connectionsRegistry.set({
    connections: [{ cloudAccountId: 'a', cloudMachineId: 'm', id: 'night-owl', kind: 'remote', label: 'Night owl' }],
    primary: 'night-owl'
  } as never)
  $desktopBoot.set({ ...$desktopBoot.get(), phase: 'renderer.boot', progress: 4, running: true, visible: true })
  setGatewayState('connecting')

  await act(async () => {
    render(<GatewayConnectingOverlay />)
  })

  expect(loadingShown()).toBe(false)
  $connectionsRegistry.set(null)
})

// The saved rows land a moment after the window renders (the registry IPC), while the app start's
// first dial of an asleep or cold-starting Cloud primary is still out. The screen shown in that first
// moment must leave once the rows name a Cloud primary, without waiting on the dial.
it('leaves when the saved rows name a Cloud primary while its first dial is still out', async () => {
  vi.useFakeTimers()
  const { $connectionsRegistry } = await import('@/store/connection-registry-state')
  $connectionsRegistry.set(null)
  markOnboardingDecided()
  $desktopBoot.set({ ...$desktopBoot.get(), phase: 'renderer.boot', progress: 4, running: true, visible: true })
  setGatewayState('connecting')

  try {
    await act(async () => {
      render(<GatewayConnectingOverlay />)
    })
    expect(loadingShown()).toBe(true)

    await act(async () => {
      $connectionsRegistry.set({
        connections: [
          { cloudAccountId: 'a', cloudMachineId: 'm', id: 'night-owl', kind: 'remote', label: 'Night owl' }
        ],
        primary: 'night-owl'
      } as never)
    })
    // The exit fade.
    for (let step = 0; step < 3; step += 1) {
      await act(async () => vi.advanceTimersByTime(1_000))
    }

    expect(loadingShown()).toBe(false)
    expect($desktopBoot.get().running).toBe(true)
  } finally {
    $connectionsRegistry.set(null)
    vi.useRealTimers()
  }
})

it('lets input through to the app the moment it is ready, and is gone within a quarter second', async () => {
  vi.useFakeTimers()
  markOnboardingDecided()
  $desktopBoot.set({ ...$desktopBoot.get(), phase: 'renderer.boot', progress: 4, running: true, visible: true })
  setGatewayState('connecting')

  try {
    let container!: HTMLElement
    await act(async () => {
      ;({ container } = render(<GatewayConnectingOverlay />))
    })
    expect(container.firstElementChild?.className).not.toContain('pointer-events-none')

    await act(async () => setGatewayState('open'))
    expect(container.firstElementChild?.className).toContain('pointer-events-none')
    expect(container.firstElementChild?.getAttribute('aria-hidden')).toBe('true')
    expect(container.firstElementChild?.hasAttribute('inert')).toBe(true)

    await act(async () => vi.advanceTimersByTime(250))
    expect(container.firstElementChild).toBeNull()
  } finally {
    vi.useRealTimers()
  }
})

describe('a launch by someone who has set Hermes up', () => {
  const bootStep = (phase: string) =>
    act(async () => $desktopBoot.set({ ...$desktopBoot.get(), phase, progress: 50, running: true, visible: true }))

  const launch = async (lastAnswer: 'due' | 'not due', localProfile: null | string = 'default') => {
    vi.stubGlobal('hermesDesktop', { localProfile })
    rememberOnboardingDue(lastAnswer === 'due')
    resetOnboardingDecided()
    setGatewayState('connecting')
    await bootStep('renderer.boot')
    let container!: HTMLElement
    await act(async () => {
      ;({ container } = render(<GatewayConnectingOverlay />))
    })

    return () => container.firstElementChild
  }

  beforeEach(() => vi.useFakeTimers())

  afterEach(() => {
    rememberOnboardingDue(true)
    vi.useRealTimers()
  })

  it('opens the app for a returning user at once, while the gateway is still starting', async () => {
    const cover = await launch('not due')

    for (const phase of ['backend.starting', 'backend.ready', 'renderer.gateway.connect', 'renderer.config']) {
      expect(cover()).toBeNull()
      await bootStep(phase)
    }

    expect(cover()).toBeNull()
  })

  it('goes on behind the loading screen after a start that failed, until it opens', async () => {
    await launch('not due')
    await act(async () => $desktopBoot.set({ ...$desktopBoot.get(), error: 'no gateway', running: false }))
    await act(async () => $desktopBoot.set({ ...$desktopBoot.get(), error: null, running: true }))
    expect(loadingShown()).toBe(true)

    // The due check has not answered, and a returning user does not wait for it.
    await act(async () => setGatewayState('open'))
    await act(async () => vi.advanceTimersByTime(250))
    expect(loadingShown()).toBe(false)
  })

  it('holds the app for the due check when onboarding was due, or never answered', async () => {
    await launch('due')
    expect(loadingShown()).toBe(true)

    await bootStep('backend.ready')
    await act(async () => setGatewayState('open'))
    await act(async () => vi.advanceTimersByTime(5_000))
    expect(loadingShown()).toBe(true)

    await act(async () => markOnboardingDecided())
    await act(async () => vi.advanceTimersByTime(250))
    expect(loadingShown()).toBe(false)
  })

  it('still shows the connecting overlay for a remote launch even after local onboarding was not due', async () => {
    await launch('not due', null)
    expect(loadingShown()).toBe(true)
  })
})

describe('first-run starting screen', () => {
  afterEach(() => {
    $introView.set('off')
    vi.useRealTimers()
  })

  it('comes back over a booted app while Run onboarding again opens its chat, then leaves', async () => {
    vi.useFakeTimers()
    setGatewayState('open')
    markOnboardingDecided()

    await act(async () => {
      render(<GatewayConnectingOverlay />)
    })
    expect(loadingShown()).toBe(false)

    await act(async () => $introView.set('starting'))
    expect(loadingShown()).toBe(true)

    await act(async () => $introView.set('intro'))

    // The exit fade.
    for (let step = 0; step < 3; step += 1) {
      await act(async () => vi.advanceTimersByTime(1_000))
    }

    expect(loadingShown()).toBe(false)
  })
})

describe('loading copy by host', () => {
  const showLoadingScreen = async () => {
    $desktopBoot.set({ ...$desktopBoot.get(), phase: 'renderer.boot', progress: 4, running: true, visible: true })
    setGatewayState('connecting')

    await act(async () => {
      render(<GatewayConnectingOverlay />)
    })
  }

  it('names the Desktop app on native Desktop', async () => {
    await showLoadingScreen()

    expect(screen.getByText(DESKTOP_HEADLINE)).toBeTruthy()
    expect(screen.getByText(SUBTITLE)).toBeTruthy()
    expect(screen.queryByText(WEBAPP_HEADLINE)).toBeNull()
  })

  it('names the Webapp in a browser tab', async () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'

    await showLoadingScreen()

    expect(screen.getByText(WEBAPP_HEADLINE)).toBeTruthy()
    expect(screen.getByText(SUBTITLE)).toBeTruthy()
    expect(screen.queryByText(DESKTOP_HEADLINE)).toBeNull()
  })
})

// jsdom reports no reduced-motion preference; the overlay reads it through `prefersReducedMotion`.
function stubReducedMotion(on: boolean) {
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: on && query.includes('prefers-reduced-motion'),
    media: query,
    onchange: null,
    addEventListener: () => {},
    removeEventListener: () => {},
    addListener: () => {},
    removeListener: () => {},
    dispatchEvent: () => false
  }))
}

// Under reduced motion the exit choreography is skipped outright — no dissolve, no fade — so the
// screen leaves the instant the gateway opens, with no frame or timer to wait on.
describe('reduced motion', () => {
  it('unmounts the loading screen the moment the gateway opens', async () => {
    stubReducedMotion(true)
    markOnboardingDecided()
    $desktopBoot.set({ ...$desktopBoot.get(), phase: 'renderer.boot', progress: 4, running: true, visible: true })
    setGatewayState('connecting')

    await act(async () => {
      render(<GatewayConnectingOverlay />)
    })
    expect(loadingShown()).toBe(true)

    await act(async () => {
      setGatewayState('open')
    })

    expect(loadingShown()).toBe(false)
  })
})

describe('returning remote shell-first launch', () => {
  it('stays hidden while a verified returning remote connects, then returns on first retry and stays gone on open', async () => {
    const { $remoteLaunchActive, _resetRemoteLaunchForTests } = await import('@/store/remote-launch')
    $remoteLaunchActive.set(true)
    $desktopBoot.set({ ...$desktopBoot.get(), phase: 'renderer.boot', progress: 10, running: true, visible: true })
    setGatewayState('connecting')

    try {
      await act(async () => {
        render(<GatewayConnectingOverlay />)
      })
      expect(loadingShown()).toBe(false)

      // Entering retry drops shell-first so an unreachable remote never keeps a stale list looking live.
      await act(async () => {
        $desktopBoot.set({ ...$desktopBoot.get(), phase: 'renderer.boot.retry', progress: 10, running: true })
      })
      expect(loadingShown()).toBe(true)

      await act(async () => {
        stubReducedMotion(true)
        $remoteLaunchActive.set(false)
        setGatewayState('open')
        $desktopBoot.set({ ...$desktopBoot.get(), phase: 'renderer.ready', progress: 100, running: false })
      })
      expect(loadingShown()).toBe(false)
    } finally {
      _resetRemoteLaunchForTests()
    }
  })

  it('never flashes the overlay when a returning remote connects cleanly before onboardingDecided flips', async () => {
    const { $remoteLaunchActive, _resetRemoteLaunchForTests } = await import('@/store/remote-launch')
    resetOnboardingDecided()
    $remoteLaunchActive.set(true)
    $desktopBoot.set({ ...$desktopBoot.get(), phase: 'renderer.boot', progress: 10, running: true, visible: true })
    setGatewayState('connecting')

    try {
      await act(async () => {
        render(<GatewayConnectingOverlay />)
      })
      expect(loadingShown()).toBe(false)

      await act(async () => {
        setGatewayState('open')
        $remoteLaunchActive.set(false)
      })
      expect(loadingShown()).toBe(false)
    } finally {
      _resetRemoteLaunchForTests()
      markOnboardingDecided()
    }
  })
})
