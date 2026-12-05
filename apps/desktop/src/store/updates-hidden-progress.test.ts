import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { deferred } from '@/test/deferred'

const storage = new Map<string, string>()

vi.mock('@/lib/storage', () => ({
  persistBoolean: (key: string, value: boolean) => {
    storage.set(key, String(value))
  },
  persistString: (key: string, value: null | string) => {
    if (value === null) {
      storage.delete(key)
    } else {
      storage.set(key, value)
    }
  },
  // store/session persists its exact owner hints through the JSON helpers.
  readJson: (key: string) => {
    const value = storage.get(key)

    try {
      return value === undefined ? null : JSON.parse(value)
    } catch {
      return null
    }
  },
  writeJson: (key: string, value: unknown) => {
    if (value === null) {
      storage.delete(key)
    } else {
      storage.set(key, JSON.stringify(value))
    }
  },
  storedBoolean: (key: string, fallback: boolean) => {
    const value = storage.get(key)

    return value === undefined ? fallback : value === 'true'
  },
  storedString: (key: string) => storage.get(key) ?? null
}))

// Import-safety stubs: updates.ts pulls these modules in at load time.
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), dismissNotification: vi.fn() }))
vi.mock('@/store/gateway-reconnect', () => ({ reconnectGateway: vi.fn().mockResolvedValue(undefined) }))

// The real connections store drags in the profile/gateway-switch graph.
const { atom: registryAtom } = await import('nanostores')
const $mockConnectionsRegistry = registryAtom<unknown>(null)

vi.mock('@/store/connections', () => ({
  $connectionsRegistry: $mockConnectionsRegistry,
  refreshConnectionsRegistry: () => Promise.resolve($mockConnectionsRegistry.get())
}))

const checkHermesUpdateSpy = vi.fn()
const updateHermesSpy = vi.fn()
const getActionStatusSpy = vi.fn()

vi.mock('@/hermes', () => ({
  checkHermesUpdate: (...args: unknown[]) => checkHermesUpdateSpy(...args),
  updateHermes: (...args: unknown[]) => updateHermesSpy(...args),
  getActionStatus: (...args: unknown[]) => getActionStatusSpy(...args)
}))

const { $apiRequestScope } = await import('@/api/client')

const {
  $backendUpdateApply,
  $updateApply,
  $updateOverlayOpen,
  $updateOverlayTarget,
  applyBackendUpdate,
  applyUpdates
} = await import('./updates')

// A backend update runs while this window stays: the person may hide its progress to keep using
// their chats. What needs them brings it back; what does not leaves it hidden. Split out of
// updates.test.ts, which sits at its file-size cap.
describe('hidden backend update progress', () => {
  const idle = {
    applying: false,
    stage: 'idle' as const,
    message: '',
    percent: null,
    error: null,
    command: null,
    log: []
  }

  beforeEach(() => {
    updateHermesSpy.mockReset()
    getActionStatusSpy.mockReset()
    checkHermesUpdateSpy.mockReset()
    $backendUpdateApply.set(idle)
    $updateApply.set(idle)
    $updateOverlayOpen.set(false)
    $updateOverlayTarget.set('client')
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  async function pressAndHide(): Promise<{ pressed: Promise<unknown> }> {
    updateHermesSpy.mockResolvedValue({ ok: true, name: 'hermes-update', pid: 4, action_id: 'a'.repeat(32) })
    getActionStatusSpy.mockResolvedValue({ exit_code: null, lines: [], name: 'hermes-update', pid: 4, running: true })
    const pressed = applyBackendUpdate()
    await vi.advanceTimersByTimeAsync(1500)
    $updateOverlayOpen.set(false) // hidden to answer a chat's approval while the update drains

    return { pressed }
  }

  it('shows the progress again when the update the person hid fails', async () => {
    const { pressed } = await pressAndHide()
    getActionStatusSpy.mockResolvedValue({ exit_code: 1, lines: [], name: 'hermes-update', pid: 4, running: false })
    await vi.advanceTimersByTimeAsync(1500)
    await pressed

    expect($backendUpdateApply.get().stage).toBe('error')
    expect($updateOverlayTarget.get()).toBe('backend')
    expect($updateOverlayOpen.get()).toBe(true)
  })

  it('leaves the progress hidden when the update the person hid succeeds', async () => {
    const { pressed } = await pressAndHide()
    getActionStatusSpy.mockResolvedValue({ exit_code: 0, lines: [], name: 'hermes-update', pid: 4, running: false })
    await vi.advanceTimersByTimeAsync(1500)
    await pressed

    expect($backendUpdateApply.get().applying).toBe(false)
    expect($updateOverlayOpen.get()).toBe(false)
  })

  it.each([
    [
      'refused',
      () => updateHermesSpy.mockResolvedValue({ ok: false, name: 'hermes-update', message: 'managed' }),
      'manual'
    ],
    ['rejected', () => updateHermesSpy.mockRejectedValue(new Error('offline')), 'error']
  ])('shows a hidden Update press again when its start is %s', async (_label, arrange, stage) => {
    const gate = deferred()
    arrange()
    const outcome = updateHermesSpy.getMockImplementation()
    updateHermesSpy.mockImplementation(async () => {
      await gate.promise

      return outcome?.()
    })

    const pressed = applyBackendUpdate()
    $updateOverlayOpen.set(false) // hidden while the start request is in flight
    gate.resolve()
    await pressed

    expect($backendUpdateApply.get().stage).toBe(stage)
    expect($updateOverlayOpen.get()).toBe(true)
  })

  it("does not replace a running client update's progress with a backend failure, and shows it after", async () => {
    const { pressed } = await pressAndHide()

    const clientApply = deferred<unknown>()

    ;(globalThis as unknown as { window: unknown }).window = {
      hermesDesktop: { updates: { apply: vi.fn(() => clientApply.promise) } }
    }

    try {
      $updateOverlayTarget.set('client')
      $updateOverlayOpen.set(true)
      const client = applyUpdates()

      getActionStatusSpy.mockResolvedValue({ exit_code: 1, lines: [], name: 'hermes-update', pid: 4, running: false })
      await vi.advanceTimersByTimeAsync(1500)
      await pressed

      expect($backendUpdateApply.get().stage).toBe('error')
      expect($updateOverlayTarget.get()).toBe('client')
      expect($updateApply.get().applying).toBe(true)

      clientApply.resolve({ ok: true, backendUpdated: true })
      await client
    } finally {
      delete (globalThis as unknown as { window?: unknown }).window
    }

    expect($updateOverlayTarget.get()).toBe('backend')
    expect($updateOverlayOpen.get()).toBe(true)
  })

  it('a backend failure waits while the client update restarts into the new version', async () => {
    const { pressed } = await pressAndHide()
    $updateApply.set({ ...idle, stage: 'restart' })
    $updateOverlayTarget.set('client')
    $updateOverlayOpen.set(true)

    getActionStatusSpy.mockResolvedValue({ exit_code: 1, lines: [], name: 'hermes-update', pid: 4, running: false })
    await vi.advanceTimersByTimeAsync(1500)
    await pressed

    expect($backendUpdateApply.get().stage).toBe('error')
    expect($updateOverlayTarget.get()).toBe('client')
    expect($updateOverlayOpen.get()).toBe(true)
  })

  it("a hidden backend update that succeeds leaves a running client update's progress open", async () => {
    const { pressed } = await pressAndHide()
    $updateApply.set({ ...idle, applying: true, stage: 'prepare' })
    $updateOverlayTarget.set('client')
    $updateOverlayOpen.set(true)

    getActionStatusSpy.mockResolvedValue({ exit_code: 0, lines: [], name: 'hermes-update', pid: 4, running: false })
    await vi.advanceTimersByTimeAsync(1500)
    await pressed

    expect($updateOverlayTarget.get()).toBe('client')
    expect($updateOverlayOpen.get()).toBe(true)
  })

  it('a hidden backend update that succeeds leaves a client view the person opened to read', async () => {
    const { pressed } = await pressAndHide()
    $updateOverlayTarget.set('client') // reading the app's own "what's new", no client update running
    $updateOverlayOpen.set(true)

    getActionStatusSpy.mockResolvedValue({ exit_code: 0, lines: [], name: 'hermes-update', pid: 4, running: false })
    await vi.advanceTimersByTimeAsync(1500)
    await pressed

    expect($updateOverlayTarget.get()).toBe('client')
    expect($updateOverlayOpen.get()).toBe(true)
  })

  it('a client update that finishes leaves a hidden backend update running', async () => {
    const live = { ...idle, applying: true, stage: 'restart' as const }
    $backendUpdateApply.set(live)
    ;(globalThis as unknown as { window: unknown }).window = {
      hermesDesktop: { updates: { apply: vi.fn().mockResolvedValue({ ok: true, backendUpdated: true }) } }
    }

    try {
      await applyUpdates()
    } finally {
      delete (globalThis as unknown as { window?: unknown }).window
    }

    expect($updateApply.get().stage).toBe('idle')
    expect($backendUpdateApply.get()).toEqual(live)
  })

  // Hiding makes the rest of the window reachable, including a profile on another connection. The
  // poll reads the ambient connection, so following the update there would report that backend's
  // last run (here a finished one) as this update's outcome.
  it('stops following a hidden update when the window moves to another connection', async () => {
    $apiRequestScope.setKey('connectionId', 'conn-a')

    try {
      const { pressed } = await pressAndHide()
      const polls = getActionStatusSpy.mock.calls.length
      $apiRequestScope.setKey('connectionId', 'conn-b')
      getActionStatusSpy.mockResolvedValue({ exit_code: 0, lines: [], name: 'hermes-update', pid: 9, running: false })
      await vi.advanceTimersByTimeAsync(1500)

      expect(await pressed).toMatchObject({ ok: false })
      expect(getActionStatusSpy).toHaveBeenCalledTimes(polls)
      expect($backendUpdateApply.get().stage).toBe('idle')
      expect($updateOverlayOpen.get()).toBe(false)
    } finally {
      $apiRequestScope.setKey('connectionId', null)
    }
  })

  // The same move while a request is in flight: its answer belongs to the backend the window left.
  it.each([
    [
      'refused start',
      'start',
      () => updateHermesSpy.mockResolvedValue({ ok: false, name: 'hermes-update', message: 'managed' })
    ],
    ['thrown start', 'start', () => updateHermesSpy.mockRejectedValue(new Error('offline'))],
    [
      'finished run',
      'poll',
      () =>
        getActionStatusSpy.mockResolvedValue({ exit_code: 0, lines: [], name: 'hermes-update', pid: 4, running: false })
    ],
    [
      'failed run',
      'poll',
      () =>
        getActionStatusSpy.mockResolvedValue({ exit_code: 1, lines: [], name: 'hermes-update', pid: 4, running: false })
    ],
    [
      // An older backend without action ids: the window reads the version check to see the update land.
      'version check',
      'check',
      () => {
        updateHermesSpy.mockResolvedValue({ ok: true, name: 'hermes-update', pid: 4 })
        getActionStatusSpy.mockResolvedValue({
          exit_code: null,
          lines: [],
          name: 'hermes-update',
          pid: 4,
          running: false
        })
        checkHermesUpdateSpy.mockResolvedValue({ behind: 0, current_version: '1.1', update_available: false })
      }
    ]
  ])('drops a %s that answers after the window moved to another connection', async (_l, request, arrange) => {
    $apiRequestScope.setKey('connectionId', 'conn-a')
    updateHermesSpy.mockResolvedValue({ ok: true, name: 'hermes-update', pid: 4, action_id: 'a'.repeat(32) })
    arrange()
    const spy = { check: checkHermesUpdateSpy, poll: getActionStatusSpy, start: updateHermesSpy }[request]!
    const answer = spy.getMockImplementation()
    const gate = deferred()
    spy.mockImplementation(async () => {
      await gate.promise

      return answer?.()
    })

    try {
      const pressed = applyBackendUpdate()
      await vi.advanceTimersByTimeAsync(request === 'start' ? 0 : 1500)
      $updateOverlayOpen.set(false)
      $apiRequestScope.setKey('connectionId', 'conn-b')
      gate.resolve()
      await vi.advanceTimersByTimeAsync(1500)

      expect(await pressed).toMatchObject({ ok: false, error: 'connection-changed' })
      expect($backendUpdateApply.get().stage).toBe('idle')
      expect($updateOverlayOpen.get()).toBe(false)
    } finally {
      $apiRequestScope.setKey('connectionId', null)
    }
  })

  // While the backend restarts, a poll in flight when its return deadline passes ends the loop.
  it('drops a restart poll that answers after the window moved and the deadline passed', async () => {
    $apiRequestScope.setKey('connectionId', 'conn-a')
    updateHermesSpy.mockResolvedValue({ ok: true, name: 'hermes-update', pid: 4, action_id: 'a'.repeat(32) })
    getActionStatusSpy.mockRejectedValue(new Error('503: gateway_not_ready'))

    try {
      // The first poll (1.5 s) starts the 4-minute return deadline (241.5 s).
      const pressed = applyBackendUpdate()
      await vi.advanceTimersByTimeAsync(239_000)
      const gate = deferred()
      getActionStatusSpy.mockImplementation(async () => {
        await gate.promise

        throw new Error('503: gateway_not_ready')
      })
      await vi.advanceTimersByTimeAsync(1500) // the 240 s poll waits
      $updateOverlayOpen.set(false)
      $apiRequestScope.setKey('connectionId', 'conn-b')
      await vi.advanceTimersByTimeAsync(5000)
      gate.resolve()

      expect(await pressed).toMatchObject({ ok: false, error: 'connection-changed' })
      expect($updateOverlayOpen.get()).toBe(false)
    } finally {
      $apiRequestScope.setKey('connectionId', null)
    }
  })

  // The Webapp's case: the drain waits on approvals in every profile the gateway serves, and the
  // update status is the same process's whichever profile asks.
  it('keeps following a hidden update across a profile switch on the same connection', async () => {
    try {
      const { pressed } = await pressAndHide()
      $apiRequestScope.setKey('profile', 'coder')
      getActionStatusSpy.mockResolvedValue({ exit_code: 1, lines: [], name: 'hermes-update', pid: 4, running: false })
      await vi.advanceTimersByTimeAsync(1500)
      await pressed

      expect($backendUpdateApply.get().stage).toBe('error')
      expect($updateOverlayOpen.get()).toBe(true)
    } finally {
      $apiRequestScope.setKey('profile', null)
    }
  })
})
