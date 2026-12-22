// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import type * as HermesApi from '@/hermes'
import {
  $agentPluginsPendingRestart,
  clearAgentPluginRestartRequired,
  isAgentPluginRestartRequired
} from '@/store/agent-plugin-restart'
import { type GatewayRequest, toggleAgentPlugin } from '@/store/agent-plugins'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { registerGatewayReconnect } from '@/store/gateway-reconnect'

// The REST layer is the only seam these flows own; the confirm dialog and
// notifications stay real. getStatus answers a standalone gateway so
// confirmSharedGatewayRestart() takes the silent no-dialog path.
const getActionStatus = vi.fn()
const restartGateway = vi.fn()
const getStatus = vi.fn(async (): Promise<Record<string, unknown>> => ({}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getActionStatus: (name: string, timeout?: number) => getActionStatus(name, timeout),
  getStatus: () => getStatus(),
  restartGateway: () => restartGateway()
}))

import { runGatewayRestart, watchGatewayRestartOutcome } from './system-actions'

// Mirrors POLL_INTERVAL_MS × POLL_ATTEMPTS in system-actions.ts: the poll
// window the flows own. Driven as one advance so timers AND promise
// microtasks interleave the way the real loop runs.
const POLL_WINDOW_MS = 18 * 1_200

const settlePollWindow = () => vi.advanceTimersByTimeAsync(POLL_WINDOW_MS + 1_000)

beforeEach(() => {
  vi.useFakeTimers()
  restartGateway.mockResolvedValue({ ok: true, pid: 4242, name: 'gateway-restart' })
})

afterEach(() => {
  vi.useRealTimers()
  vi.clearAllMocks()
})

// A backend that is down for the restart itself: polls refuse until `healthy`
// attempts in, then answer — the exact window #123111 reports. The status
// endpoint 404s for an action the (new) registry never saw and errors while
// the backend is down, so a REFUSAL is "no answer", not a terminal verdict.
const backendDownUntil = (healthyAt: number) => {
  let polls = 0

  getActionStatus.mockImplementation(async () => {
    polls += 1

    if (polls < healthyAt) {
      throw new Error('fetch failed')
    }

    return { name: 'gateway-restart', running: true, exit_code: null, pid: 4242, lines: [] }
  })
}

// A permanently dead backend: every poll for the whole window is refused.
const refusedBackend = () => getActionStatus.mockRejectedValue(new Error('fetch failed'))

// A replacement process whose in-memory action registry never saw this action
// id (the registry died with the process the restart replaced).
const freshProcess = () =>
  getActionStatus.mockResolvedValue({ name: 'gateway-restart', running: false, exit_code: null, pid: null, lines: [] })

describe('runGatewayRestart during the restart window (#123111)', () => {
  it('resolves success when the status poll is refused mid-window, then answers', async () => {
    backendDownUntil(4)

    const outcome = runGatewayRestart()

    await settlePollWindow()
    await expect(outcome).resolves.toBe(true)
    expect(getActionStatus).toHaveBeenCalled()
  })

  it('keeps probing past the original poll window when the backend answers late', async () => {
    // A slow drain can outlast the original poll window entirely. The keep-
    // probing loop must still resolve success when the replacement backend
    // starts answering past it; the pre-fix loop gave up at poll 18 and
    // misreported a healthy restart as a failure.
    backendDownUntil(30)

    const outcome = runGatewayRestart()

    await settlePollWindow()
    await expect(outcome).resolves.toBe(true)
  })

  it('resolves success when a fresh process reports the action unknown', async () => {
    freshProcess()

    const outcome = runGatewayRestart()

    await settlePollWindow()
    await expect(outcome).resolves.toBe(true)
  })

  it('fails when the poll window is refused end to end — the restart never confirmed', async () => {
    refusedBackend()

    const outcome = runGatewayRestart()

    await settlePollWindow()
    // Draining the whole budget with zero answered polls must NOT resolve
    // success: the callers' failure banners stay up and the user sees the
    // failure toast instead of a cleared banner over a down gateway.
    await expect(outcome).resolves.toBe(false)
  })

  it('still surfaces a real failure: a recorded non-zero exit', async () => {
    getActionStatus.mockResolvedValue({ name: 'gateway-restart', running: false, exit_code: 1, pid: null, lines: [] })

    const outcome = runGatewayRestart()

    await settlePollWindow()
    await expect(outcome).resolves.toBe(false)
  })

  it('hands reconnection to the gateway reconnect owner after a confirmed restart', async () => {
    backendDownUntil(4)
    const handler = vi.fn()
    const off = registerGatewayReconnect(handler)

    try {
      const outcome = runGatewayRestart()

      await settlePollWindow()
      await expect(outcome).resolves.toBe(true)
      expect(handler).toHaveBeenCalledOnce()
    } finally {
      off()
    }
  })

  it('hands reconnection to the owner even when the recorded exit failed', async () => {
    getActionStatus.mockResolvedValue({ name: 'gateway-restart', running: false, exit_code: 1, pid: null, lines: [] })
    const handler = vi.fn()
    const off = registerGatewayReconnect(handler)

    try {
      const outcome = runGatewayRestart()

      await settlePollWindow()
      await expect(outcome).resolves.toBe(false)
      expect(handler).toHaveBeenCalledOnce()
    } finally {
      off()
    }
  })

  it('clears pending plugin restart state on confirmed restart and keeps it on failure', async () => {
    clearAgentPluginRestartRequired()
    const demoRow = { key: 'demo', name: 'demo', source: 'git', status: 'enabled', version: '1.0.0', description: '' }
    const req = Object.assign(
      vi.fn(async (_method: string, params?: Record<string, unknown>) =>
        params?.action === 'toggle'
          ? { ok: true, restart_required: true, plugin: demoRow }
          : { plugins: [demoRow] }
      ),
      { ownerKey: undefined }
    )
    await toggleAgentPlugin(req as unknown as GatewayRequest, 'demo', true, 'Failed', 'workbot')
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', 'workbot', undefined)).toBe(true)

    getActionStatus.mockResolvedValue({ name: 'gateway-restart', running: false, exit_code: 1, pid: null, lines: [] })
    const failed = runGatewayRestart('workbot')
    await settlePollWindow()
    await expect(failed).resolves.toBe(false)
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', 'workbot', undefined)).toBe(true)

    backendDownUntil(3)
    const succeeded = runGatewayRestart('workbot')
    await settlePollWindow()
    await expect(succeeded).resolves.toBe(true)
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', 'workbot', undefined)).toBe(false)
  })
})

describe('a confirmed restart clears only the plugin restarts its gateway covered', () => {
  const remote = JSON.stringify(['conn-b', 'workbot'])
  const pluginRow = { key: 'demo', name: 'demo', source: 'git', status: 'enabled', version: '1.0.0', description: '' }

  const pluginGateway = (ownerKey?: string) =>
    Object.assign(
      vi.fn(async (_method: string, params?: Record<string, unknown>) =>
        params?.action === 'toggle' ? { ok: true, restart_required: true, plugin: pluginRow } : { plugins: [pluginRow] }
      ),
      { ownerKey }
    ) as unknown as GatewayRequest

  // [active profile (no explicit scope), workbot, research] on this window's connection, then workbot on conn-b.
  const stillPending = () =>
    [
      [null, undefined],
      ['workbot', undefined],
      ['research', undefined],
      ['workbot', remote]
    ].map(([profile, ownerKey]) =>
      isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', profile, ownerKey ?? undefined)
    )

  beforeEach(async () => {
    clearAgentPluginRestartRequired()
    backendDownUntil(2)

    for (const profile of [null, 'workbot', 'research']) {
      await toggleAgentPlugin(pluginGateway(), 'demo', true, 'Failed', profile)
    }

    await toggleAgentPlugin(pluginGateway(remote), 'demo', true, 'Failed', 'workbot')
    expect(stillPending()).toEqual([true, true, true, true])
  })

  afterEach(() => clearAgentPluginRestartRequired())

  it('keeps other profiles on the same connection when one standalone gateway restarts', async () => {
    const outcome = runGatewayRestart('workbot')

    await settlePollWindow()
    await expect(outcome).resolves.toBe(true)
    expect(stillPending()).toEqual([true, false, true, true])
  })

  it('treats an unscoped restart as the active profile on the active connection, not every connection', async () => {
    const outcome = runGatewayRestart()

    await settlePollWindow()
    await expect(outcome).resolves.toBe(true)
    expect(stillPending()).toEqual([false, true, true, true])
  })

  it('resolves an unscoped restart to the profile active when it ran, not the one a toggle saw', async () => {
    setApiRequestProfile('research')

    try {
      const outcome = runGatewayRestart()

      await settlePollWindow()
      await expect(outcome).resolves.toBe(true)
      // The unscoped toggle reached `default` (active then), so research's restart leaves it pending.
      expect(stillPending()).toEqual([true, true, false, true])
    } finally {
      setApiRequestProfile(null)
    }
  })

  // An unscoped restart's status polls follow the active profile (#71352): after a switch they would ask
  // another gateway, whose answer confirms nothing about the restarted one. None is sent, the restart is
  // not reported complete (so no caller clears its warning) and no badge is cleared on it.
  it('clears nothing when the active profile changes while an unscoped restart is polled', async () => {
    const outcome = runGatewayRestart()

    await vi.advanceTimersByTimeAsync(0)
    expect(restartGateway).toHaveBeenCalledOnce()
    setApiRequestProfile('research')

    try {
      await settlePollWindow()
      await expect(outcome).resolves.toBe(false)
      expect(getActionStatus).not.toHaveBeenCalled()
      expect(stillPending()).toEqual([true, true, true, true])
    } finally {
      setApiRequestProfile(null)
    }
  })

  // The poll that answers is the evidence: judge it by the route it was sent on, not the one active when it lands.
  it('clears the restarted profile when its own answer lands after a switch away', async () => {
    getActionStatus.mockImplementationOnce(async () => {
      setApiRequestProfile('research')

      return { name: 'gateway-restart', running: false, exit_code: 0, pid: null, lines: [] }
    })

    try {
      const outcome = runGatewayRestart()

      await settlePollWindow()
      await expect(outcome).resolves.toBe(true)
      expect(stillPending()).toEqual([false, true, true, true])
    } finally {
      setApiRequestProfile(null)
    }
  })

  // Away, no poll is sent; back on the restarted gateway, its own answer completes the restart.
  it('completes on the restarted gateway’s own answer after a switch away and back', async () => {
    getActionStatus.mockResolvedValue({ name: 'gateway-restart', running: false, exit_code: 0, pid: null, lines: [] })

    const outcome = runGatewayRestart()

    await vi.advanceTimersByTimeAsync(0)
    setApiRequestProfile('research')
    await vi.advanceTimersByTimeAsync(1_300)
    expect(getActionStatus).not.toHaveBeenCalled()
    setApiRequestProfile(null)

    await settlePollWindow()
    await expect(outcome).resolves.toBe(true)
    expect(getActionStatus).toHaveBeenCalledOnce()
    expect(stillPending()).toEqual([false, true, true, true])
  })

  it('clears nothing when the active profile changes while a backend-spawned restart is watched', async () => {
    const outcome = watchGatewayRestartOutcome()

    setApiRequestProfile('research')

    try {
      await settlePollWindow()
      await expect(outcome).resolves.toBe(false)
      expect(stillPending()).toEqual([true, true, true, true])
    } finally {
      setApiRequestProfile(null)
    }
  })

  it('clears every profile a shared multiplexer serves, and still nothing on another connection', async () => {
    getStatus.mockResolvedValueOnce({ gateway_shared_with: ['default', 'workbot', 'research'] })

    const outcome = runGatewayRestart('workbot')

    await vi.advanceTimersByTimeAsync(0)
    settleConfirm(true)
    await settlePollWindow()
    await expect(outcome).resolves.toBe(true)
    expect(stillPending()).toEqual([false, false, false, true])
  })

  it('clears only its own profile after a backend-spawned restart', async () => {
    const outcome = watchGatewayRestartOutcome('research')

    await settlePollWindow()
    await expect(outcome).resolves.toBe(true)
    expect(stillPending()).toEqual([true, true, false, true])
  })
})

describe('watchGatewayRestartOutcome (backend-spawned restart)', () => {
  it('resolves true across a refused-then-answered poll window and reconnects', async () => {
    backendDownUntil(4)
    const handler = vi.fn()
    const off = registerGatewayReconnect(handler)

    try {
      const outcome = watchGatewayRestartOutcome()

      await settlePollWindow()
      await expect(outcome).resolves.toBe(true)
      expect(handler).toHaveBeenCalledOnce()
    } finally {
      off()
    }
  })

  it('resolves false when the poll window is refused end to end', async () => {
    refusedBackend()

    const outcome = watchGatewayRestartOutcome()

    await settlePollWindow()
    await expect(outcome).resolves.toBe(false)
  })

  it('resolves false on a recorded non-zero exit', async () => {
    getActionStatus.mockResolvedValue({ name: 'gateway-restart', running: false, exit_code: 1, pid: null, lines: [] })

    const outcome = watchGatewayRestartOutcome()

    await settlePollWindow()
    await expect(outcome).resolves.toBe(false)
  })
})

// A restart picked from a menu or the palette (HADESK-57): every running turn on the machine stops,
// so nothing is sent until the user confirms, even on a standalone gateway.
describe('a user-picked restart asks first', () => {
  it('sends no restart until confirmed, naming the machine, and none at all when cancelled', async () => {
    freshProcess()

    const cancelled = runGatewayRestart(undefined, { confirm: true })

    await vi.advanceTimersByTimeAsync(0)
    expect($confirmRequest.get()?.details?.map(row => row.value)).toEqual(['This device'])
    expect(restartGateway).not.toHaveBeenCalled()
    settleConfirm(false)
    await expect(cancelled).resolves.toBe(false)
    expect(restartGateway).not.toHaveBeenCalled()

    const confirmed = runGatewayRestart(undefined, { confirm: true })

    await vi.advanceTimersByTimeAsync(0)
    expect(restartGateway).not.toHaveBeenCalled()
    settleConfirm(true)
    await settlePollWindow()
    await expect(confirmed).resolves.toBe(true)
    expect(restartGateway).toHaveBeenCalledOnce()
  })

  it('asks once on a shared gateway: the agents dialog stands in for the plain one', async () => {
    freshProcess()
    getStatus.mockResolvedValueOnce({ gateway_shared_with: ['default', 'workbot'] })

    const outcome = runGatewayRestart(undefined, { confirm: true })

    await vi.advanceTimersByTimeAsync(0)
    expect($confirmRequest.get()?.description).toContain('default, workbot')
    settleConfirm(true)
    await vi.advanceTimersByTimeAsync(0)
    expect($confirmRequest.get()).toBeNull()
    await settlePollWindow()
    await expect(outcome).resolves.toBe(true)
    expect(restartGateway).toHaveBeenCalledOnce()
  })

  it('sends nothing when a connection switch lands while the dialog is open', async () => {
    freshProcess()

    const outcome = runGatewayRestart(undefined, { confirm: true })

    await vi.advanceTimersByTimeAsync(0)
    expect($confirmRequest.get()?.details?.map(row => row.value)).toEqual(['This device'])
    setApiRequestConnection('homelab')
    settleConfirm(true)
    await expect(outcome).resolves.toBe(false)
    expect(restartGateway).not.toHaveBeenCalled()
    setApiRequestConnection(null)
  })
})

// One rule (HADESK-57 review): the status read, the dialog, the POST and the polls that complete a
// restart all belong to the gateway captured when it started — connection id, its endpoint, profile.
describe('a restart stays on the gateway it started on', () => {
  const machine = (id: string, url: string) => ({
    authMode: 'token' as const,
    id,
    kind: 'remote' as const,
    label: id === 'one' ? 'One' : 'Two',
    tokenPreview: null,
    tokenSet: true,
    url
  })

  const registryWith = (oneUrl: string) =>
    $connectionsRegistry.set({
      connections: [machine('one', oneUrl), machine('two', 'http://two.lan:9119')],
      primary: 'one',
      secureTokenStorage: true,
      version: 2
    })

  beforeEach(() => {
    registryWith('http://one.lan:9119')
    setApiRequestConnection('one')
  })

  afterEach(() => {
    setApiRequestConnection(null)
    $connectionsRegistry.set(null)
    settleConfirm(false)
  })

  it('asks nothing and sends nothing when the machine changes before its status answers', async () => {
    freshProcess()
    let answerStatus: (status: Record<string, unknown>) => void = () => {}
    getStatus.mockImplementationOnce(() => new Promise(resolve => (answerStatus = resolve)))

    const outcome = runGatewayRestart(undefined, { confirm: true })

    await vi.advanceTimersByTimeAsync(0)
    setApiRequestConnection('two')
    answerStatus({ gateway_shared_with: ['default', 'only-on-one'] })
    await vi.advanceTimersByTimeAsync(0)

    // One's served profiles under Two's name would be a dialog about a machine nobody picked.
    expect($confirmRequest.get()).toBeNull()
    await expect(outcome).resolves.toBe(false)
    expect(restartGateway).not.toHaveBeenCalled()
  })

  it('sends nothing when the entry is pointed at another endpoint while the dialog is open', async () => {
    freshProcess()

    const outcome = runGatewayRestart(undefined, { confirm: true })

    await vi.advanceTimersByTimeAsync(0)
    expect($confirmRequest.get()).not.toBeNull()
    registryWith('http://elsewhere.lan:9119')
    settleConfirm(true)
    await vi.advanceTimersByTimeAsync(0)
    expect(restartGateway).not.toHaveBeenCalled()
    await expect(outcome).resolves.toBe(false)
  })

  it('is not completed by another machine answering after a switch mid-poll', async () => {
    getActionStatus.mockResolvedValue({ name: 'gateway-restart', running: false, exit_code: 0, pid: null, lines: [] })
    const onSharedRestart = vi.fn()
    getStatus.mockResolvedValueOnce({ gateway_shared_with: ['default', 'only-on-one'] })

    const outcome = runGatewayRestart(undefined, { onSharedRestart })

    await vi.advanceTimersByTimeAsync(0)
    settleConfirm(true)
    await vi.advanceTimersByTimeAsync(0)
    expect(restartGateway).toHaveBeenCalledOnce()
    setApiRequestConnection('two')
    await settlePollWindow()

    // Two's healthy answer says nothing about One: One's "restart needed" warning must stay.
    await expect(outcome).resolves.toBe(false)
    expect(getActionStatus).not.toHaveBeenCalled()
    expect(onSharedRestart).not.toHaveBeenCalled()
  })
})
