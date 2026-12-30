// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

const mocks = vi.hoisted(() => {
  const makeAtom = <T>(initial: T) => {
    let value = initial
    const listeners = new Set<(value: T) => void>()

    return {
      get: () => value,
      listen(listener: (value: T) => void) {
        listeners.add(listener)

        return () => listeners.delete(listener)
      },
      set(next: T) {
        value = next

        for (const listener of listeners) {
          listener(value)
        }
      },
      subscribe(listener: (value: T) => void) {
        listener(value)

        return this.listen(listener)
      }
    }
  }

  return {
    activeProfile: makeAtom('default'),
    apiScope: makeAtom<{ connectionId: null | string; profile: null | string }>({ connectionId: null, profile: null }),
    gatewayState: makeAtom<'closed' | 'open'>('closed'),
    getHermesConfigRecord: vi.fn(),
    notify: vi.fn(),
    mcpStatus: vi.fn(),
    setMcpServerEnabled: vi.fn().mockResolvedValue({ ok: true })
  }
})

vi.mock('@/hermes', () => ({
  getHermesConfigRecord: mocks.getHermesConfigRecord,
  setMcpServerEnabled: mocks.setMcpServerEnabled
}))

vi.mock('@/api/client', () => ({
  $apiRequestScope: mocks.apiScope
}))

vi.mock('@/store/gateway', () => ({
  requestGatewayForAgent: (connectionId: null | string, profile: string, method: string) =>
    method === 'mcp.servers.status'
      ? mocks.mcpStatus(connectionId, profile)
      : Promise.reject(new Error(`unexpected ${method}`))
}))

vi.mock('@/i18n', () => ({
  translateNow: (key: string) => key
}))

vi.mock('@/store/notifications', () => ({
  notify: mocks.notify,
  notifyError: vi.fn()
}))

vi.mock('@/store/profile', () => ({
  $activeGatewayProfile: mocks.activeProfile,
  normalizeProfileKey: (name: string | null | undefined) => (name ?? '').trim() || 'default'
}))

vi.mock('@/store/session', () => ({
  $gatewayState: mocks.gatewayState
}))

const { refreshMcpHealth, shouldNotify, startMcpHealthChecker, stopMcpHealthChecker, syncMcpServerConfigLogos } =
  await import('./mcp-health')
const { clearAllMcpServerLogos, getMcpServerLogosForOwner } = await import('./mcp-server-logos')

type Status = 'error' | 'needs-auth' | 'offline' | 'ok'

const flush = () => new Promise(resolve => setTimeout(resolve, 0))

const statusOf = (...rows: [name: string, status: string, needsAuth?: boolean][]) => ({
  checked_at: 0,
  servers: rows.map(([name, status, needsAuth]) => ({
    connected: status === 'connected',
    disabled: false,
    name,
    needs_auth: needsAuth ?? false,
    source: 'config',
    status,
    tools: 0,
    transport: 'http'
  }))
})

type StatusRow = {
  name: string
  status: string
  source?: 'config' | 'plugin'
  icon_url?: string
  icon_url_dark?: string
  needs_auth?: boolean
  tools?: number
}

const rowOf = ({ name, status, ...rest }: StatusRow) => ({
  connected: status === 'connected',
  disabled: status === 'disabled',
  needs_auth: false,
  source: 'config' as const,
  status,
  tools: 0,
  transport: 'http',
  name,
  ...rest
})

const rowsOf = (...rows: ReturnType<typeof rowOf>[]) => ({ checked_at: 0, servers: rows })

afterEach(() => {
  stopMcpHealthChecker()
  mocks.gatewayState.set('closed')
  mocks.activeProfile.set('default')
  mocks.apiScope.set({ connectionId: null, profile: null })
  mocks.getHermesConfigRecord.mockReset()
  mocks.notify.mockReset()
  mocks.mcpStatus.mockReset()
  mocks.setMcpServerEnabled.mockClear()
})

type McpHealthModule = Awaited<ReturnType<typeof importMcpHealth>>
const importMcpHealth = () => import('./mcp-health')

describe('shouldNotify', () => {
  const DAY = 24 * 60 * 60 * 1000
  const now = 1_000_000

  // With an active snooze, a fresh session and unchanged bad state stay quiet;
  // later status transitions still notify. Ok never nudges.
  it.each<[previous: Status | null, next: Status, notify: boolean]>([
    [null, 'ok', false],
    [null, 'needs-auth', false],
    ['ok', 'needs-auth', true],
    ['error', 'error', false],
    ['needs-auth', 'error', true],
    ['needs-auth', 'ok', false],
    ['ok', 'offline', false]
  ])('snoozed: previous=%s next=%s → notify=%s', (previous, next, expected) => {
    expect(shouldNotify(previous, next, now + DAY, now)).toBe(expected)
  })

  it('notifies a newly discovered bad server when no snooze has been persisted', () => {
    expect(shouldNotify(null, 'needs-auth', 0, now)).toBe(true)
    expect(shouldNotify(null, 'error', 0, now)).toBe(true)
  })

  it('re-nudges a server that stays broken once the daily snooze lapses, never for ok', () => {
    expect(shouldNotify('needs-auth', 'needs-auth', now - 1, now)).toBe(true)
    expect(shouldNotify('error', 'error', now, now)).toBe(true)
    expect(shouldNotify('ok', 'ok', now - DAY, now)).toBe(false)
    expect(shouldNotify('needs-auth', 'ok', 0, now)).toBe(false)
  })
})

it('shows the toast with Sign in + Disable, then stays quiet for a day and re-nudges after it', async () => {
  const servers = { mcp_servers: { linear: { url: 'https://mcp.linear.app/mcp', auth: 'oauth' } } }
  mocks.getHermesConfigRecord.mockResolvedValue(servers)
  mocks.mcpStatus.mockResolvedValue(statusOf(['linear', 'failed', true]))
  window.localStorage.clear()

  let clock = 1_700_000_000_000
  const nowSpy = vi.spyOn(Date, 'now').mockImplementation(() => clock)

  try {
    startMcpHealthChecker()
    mocks.gatewayState.set('open')
    await flush()
    await flush()
    expect(mocks.notify).toHaveBeenCalledTimes(1)
    const toast = mocks.notify.mock.calls[0][0]

    // Same day, still broken: a reconnect sweep must not re-pop.
    clock += 60 * 60 * 1000
    mocks.gatewayState.set('closed')
    mocks.gatewayState.set('open')
    await flush()
    await flush()
    expect(mocks.notify).toHaveBeenCalledTimes(1)

    // Next day, still broken: one more nudge.
    clock += 24 * 60 * 60 * 1000
    mocks.gatewayState.set('closed')
    mocks.gatewayState.set('open')
    await flush()
    await flush()
    expect(mocks.notify).toHaveBeenCalledTimes(2)

    // Disable from the toast flips enabled:false on the backend.
    toast.secondaryAction.onClick()
    await flush()
    expect(mocks.setMcpServerEnabled).toHaveBeenCalledWith('linear', false)
  } finally {
    nowSpy.mockRestore()
  }
})

it('honors a persisted snooze in a fresh module session, then re-notifies after it expires', async () => {
  const servers = { mcp_servers: { linear: { url: 'https://mcp.linear.app/mcp', auth: 'oauth' } } }
  const key = 'hermes:mcp-health-snooze-until:default::linear'
  let clock = 1_700_000_000_000
  const until = clock + 24 * 60 * 60 * 1000
  const nowSpy = vi.spyOn(Date, 'now').mockImplementation(() => clock)
  let freshSession: McpHealthModule | undefined

  try {
    window.localStorage.setItem(key, String(until))
    mocks.getHermesConfigRecord.mockResolvedValue(servers)
    mocks.mcpStatus.mockResolvedValue(statusOf(['linear', 'failed', true]))

    // A fresh import drops in-memory transition state, as a renderer restart does.
    vi.resetModules()
    freshSession = await importMcpHealth()
    freshSession.startMcpHealthChecker()
    mocks.gatewayState.set('open')
    await flush()
    await flush()
    expect(mocks.notify).not.toHaveBeenCalled()

    clock = until + 1
    mocks.gatewayState.set('closed')
    mocks.gatewayState.set('open')
    await flush()
    await flush()
    expect(mocks.notify).toHaveBeenCalledTimes(1)
  } finally {
    freshSession?.stopMcpHealthChecker()
    nowSpy.mockRestore()
  }
})

it('coalesces reconnects during a sweep into one fresh follow-up sweep', async () => {
  let releaseFirst!: (config: Record<string, unknown>) => void

  const first = new Promise<Record<string, unknown>>(resolve => {
    releaseFirst = resolve
  })

  mocks.getHermesConfigRecord.mockReturnValueOnce(first).mockResolvedValue({ mcp_servers: {} })

  startMcpHealthChecker()
  mocks.gatewayState.set('open')
  await flush()
  expect(mocks.getHermesConfigRecord).toHaveBeenCalledTimes(1)

  for (let index = 0; index < 12; index += 1) {
    mocks.gatewayState.set('closed')
    mocks.gatewayState.set('open')
  }

  await flush()
  expect(mocks.getHermesConfigRecord).toHaveBeenCalledTimes(1)

  releaseFirst({ mcp_servers: {} })
  await flush()
  await flush()
  expect(mocks.getHermesConfigRecord).toHaveBeenCalledTimes(2)
})

it('runs one follow-up when the active sweep fails through the handled config-error path', async () => {
  let rejectFirst!: (err: Error) => void

  const first = new Promise<Record<string, unknown>>((_resolve, reject) => {
    rejectFirst = reject
  })

  mocks.getHermesConfigRecord.mockReturnValueOnce(first).mockResolvedValue({ mcp_servers: {} })

  startMcpHealthChecker()
  mocks.gatewayState.set('open')

  for (let index = 0; index < 12; index += 1) {
    mocks.gatewayState.set('closed')
    mocks.gatewayState.set('open')
  }

  await flush()
  expect(mocks.getHermesConfigRecord).toHaveBeenCalledTimes(1)

  rejectFirst(new Error('backend restarting'))
  await flush()
  await flush()
  expect(mocks.getHermesConfigRecord).toHaveBeenCalledTimes(2)
})

it('never nags about a local server that is not running, but does about a failing remote one', async () => {
  mocks.getHermesConfigRecord.mockResolvedValue({
    mcp_servers: {
      'unreal-engine': { url: 'http://127.0.0.1:8000/mcp' },
      blender: { command: 'uvx', args: ['blender-mcp'] },
      remote: { url: 'https://mcp.example.com/mcp' }
    }
  })
  mocks.mcpStatus.mockResolvedValue(statusOf(['unreal-engine', 'failed'], ['blender', 'failed'], ['remote', 'failed']))
  window.localStorage.clear()

  startMcpHealthChecker()
  mocks.gatewayState.set('open')
  await flush()
  await flush()

  expect(mocks.notify).toHaveBeenCalledTimes(1)
  expect(mocks.notify.mock.calls[0][0].id).toBe('mcp-health-default::remote')
})

it('reads config and runtime status from the same connection as the active window', async () => {
  mocks.apiScope.set({ connectionId: 'remote-1', profile: 'default' })
  mocks.getHermesConfigRecord.mockResolvedValue({ mcp_servers: { remote: { url: 'https://mcp.example.com/mcp' } } })
  mocks.mcpStatus.mockResolvedValue(statusOf(['remote', 'failed']))
  window.localStorage.clear()

  startMcpHealthChecker()
  mocks.gatewayState.set('open')
  await flush()
  await flush()

  expect(mocks.getHermesConfigRecord).toHaveBeenCalledWith({ connectionId: 'remote-1', profile: 'default' })
  expect(mocks.mcpStatus).toHaveBeenCalledWith('remote-1', 'default')
  expect(mocks.notify.mock.calls[0][0].id).toBe('mcp-health-remote-1::default::remote')
})

it('publishes sanitized config logos per owner even when mcp.servers.status fails and updates on config sync', async () => {
  clearAllMcpServerLogos()
  mocks.apiScope.set({ connectionId: 'remote-2', profile: 'work' })
  mocks.activeProfile.set('work')
  mocks.getHermesConfigRecord.mockResolvedValue({
    mcp_servers: {
      'edge-prod': { url: 'https://mcp.cloudflare.com/mcp' }
    }
  })
  mocks.mcpStatus.mockRejectedValueOnce(new Error('status rpc unsupported'))

  startMcpHealthChecker()
  mocks.gatewayState.set('open')
  await flush()
  await flush()

  expect(getMcpServerLogosForOwner('remote-2::work')).toEqual({
    edge_prod: { url: 'https://mcp.cloudflare.com/mcp' }
  })
  expect(getMcpServerLogosForOwner('default')).toEqual({})

  syncMcpServerConfigLogos(
    { 'edge-prod': { url: 'https://mcp.example.org/mcp' } },
    { connectionId: 'remote-2', profile: 'work' }
  )
  expect(getMcpServerLogosForOwner('remote-2::work')).toEqual({
    edge_prod: { url: 'https://mcp.example.org/mcp' }
  })
})

it('keeps daily snooze intact across boot discovery retries and schedules retries for plugin-only servers', async () => {
  vi.useFakeTimers()
  try {
    clearAllMcpServerLogos()
    mocks.apiScope.set({ connectionId: null, profile: null })
    mocks.activeProfile.set('default')
    window.localStorage.clear()
    // Pre-existing daily snooze for the broken native server.
    window.localStorage.setItem(
      'hermes:mcp-health-snooze-until:default::broken',
      String(Date.now() + 24 * 60 * 60 * 1000)
    )

    mocks.getHermesConfigRecord.mockResolvedValue({
      mcp_servers: {
        broken: { url: 'https://broken.example/mcp' }
      }
    })
    mocks.mcpStatus
      .mockResolvedValueOnce({
        checked_at: 0,
        servers: [
          {
            connected: false,
            disabled: false,
            name: 'broken',
            needs_auth: false,
            source: 'config',
            status: 'connecting',
            tools: 0,
            transport: 'http'
          },
          {
            connected: false,
            disabled: false,
            name: 'edge-plugin',
            needs_auth: false,
            source: 'plugin',
            status: 'connecting',
            tools: 0,
            transport: 'http'
          }
        ]
      })
      .mockResolvedValueOnce({
        checked_at: 0,
        servers: [
          {
            connected: false,
            disabled: false,
            name: 'broken',
            needs_auth: false,
            source: 'config',
            status: 'failed',
            tools: 0,
            transport: 'http'
          },
          {
            connected: true,
            disabled: false,
            icon_url: 'data:image/png;base64,iVBOR',
            name: 'edge-plugin',
            needs_auth: false,
            source: 'plugin',
            status: 'connected',
            tools: 1,
            transport: 'http'
          }
        ]
      })

    startMcpHealthChecker()
    mocks.gatewayState.set('open')
    await vi.advanceTimersByTimeAsync(0)
    expect(mocks.notify).not.toHaveBeenCalled()

    // 3s settle retry picks up the failed native server (still snoozed) and the plugin icon (normalized key).
    await vi.advanceTimersByTimeAsync(3_100)
    expect(mocks.notify).not.toHaveBeenCalled()
    expect(getMcpServerLogosForOwner('default')).toEqual({
      broken: { url: 'https://broken.example/mcp' },
      edge_plugin: { iconUrl: 'data:image/png;base64,iVBOR' }
    })
  } finally {
    vi.useRealTimers()
  }
})

it('preserves cached advertised icons on status failure and reschedules pending discovery on config sync', async () => {
  vi.useFakeTimers()
  try {
    clearAllMcpServerLogos()
    mocks.apiScope.set({ connectionId: null, profile: null })
    mocks.activeProfile.set('default')
    window.localStorage.clear()

    mocks.getHermesConfigRecord.mockResolvedValue({
      mcp_servers: {
        alpha: { url: 'https://alpha.example/mcp' }
      }
    })
    mocks.mcpStatus
      .mockResolvedValueOnce(
        rowsOf(
          rowOf({ icon_url: 'data:image/png;base64,iVBOR', name: 'alpha', status: 'connected', tools: 1 }),
          rowOf({
            icon_url: 'data:image/png;base64,PLUGIN',
            name: 'edge-plugin',
            source: 'plugin',
            status: 'connected',
            tools: 1
          }),
          rowOf({ name: 'booting', source: 'plugin', status: 'connecting' })
        )
      )
      .mockRejectedValue(new Error('status timeout'))

    startMcpHealthChecker()
    mocks.gatewayState.set('open')
    await vi.advanceTimersByTimeAsync(0)
    expect(getMcpServerLogosForOwner('default')).toEqual({
      alpha: { iconUrl: 'data:image/png;base64,iVBOR', url: 'https://alpha.example/mcp' },
      edge_plugin: { iconUrl: 'data:image/png;base64,PLUGIN' }
    })

    // Config save clears the old epoch/settle timer, keeps accepted icons, and re-arms
    // a fresh bounded retry because boot discovery was still pending.
    syncMcpServerConfigLogos({ alpha: { url: 'https://alpha.example/mcp' } })
    expect(getMcpServerLogosForOwner('default')).toEqual({
      alpha: { iconUrl: 'data:image/png;base64,iVBOR', url: 'https://alpha.example/mcp' },
      edge_plugin: { iconUrl: 'data:image/png;base64,PLUGIN' }
    })

    // Every retry times out, but accepted icons survive until the next periodic tick.
    await vi.advanceTimersByTimeAsync(30 * 60_000)
    expect(getMcpServerLogosForOwner('default')).toEqual({
      alpha: { iconUrl: 'data:image/png;base64,iVBOR', url: 'https://alpha.example/mcp' },
      edge_plugin: { iconUrl: 'data:image/png;base64,PLUGIN' }
    })
  } finally {
    vi.useRealTimers()
  }
})

it('drops cached icons for removed, disabled, or renamed native servers on config sync while keeping plugin icons', async () => {
  vi.useFakeTimers()
  try {
    clearAllMcpServerLogos()
    const beta = { command: 'uvx', args: ['beta'] }

    mocks.getHermesConfigRecord.mockResolvedValue({
      mcp_servers: { alpha: { command: 'uvx', args: ['alpha'] }, beta }
    })
    mocks.mcpStatus.mockResolvedValue(
      rowsOf(
        rowOf({ icon_url: 'data:image/png;base64,ALPHA', name: 'alpha', status: 'connected' }),
        rowOf({ icon_url: 'data:image/png;base64,BETA', name: 'beta', status: 'connected' }),
        rowOf({
          icon_url: 'data:image/png;base64,PLUGIN',
          name: 'edge-plugin',
          source: 'plugin',
          status: 'connected'
        })
      )
    )

    startMcpHealthChecker()
    mocks.gatewayState.set('open')
    await vi.advanceTimersByTimeAsync(0)
    expect(getMcpServerLogosForOwner('default')).toEqual({
      alpha: { iconUrl: 'data:image/png;base64,ALPHA' },
      beta: { iconUrl: 'data:image/png;base64,BETA' },
      edge_plugin: { iconUrl: 'data:image/png;base64,PLUGIN' }
    })

    // Removed stdio server (no url): its icon must disappear immediately.
    syncMcpServerConfigLogos({ beta })
    expect(getMcpServerLogosForOwner('default')).toEqual({
      beta: { iconUrl: 'data:image/png;base64,BETA' },
      edge_plugin: { iconUrl: 'data:image/png;base64,PLUGIN' }
    })

    // Disabled native server: icon dropped, plugin icon untouched.
    syncMcpServerConfigLogos({ beta: { ...beta, enabled: false } })
    expect(getMcpServerLogosForOwner('default')).toEqual({
      edge_plugin: { iconUrl: 'data:image/png;base64,PLUGIN' }
    })

    // Rename: the old name's icon must not follow.
    syncMcpServerConfigLogos({ renamed: beta })
    expect(getMcpServerLogosForOwner('default')).toEqual({
      edge_plugin: { iconUrl: 'data:image/png;base64,PLUGIN' }
    })
  } finally {
    vi.useRealTimers()
  }
})

it('never resurrects a normalized-key collision for plugin and native servers on config sync', async () => {
  vi.useFakeTimers()
  try {
    clearAllMcpServerLogos()
    mocks.getHermesConfigRecord.mockResolvedValue({ mcp_servers: { LOCAL: { command: 'uvx' } } })
    mocks.mcpStatus.mockResolvedValue(
      rowsOf(
        rowOf({ icon_url: 'data:image/png;base64,NATIVE', name: 'LOCAL', status: 'connected' }),
        rowOf({
          icon_url: 'data:image/png;base64,PLUGIN',
          name: 'local',
          source: 'plugin',
          status: 'connected'
        })
      )
    )

    startMcpHealthChecker()
    mocks.gatewayState.set('open')
    await vi.advanceTimersByTimeAsync(0)
    expect(getMcpServerLogosForOwner('default')).toEqual({})

    syncMcpServerConfigLogos({ LOCAL: { command: 'uvx' } })
    expect(getMcpServerLogosForOwner('default')).toEqual({})
  } finally {
    vi.useRealTimers()
  }
})

it('preserves accepted icons while a server is pending and clears them once it connects without one', async () => {
  vi.useFakeTimers()
  try {
    clearAllMcpServerLogos()
    const icon = 'data:image/png;base64,ACCEPTED'
    const servers = { mcp_servers: { alpha: { url: 'https://alpha.example/mcp' } } }
    const withIcon = rowsOf(rowOf({ icon_url: icon, name: 'alpha', status: 'connected' }))
    const expected = { alpha: { iconUrl: icon, url: 'https://alpha.example/mcp' } }

    mocks.getHermesConfigRecord.mockResolvedValue(servers)
    mocks.mcpStatus.mockResolvedValue(withIcon)

    startMcpHealthChecker()
    mocks.gatewayState.set('open')
    await vi.advanceTimersByTimeAsync(0)
    expect(getMcpServerLogosForOwner('default')).toEqual(expected)

    for (const status of ['connecting', 'failed', 'lazy']) {
      mocks.mcpStatus.mockResolvedValue(rowsOf(rowOf({ name: 'alpha', status })))
      refreshMcpHealth()
      await vi.advanceTimersByTimeAsync(0)
      expect(getMcpServerLogosForOwner('default')).toEqual(expected)
    }

    // A live row with no advertised icon invalidates the previously accepted one.
    mocks.mcpStatus.mockResolvedValue(rowsOf(rowOf({ name: 'alpha', status: 'connected' })))
    refreshMcpHealth()
    await vi.advanceTimersByTimeAsync(0)
    expect(getMcpServerLogosForOwner('default')).toEqual({ alpha: { url: 'https://alpha.example/mcp' } })

    // A disabled config entry cannot revive it either.
    mocks.mcpStatus.mockResolvedValue(withIcon)
    refreshMcpHealth()
    await vi.advanceTimersByTimeAsync(0)
    mocks.getHermesConfigRecord.mockResolvedValue({
      mcp_servers: { alpha: { url: 'https://alpha.example/mcp', enabled: false } }
    })
    mocks.mcpStatus.mockResolvedValue(rowsOf(rowOf({ name: 'alpha', status: 'disabled' })))
    refreshMcpHealth()
    await vi.advanceTimersByTimeAsync(0)
    expect(getMcpServerLogosForOwner('default')).toEqual({ alpha: { url: 'https://alpha.example/mcp' } })
  } finally {
    vi.useRealTimers()
  }
})

it('settles a server that finishes connecting past 12s without waiting for the 30-minute tick', async () => {
  vi.useFakeTimers()
  try {
    clearAllMcpServerLogos()
    const icon = 'data:image/png;base64,SLOW'

    mocks.getHermesConfigRecord.mockResolvedValue({ mcp_servers: { slow: { url: 'https://slow.example/mcp' } } })
    mocks.mcpStatus.mockResolvedValue(rowsOf(rowOf({ name: 'slow', status: 'connecting' })))

    startMcpHealthChecker()
    mocks.gatewayState.set('open')
    await vi.advanceTimersByTimeAsync(0)
    expect(mocks.notify).not.toHaveBeenCalled()

    // Retries land at 3s and 9s; the next follow-up is at 21s.
    await vi.advanceTimersByTimeAsync(3_000)
    await vi.advanceTimersByTimeAsync(6_000)
    expect(mocks.mcpStatus).toHaveBeenCalledTimes(3)
    expect(getMcpServerLogosForOwner('default')).toEqual({ slow: { url: 'https://slow.example/mcp' } })

    // Still connecting past 12s: the old fixed 4x3s budget had already given up.
    await vi.advanceTimersByTimeAsync(3_500)
    expect(mocks.mcpStatus).toHaveBeenCalledTimes(3)

    mocks.mcpStatus.mockResolvedValue(rowsOf(rowOf({ icon_url: icon, name: 'slow', status: 'connected' })))
    await vi.advanceTimersByTimeAsync(8_500)

    expect(getMcpServerLogosForOwner('default')).toEqual({
      slow: { iconUrl: icon, url: 'https://slow.example/mcp' }
    })
    expect(mocks.notify).not.toHaveBeenCalled()
  } finally {
    vi.useRealTimers()
  }
})

it('starts a fresh bounded settle budget on explicit refresh after the previous one runs out', async () => {
  vi.useFakeTimers()
  try {
    clearAllMcpServerLogos()
    const icon = 'data:image/png;base64,REFRESH'

    mocks.getHermesConfigRecord.mockResolvedValue({ mcp_servers: { slow: { url: 'https://slow.example/mcp' } } })
    mocks.mcpStatus.mockResolvedValue(rowsOf(rowOf({ name: 'slow', status: 'connecting' })))

    startMcpHealthChecker()
    mocks.gatewayState.set('open')
    await vi.advanceTimersByTimeAsync(0)

    // Burn the full 60s backoff budget (3+6+12+18+21), then confirm it stopped.
    for (const delay of [3_000, 6_000, 12_000, 18_000, 21_000]) {
      await vi.advanceTimersByTimeAsync(delay)
    }

    const spent = mocks.mcpStatus.mock.calls.length

    await vi.advanceTimersByTimeAsync(20_000)
    expect(mocks.mcpStatus).toHaveBeenCalledTimes(spent)

    // Refresh runs its immediate sweep (still connecting) and, because the
    // budget was reset, keeps a bounded follow-up alive that the old code lost.
    refreshMcpHealth()
    await vi.advanceTimersByTimeAsync(0)
    expect(mocks.mcpStatus).toHaveBeenCalledTimes(spent + 1)

    mocks.mcpStatus.mockResolvedValue(rowsOf(rowOf({ icon_url: icon, name: 'slow', status: 'connected' })))
    await vi.advanceTimersByTimeAsync(3_000)

    expect(getMcpServerLogosForOwner('default')).toEqual({
      slow: { iconUrl: icon, url: 'https://slow.example/mcp' }
    })
  } finally {
    vi.useRealTimers()
  }
})
