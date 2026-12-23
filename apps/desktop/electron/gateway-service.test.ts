import { afterEach, expect, test, vi } from 'vitest'

const native = vi.hoisted(() => ({
  ipc: new Map<string, (...args: any[]) => any>(),
  windows: [] as any[],
  ensure: vi.fn()
}))

vi.mock('electron', () => ({
  ipcMain: { handle: (name: string, fn: (...args: any[]) => any) => native.ipc.set(name, fn) },
  BrowserWindow: { getAllWindows: () => native.windows }
}))

vi.mock('./local-gateway', () => ({ runGatewayEnsure: native.ensure }))

import {
  createGatewayService,
  gatewayServiceRunner,
  type GatewayServiceStatus,
  parseGatewayServiceStatus,
  registerGatewayServiceIpc,
  UNSUPPORTED_GATEWAY_SERVICE_STATUS,
  windowTargetsLocalGateway
} from './gateway-service'

const STATUS = ['--profile', 'default', 'gateway', 'service-status', '--json']
const ENABLE = ['--profile', 'default', 'gateway', 'install', '--start-on-login', '--no-start-now']
const DECLINE = ['--profile', 'default', 'gateway', 'install', '--decline']
const DISABLE = ['--profile', 'default', 'gateway', 'uninstall', '--decline', '--keep-running']

const status = (overrides: Partial<GatewayServiceStatus> = {}): GatewayServiceStatus => ({
  available: true,
  backend: 'systemd',
  installed: false,
  enabled: false,
  choice: null,
  managed: false,
  reason: null,
  ...overrides
})

// Exactly what a Hermes CLI without `service-status` prints (exit 2) for `gateway service-status --json`.
const OLDER_CLI_STDERR =
  "usage: hermes gateway [-h] ...\nhermes gateway: 'service-status' is not a `hermes gateway` command.\n"

const ok = (stdout = '') => ({ code: 0, stdout, stderr: '' })

/** A fake CLI: records each argv and answers from the current machine state. */
function fakeCli(initial = status()) {
  let state: GatewayServiceStatus = { ...initial }
  const calls: string[][] = []

  const run = vi.fn(async (args: string[]) => {
    calls.push(args)
    const verb = args.slice(3).join(' ')

    if (verb === 'service-status --json') {
      return ok(`${JSON.stringify(state)}\n`)
    }

    if (verb === 'install --start-on-login --no-start-now') {
      state = { ...state, installed: true, enabled: true, choice: 'install' }
    } else if (verb === 'install --decline' || verb === 'uninstall --decline --keep-running') {
      state = { ...state, installed: false, enabled: false, choice: 'decline' }
    }

    return ok()
  })

  return { calls, run }
}

afterEach(() => {
  native.ipc.clear()
  native.windows = []
  vi.clearAllMocks()
})

test('parses the service-status contract and rejects malformed output', () => {
  expect(parseGatewayServiceStatus(`noise\n${JSON.stringify(status({ choice: 'install' }))}\n`)).toEqual(
    status({ choice: 'install' })
  )
  expect(
    parseGatewayServiceStatus(JSON.stringify({ ...status(), backend: 'bogus', choice: 'maybe', reason: '' }))
  ).toEqual(status({ backend: null, choice: null, reason: null }))
  expect(parseGatewayServiceStatus('')).toBeNull()
  expect(parseGatewayServiceStatus('{not json')).toBeNull()
  expect(parseGatewayServiceStatus('{"available":"yes","installed":false}')).toBeNull()
})

test('get reads status read-only and fails closed for an older CLI or a missing Hermes', async () => {
  const log = vi.fn()
  const cli = fakeCli(status({ choice: 'decline' }))

  await expect(createGatewayService({ run: cli.run, log }).get()).resolves.toEqual(status({ choice: 'decline' }))
  expect(cli.calls).toEqual([STATUS])

  const older = createGatewayService({
    run: async () => ({ code: 2, stdout: '', stderr: OLDER_CLI_STDERR }),
    log
  })

  await expect(older.get()).resolves.toEqual(UNSUPPORTED_GATEWAY_SERVICE_STATUS)

  const missing = createGatewayService({
    run: async () => {
      throw new Error('Hermes is not installed on this computer')
    },
    log
  })

  await expect(missing.get()).resolves.toEqual(UNSUPPORTED_GATEWAY_SERVICE_STATUS)
  expect(log).toHaveBeenCalledWith(expect.stringContaining("'service-status' is not a"))
})

test('the real older-CLI stderr reads as unsupported while other exit-2 errors still throw', async () => {
  const read = (code: number, stderr: string) =>
    createGatewayService({ run: async () => ({ code, stdout: '', stderr }), log: vi.fn() }).get()

  await expect(read(2, OLDER_CLI_STDERR)).resolves.toEqual(UNSUPPORTED_GATEWAY_SERVICE_STATUS)
  await expect(read(1, OLDER_CLI_STDERR)).rejects.toThrow('exit 1')
  await expect(read(2, "hermes: 'gateway' is not a `hermes` command.\n")).rejects.toThrow('exit 2')
  await expect(read(2, 'hermes gateway: error: the following arguments are required: --json\n')).rejects.toThrow(
    'exit 2'
  )
})

test('enabling installs at login without restarting the live gateway and broadcasts the new status', async () => {
  const cli = fakeCli()
  const broadcast = vi.fn()
  const service = createGatewayService({ run: cli.run, log: vi.fn(), broadcast })

  await expect(service.set(true)).resolves.toEqual(status({ installed: true, enabled: true, choice: 'install' }))
  expect(cli.calls).toEqual([ENABLE, STATUS])
  expect(broadcast).toHaveBeenCalledWith(status({ installed: true, enabled: true, choice: 'install' }))
})

test('disabling uninstalls an installed service and only records the decline otherwise', async () => {
  const installed = fakeCli(status({ installed: true, enabled: true, choice: 'install' }))

  await expect(
    createGatewayService({ run: installed.run, log: vi.fn(), broadcast: vi.fn() }).set(false)
  ).resolves.toEqual(status({ choice: 'decline' }))
  expect(installed.calls).toEqual([STATUS, DISABLE, STATUS])

  const fresh = fakeCli()

  await createGatewayService({ run: fresh.run, log: vi.fn(), broadcast: vi.fn() }).decline()
  expect(fresh.calls).toEqual([STATUS, DECLINE, STATUS])
})

test('a failed change rejects with the CLI reason, broadcasts nothing, and does not wedge later calls', async () => {
  const broadcast = vi.fn()
  let fail = true
  let on = false

  const run = vi.fn(async (args: string[]) => {
    if (args.includes('service-status')) {
      return ok(JSON.stringify(status({ installed: on, enabled: on })))
    }

    if (fail) {
      fail = false

      return { code: 1, stdout: '', stderr: 'App execution alias is turned off\n' }
    }

    on = true

    return ok()
  })

  const service = createGatewayService({ run, log: vi.fn(), broadcast })

  await expect(service.set(true)).rejects.toThrow(
    'hermes gateway install failed (exit 1): App execution alias is turned off'
  )
  expect(broadcast).not.toHaveBeenCalled()
  await expect(service.set(true)).resolves.toEqual(status({ installed: true, enabled: true }))
  expect(broadcast).toHaveBeenCalledTimes(1)
})

test('concurrent set calls run one at a time in call order', async () => {
  const order: string[] = []
  let release!: () => void
  const gate = new Promise<void>(resolve => (release = resolve))
  const cli = fakeCli()

  const run = vi.fn(async (args: string[], options: { label: string; timeoutMs: number }) => {
    const verb = args.slice(3, 5).join(' ')
    order.push(`start ${verb}`)

    if (verb === 'install --start-on-login') {
      await gate
    }

    const result = await cli.run(args)
    order.push(`end ${verb}`)

    return result
  })

  const service = createGatewayService({ run, log: vi.fn(), broadcast: vi.fn() })
  const first = service.set(true)
  const second = service.set(false)
  await Promise.resolve()
  release()

  await expect(first).resolves.toMatchObject({ installed: true })
  await expect(second).resolves.toMatchObject({ installed: false, choice: 'decline' })
  expect(order.slice(0, 2)).toEqual(['start install --start-on-login', 'end install --start-on-login'])
  expect(cli.calls).toEqual([ENABLE, STATUS, STATUS, DISABLE, STATUS])
})

test('IPC handlers delegate to the service and coerce the enabled flag to a boolean', async () => {
  const service = {
    get: vi.fn(async () => status()),
    set: vi.fn(async (_enabled: boolean) => status()),
    decline: vi.fn(async () => status())
  }
  registerGatewayServiceIpc(service, () => true)
  const event = { sender: { id: 1 } }

  await native.ipc.get('hermes:gateway-service:get')!(event)
  await native.ipc.get('hermes:gateway-service:set')!(event, 'yes')
  await native.ipc.get('hermes:gateway-service:set')!(event, true)

  expect(service.get).toHaveBeenCalledTimes(1)
  expect(service.set.mock.calls).toEqual([[false], [true]])
})

test('the default broadcast reaches every live window', async () => {
  const send = vi.fn()
  native.windows = [
    { isDestroyed: () => false, webContents: { isDestroyed: () => false, send } },
    { isDestroyed: () => true, webContents: { send } }
  ]

  await createGatewayService({ run: fakeCli().run, log: vi.fn() }).set(true)

  expect(send).toHaveBeenCalledTimes(1)
  expect(send).toHaveBeenCalledWith(
    'hermes:gateway-service:changed',
    status({ installed: true, enabled: true, choice: 'install' })
  )
})

test('the runner resolves the local backend per command and refuses when Hermes is absent', async () => {
  const backend = { command: '/opt/hermes/bin/hermes', args: ['--profile', 'default'], env: {}, shell: false }
  const resolveBackend = vi.fn(async () => backend)
  native.ensure.mockResolvedValue(ok('{}'))

  const run = gatewayServiceRunner({
    resolveBackend,
    cwd: () => '/work',
    home: '/home/u/.hermes',
    parentEnv: () => ({ PATH: '/bin' })
  })

  await expect(run(STATUS, { label: 'status', timeoutMs: 5 })).resolves.toEqual(ok('{}'))
  expect(resolveBackend).toHaveBeenCalledWith(STATUS)
  expect(native.ensure).toHaveBeenCalledWith(
    backend,
    '/work',
    '/home/u/.hermes',
    { PATH: '/bin' },
    { label: 'status', timeoutMs: 5 }
  )

  const absent = gatewayServiceRunner({
    resolveBackend: async () => null,
    cwd: () => '/work',
    home: '/home/u/.hermes',
    parentEnv: () => ({})
  })

  await expect(absent(STATUS, { label: 'status', timeoutMs: 5 })).rejects.toThrow('not installed')
})

test('get() waits for an in-flight set() so a newly mounted screen observes the settled choice', async () => {
  let releaseDecline!: () => void
  const cli = fakeCli()
  const run = async (args: string[]) => {
    if (args.includes('--decline')) {
      await new Promise<void>(resolve => {
        releaseDecline = resolve
      })
    }

    return cli.run(args)
  }

  const service = createGatewayService({ run, log: vi.fn(), broadcast: vi.fn() })
  const declining = service.set(false)
  const reading = service.get()
  await vi.waitFor(() => expect(releaseDecline).toBeTypeOf('function'))
  releaseDecline()

  await expect(declining).resolves.toMatchObject({ installed: false, choice: 'decline' })
  await expect(reading).resolves.toMatchObject({ installed: false, choice: 'decline' })
})

test('parses enabled and falls back to installed when an older CLI omits it', () => {
  expect(parseGatewayServiceStatus(JSON.stringify(status({ installed: true, enabled: false })))).toMatchObject({
    installed: true,
    enabled: false
  })

  const { enabled: _omitted, ...older } = status({ installed: true })

  expect(parseGatewayServiceStatus(JSON.stringify(older))).toMatchObject({ installed: true, enabled: true })
})

test('get throws operational failures so Settings can retry, and keeps the unsupported fallback narrow', async () => {
  const failing = (run: () => Promise<{ code: number; stdout: string; stderr: string }>) =>
    createGatewayService({ run, log: vi.fn() }).get()

  await expect(
    failing(async () => {
      throw new Error('hermes gateway service-status timed out after 20000ms')
    })
  ).rejects.toThrow('timed out')
  await expect(
    failing(async () => {
      throw new Error('spawn EACCES')
    })
  ).rejects.toThrow('spawn EACCES')
  await expect(failing(async () => ({ code: 1, stdout: '', stderr: 'Traceback: boom\n' }))).rejects.toThrow(
    'hermes gateway service-status failed (exit 1): Traceback: boom'
  )
  await expect(failing(async () => ({ code: 2, stdout: '', stderr: 'error: config is unreadable\n' }))).rejects.toThrow(
    'exit 2'
  )
  await expect(failing(async () => ok('{not json'))).rejects.toThrow('unreadable status')
  await expect(
    failing(async () => ({ code: 2, stdout: '', stderr: 'hermes: error: unrecognized arguments: --json' }))
  ).resolves.toEqual(UNSUPPORTED_GATEWAY_SERVICE_STATUS)
})

test('turning startup off keeps the live gateway running, including for an installed but disabled unit', async () => {
  const disabledUnit = fakeCli(status({ installed: true, enabled: false, choice: null }))

  await expect(
    createGatewayService({ run: disabledUnit.run, log: vi.fn(), broadcast: vi.fn() }).set(false)
  ).resolves.toEqual(status({ choice: 'decline' }))
  expect(disabledUnit.calls).toEqual([STATUS, DISABLE, STATUS])
  expect(disabledUnit.calls.flat()).not.toContain('stop')
})

test('a change that exits 0 but leaves login startup unchanged rejects and broadcasts the actual state', async () => {
  const broadcast = vi.fn()
  const stuck = status({ installed: true, enabled: true, choice: 'install' })
  const calls: string[][] = []

  const run = vi.fn(async (args: string[]) => {
    calls.push(args)

    return args.includes('service-status') ? ok(JSON.stringify(stuck)) : ok()
  })

  await expect(createGatewayService({ run, log: vi.fn(), broadcast }).set(false)).rejects.toThrow(
    'Start at login is still on after trying to turn it off'
  )
  expect(calls).toEqual([STATUS, DISABLE, STATUS])
  expect(broadcast).toHaveBeenCalledTimes(1)
  expect(broadcast).toHaveBeenCalledWith(stuck)
})

test('IPC refuses a window that is not on the local gateway before any command runs', async () => {
  const cli = fakeCli()
  const service = createGatewayService({ run: cli.run, log: vi.fn(), broadcast: vi.fn() })
  const isLocalSender = vi.fn((id: number) => id === 1)
  registerGatewayServiceIpc(service, isLocalSender)

  const remote = { sender: { id: 2 } }

  await expect(async () => native.ipc.get('hermes:gateway-service:set')!(remote, true)).rejects.toThrow(
    "not connected to this computer's gateway"
  )
  await expect(async () => native.ipc.get('hermes:gateway-service:get')!(remote)).rejects.toThrow(
    "not connected to this computer's gateway"
  )
  await expect(async () => native.ipc.get('hermes:gateway-service:set')!({}, true)).rejects.toThrow('Refused')
  expect(cli.calls).toEqual([])

  await native.ipc.get('hermes:gateway-service:set')!({ sender: { id: 1 } }, true)
  expect(cli.calls).toEqual([ENABLE, STATUS])
})

test('windowTargetsLocalGateway accepts only the local connection and fails closed', () => {
  const noRemote = () => null

  expect(windowTargetsLocalGateway(null, noRemote)).toBe(true)
  expect(windowTargetsLocalGateway({ connectionId: 'local', profile: 'default', registryScoped: true }, noRemote)).toBe(
    true
  )
  expect(
    windowTargetsLocalGateway({ connectionId: 'ssh-box', profile: 'default', registryScoped: true }, noRemote)
  ).toBe(false)
  expect(windowTargetsLocalGateway({ connectionId: 'cloud', profile: undefined, registryScoped: true }, noRemote)).toBe(
    false
  )
  expect(
    windowTargetsLocalGateway({ connectionId: null, profile: 'work', registryScoped: false }, () => ({
      kind: 'remote'
    }))
  ).toBe(false)
  expect(
    windowTargetsLocalGateway(null, () => {
      throw new Error('unreadable connection.json')
    })
  ).toBe(false)
})
