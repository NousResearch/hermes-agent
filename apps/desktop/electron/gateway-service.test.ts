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
  UNSUPPORTED_GATEWAY_SERVICE_STATUS
} from './gateway-service'

const STATUS = ['--profile', 'default', 'gateway', 'service-status', '--json']
const ENABLE = ['--profile', 'default', 'gateway', 'install', '--start-on-login', '--no-start-now']
const DECLINE = ['--profile', 'default', 'gateway', 'install', '--decline']
const UNINSTALL = ['--profile', 'default', 'gateway', 'uninstall', '--decline']

const status = (overrides: Partial<GatewayServiceStatus> = {}): GatewayServiceStatus => ({
  available: true,
  backend: 'systemd',
  installed: false,
  choice: null,
  managed: false,
  reason: null,
  ...overrides
})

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
      state = { ...state, installed: true, choice: 'install' }
    } else if (verb === 'install --decline' || verb === 'uninstall --decline') {
      state = { ...state, installed: false, choice: 'decline' }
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
  expect(parseGatewayServiceStatus(JSON.stringify({ ...status(), backend: 'bogus', choice: 'maybe', reason: '' }))).toEqual(
    status({ backend: null, choice: null, reason: null })
  )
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
    run: async () => ({ code: 2, stdout: '', stderr: "invalid choice: 'service-status'" }),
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
  expect(log).toHaveBeenCalledWith(expect.stringContaining('invalid choice'))
})

test('enabling installs at login without restarting the live gateway and broadcasts the new status', async () => {
  const cli = fakeCli()
  const broadcast = vi.fn()
  const service = createGatewayService({ run: cli.run, log: vi.fn(), broadcast })

  await expect(service.set(true)).resolves.toEqual(status({ installed: true, choice: 'install' }))
  expect(cli.calls).toEqual([ENABLE, STATUS])
  expect(broadcast).toHaveBeenCalledWith(status({ installed: true, choice: 'install' }))
})

test('disabling uninstalls an installed service and only records the decline otherwise', async () => {
  const installed = fakeCli(status({ installed: true, choice: 'install' }))

  await expect(createGatewayService({ run: installed.run, log: vi.fn(), broadcast: vi.fn() }).set(false)).resolves.toEqual(
    status({ choice: 'decline' })
  )
  expect(installed.calls).toEqual([STATUS, UNINSTALL, STATUS])

  const fresh = fakeCli()

  await createGatewayService({ run: fresh.run, log: vi.fn(), broadcast: vi.fn() }).decline()
  expect(fresh.calls).toEqual([STATUS, DECLINE, STATUS])
})

test('a failed change rejects with the CLI reason, broadcasts nothing, and does not wedge later calls', async () => {
  const broadcast = vi.fn()
  let fail = true

  const run = vi.fn(async (args: string[]) => {
    if (args.includes('service-status')) {
      return ok(JSON.stringify(status()))
    }

    if (fail) {
      fail = false

      return { code: 1, stdout: '', stderr: 'App execution alias is turned off\n' }
    }

    return ok()
  })

  const service = createGatewayService({ run, log: vi.fn(), broadcast })

  await expect(service.set(true)).rejects.toThrow('hermes gateway install failed (exit 1): App execution alias is turned off')
  expect(broadcast).not.toHaveBeenCalled()
  await expect(service.set(true)).resolves.toEqual(status())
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
  expect(cli.calls).toEqual([ENABLE, STATUS, STATUS, UNINSTALL, STATUS])
})

test('IPC handlers delegate to the service and coerce the enabled flag to a boolean', async () => {
  const service = {
    get: vi.fn(async () => status()),
    set: vi.fn(async (_enabled: boolean) => status()),
    decline: vi.fn(async () => status())
  }
  registerGatewayServiceIpc(service)

  await native.ipc.get('hermes:gateway-service:get')!({})
  await native.ipc.get('hermes:gateway-service:set')!({}, 'yes')
  await native.ipc.get('hermes:gateway-service:set')!({}, true)

  expect(service.get).toHaveBeenCalledTimes(1)
  expect(service.set.mock.calls).toEqual([[false], [true]])
})

test('the default broadcast reaches every live window', async () => {
  const send = vi.fn()
  native.windows = [{ isDestroyed: () => false, webContents: { send } }, { isDestroyed: () => true, webContents: { send } }]

  await createGatewayService({ run: fakeCli().run, log: vi.fn() }).set(true)

  expect(send).toHaveBeenCalledTimes(1)
  expect(send).toHaveBeenCalledWith('hermes:gateway-service:changed', status({ installed: true, choice: 'install' }))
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
  expect(native.ensure).toHaveBeenCalledWith(backend, '/work', '/home/u/.hermes', { PATH: '/bin' }, { label: 'status', timeoutMs: 5 })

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
