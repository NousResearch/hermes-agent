import fs from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, test, vi } from 'vitest'

import {
  connectSshGatewayFast,
  createFastAttachStore,
  createSshFastAttach,
  endpointFromIdentify,
  type FastAttachCache,
  fastAttachCacheFrom,
  fastAttachKey,
  trySshFastAttach
} from './ssh-gateway-fast'

const CACHE: FastAttachCache = {
  v: 1,
  profileHome: '/home/me/.hermes',
  controlHome: '/home/me/.hermes',
  apiOrigin: 'http://127.0.0.1:9120',
  hermesHome: '/home/me/.hermes',
  hermesPath: '/home/me/.local/bin/hermes',
  hermesVersion: 'Hermes Agent v0.23.5',
  platform: { os: 'Linux', arch: 'x86_64' },
  savedAt: '2026-12-06T00:00:00.000Z'
}

const IDENTIFY = {
  protocol: 1,
  kind: 'hermes-gateway',
  hermes_home: '/home/me/.hermes',
  profile: 'default',
  supervisor: 'systemd',
  code_sha: 'abc123',
  served_profiles: [
    { profile_id: '/home/me/.hermes', home: '/home/me/.hermes' },
    { profile_id: '/home/me/.hermes/profiles/worker', home: '/home/me/.hermes/profiles/worker' }
  ],
  instance_id: 'gw-1',
  runtime_protocol: 1,
  authority_epoch: 7,
  state: 'ready',
  api_origin: 'http://127.0.0.1:9120',
  capabilities: ['session-authority-v1', 'durable-admission-v1', 'event-replay-v1']
}

const servers: net.Server[] = []

afterEach(async () => {
  await Promise.all(servers.splice(0).map(server => new Promise(resolve => server.close(resolve))))
})

/** A stand-in for the gateway's control socket: one JSON line in, one out, per connection. */
async function controlSocket(answer: (request: any) => any, requests: any[] = []): Promise<number> {
  const server = net.createServer(socket => {
    let buffer = ''
    socket.on('data', chunk => {
      buffer += chunk.toString()

      if (!buffer.includes('\n')) {
        return
      }

      const request = JSON.parse(buffer.split('\n')[0])
      requests.push(request)
      const reply = answer(request)

      if (reply === null) {
        socket.destroy()
      } else {
        socket.end(`${JSON.stringify(reply)}\n`)
      }
    })
  })

  servers.push(server)
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))

  return (server.address() as net.AddressInfo).port
}

function gatewayAnswer(identify: any = IDENTIFY) {
  return (request: any) => {
    if (request.verb === 'identify') {
      return { ok: true, protocol: 1, id: 1, result: identify }
    }

    const { profile_id, instance_id, purpose } = request.params

    return { ok: true, protocol: 1, id: 1, result: { profile_id, instance_id, ticket: `tk-${purpose}-${path.basename(profile_id)}` } }
  }
}

function forwards(controlPort: number, { apiFails, socketFails }: { apiFails?: any; socketFails?: any } = {}) {
  const cancelled: any[] = []

  return {
    cancelled,
    deps: {
      openForward: vi.fn(async () => {
        if (apiFails) {
          throw apiFails
        }

        return 51000
      }),
      openSocketForward: vi.fn(async (_remotePath: string) => {
        if (socketFails) {
          throw socketFails
        }

        return controlPort
      }),
      cancelForward: vi.fn(async (localPort: number) => {
        cancelled.push(['api', localPort])
      }),
      cancelSocketForward: vi.fn(async (localPort: number, remotePath: string) => {
        cancelled.push(['socket', localPort, remotePath])
      })
    }
  }
}

describe('the cache', () => {
  const attached: any = {
    gateway: { endpoint: { profile_id: '/home/me/.hermes', control_home: null, api_origin: 'http://127.0.0.1:9120' } },
    hermesHome: '/home/me/.hermes',
    hermesPath: '/home/me/.local/bin/hermes',
    hermesVersion: 'Hermes Agent v0.23.5'
  }

  test('a full attach to a Linux host yields an entry; a Windows host or an odd path does not', () => {
    expect(fastAttachCacheFrom(attached, { os: 'Linux', arch: 'x86_64' }, CACHE.savedAt)).toEqual(CACHE)
    expect(fastAttachCacheFrom(attached, { os: 'Windows', arch: 'x64' })).toBeNull()
    expect(fastAttachCacheFrom({ ...attached, gateway: { endpoint: { ...attached.gateway.endpoint, profile_id: '/home/me/my hermes' } } }, { os: 'Linux' })).toBeNull()
  })

  test('the key depends on the connection fingerprint and the profile', () => {
    expect(fastAttachKey('fp', '')).not.toBe(fastAttachKey('fp', 'work'))
    expect(fastAttachKey('fp', '')).not.toBe(fastAttachKey('fp2', ''))
    expect(fastAttachKey('fp', '')).toBe(fastAttachKey('fp', ''))
  })

  test('round-trips through its file; malformed or missing reads as nothing', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fast-attach-'))
    const file = path.join(dir, 'sub', 'cache.json')
    const store = createFastAttachStore(file)
    expect(store.read('k')).toBeNull()
    store.write('k', CACHE)
    expect(store.read('k')).toEqual(CACHE)
    store.write('k', null)
    expect(store.read('k')).toBeNull()
    fs.writeFileSync(file, '{not json')
    expect(store.read('k')).toBeNull()
    fs.writeFileSync(file, JSON.stringify({ k: { ...CACHE, v: 99 } }))
    expect(store.read('k')).toBeNull()
    fs.rmSync(dir, { recursive: true, force: true })
  })
})

describe('endpointFromIdentify', () => {
  const reply = (result: any) => ({ ok: true, protocol: 1, id: 1, result })

  test('a ready gateway gives the endpoint shape attach returns (sorted capabilities, own control home)', () => {
    expect(endpointFromIdentify(reply(IDENTIFY), CACHE)).toEqual({
      api_origin: 'http://127.0.0.1:9120',
      authority_epoch: 7,
      capabilities: ['durable-admission-v1', 'event-replay-v1', 'session-authority-v1'],
      code_sha: 'abc123',
      control_home: null,
      instance_id: 'gw-1',
      profile_id: '/home/me/.hermes',
      runtime_protocol: 1,
      supervisor: 'systemd',
      transport: 'ssh'
    })
  })

  test('a served secondary keeps the gateway home as its control home', () => {
    const cache = { ...CACHE, profileHome: '/home/me/.hermes/profiles/worker' }
    expect(endpointFromIdentify(reply(IDENTIFY), cache)?.control_home).toBe('/home/me/.hermes')
  })

  test('anything it does not recognise is null: the full attach runs', () => {
    expect(endpointFromIdentify(reply({ ...IDENTIFY, state: 'starting' }), CACHE)).toBeNull()
    expect(endpointFromIdentify(reply({ ...IDENTIFY, api_origin: 'http://127.0.0.1:9999' }), CACHE)).toBeNull()
    expect(endpointFromIdentify(reply({ ...IDENTIFY, served_profiles: [] }), CACHE)).toBeNull()
    expect(endpointFromIdentify(reply({ ...IDENTIFY, capabilities: ['event-replay-v1'] }), CACHE)).toBeNull()
    expect(endpointFromIdentify(reply({ ...IDENTIFY, kind: 'something-else' }), CACHE)).toBeNull()
    expect(endpointFromIdentify({ ok: false, error: 'PermissionError' }, CACHE)).toBeNull()
  })

  test('a restart\'s after-turn wait is attachable, as on the full path', () => {
    expect(endpointFromIdentify(reply({ ...IDENTIFY, state: 'draining', reason_code: 'restart_wait' }), CACHE)).not.toBeNull()
  })
})

describe('connectSshGatewayFast', () => {
  test('forwards both, identifies, and mints on the control socket with tickets --serve\'s rules', async () => {
    const requests: any[] = []
    const port = await controlSocket(gatewayAnswer(), requests)
    const { deps, cancelled } = forwards(port)
    const result = (await connectSshGatewayFast({ cache: CACHE, ...deps }))!

    expect(deps.openForward).toHaveBeenCalledWith(9120, '127.0.0.1')
    expect(deps.openSocketForward).toHaveBeenCalledWith('/home/me/.hermes/gateway.sock')
    expect(result.gateway.baseUrl).toBe('http://127.0.0.1:51000')
    expect(result.gateway.endpoint.instance_id).toBe('gw-1')
    expect(result.gateway.started).toBe(false)
    expect(result.hermesVersion).toBe('Hermes Agent v0.23.5')

    expect(await result.gateway.tickets.mint('interactive', 'worker')).toBe('tk-interactive-.hermes')
    expect(await result.gateway.tickets.mint('native-http')).toBe('tk-native-http-.hermes')
    expect(await result.gateway.tickets.mint('native-http', 'worker')).toBe('tk-native-http-worker')
    expect(await result.gateway.tickets.mint('native-http', 'default')).toBe('tk-native-http-.hermes')
    expect(requests.slice(1).map(r => [r.verb, r.params.purpose, r.params.profile_id, r.params.scope])).toEqual([
      ['session-ticket', 'interactive', '/home/me/.hermes', 'host'],
      ['session-ticket', 'native-http', '/home/me/.hermes', undefined],
      ['session-ticket', 'native-http', '/home/me/.hermes/profiles/worker', undefined],
      ['session-ticket', 'native-http', '/home/me/.hermes', undefined]
    ])

    // A profile the gateway does not serve is refused by name, without asking the socket.
    const before = requests.length
    await expect(result.gateway.tickets.mint('native-http', 'ghost')).rejects.toMatchObject({ kind: 'gateway-profile-refused', code: 'profile_not_served' })
    await expect(result.gateway.tickets.mint('native-http', '../etc')).rejects.toMatchObject({ kind: 'gateway-profile-refused' })
    expect(requests).toHaveLength(before)

    await result.gateway.detach()
    expect(cancelled).toEqual([['api', 51000], ['socket', port, '/home/me/.hermes/gateway.sock']])
    await expect(result.gateway.tickets.mint('native-http')).rejects.toThrow(/^Gateway ticket channel/)
  })

  test('a grant for another instance or profile is refused, never returned', async () => {
    const port = await controlSocket(request =>
      request.verb === 'identify'
        ? { ok: true, protocol: 1, id: 1, result: IDENTIFY }
        : { ok: true, protocol: 1, id: 1, result: { profile_id: request.params.profile_id, instance_id: 'gw-other', ticket: 'tk' } }
    )

    const result = (await connectSshGatewayFast({ cache: CACHE, ...forwards(port).deps }))!
    await expect(result.gateway.tickets.mint('native-http')).rejects.toMatchObject({ kind: 'gateway-ticket-refused' })
    await result.gateway.detach()
  })

  test('a lost control socket mid-session reads as a stale owner (the redial attaches again)', async () => {
    let up = true
    const port = await controlSocket(request => (request.verb === 'identify' || up ? gatewayAnswer()(request) : null))
    const result = (await connectSshGatewayFast({ cache: CACHE, ...forwards(port).deps }))!
    up = false
    await expect(result.gateway.tickets.mint('native-http')).rejects.toMatchObject({ kind: 'line-channel-closed', message: expect.stringMatching(/^Gateway ticket channel/) })
    await result.gateway.detach()
  })

  test('no gateway behind the socket: null, and both forwards are closed', async () => {
    const port = await controlSocket(() => null)
    const { deps, cancelled } = forwards(port)
    expect(await connectSshGatewayFast({ cache: CACHE, ...deps })).toBeNull()
    expect(cancelled).toEqual([['api', 51000], ['socket', port, '/home/me/.hermes/gateway.sock']])
  })

  test('a gateway that moved its API port: null (the full attach forwards the new one)', async () => {
    const port = await controlSocket(gatewayAnswer({ ...IDENTIFY, api_origin: 'http://127.0.0.1:9121' }))
    const { deps, cancelled } = forwards(port)
    expect(await connectSshGatewayFast({ cache: CACHE, ...deps })).toBeNull()
    expect(cancelled).toHaveLength(2)
  })

  test('a forward that fails for a local reason: null, the other forward closed', async () => {
    const { deps, cancelled } = forwards(1, { socketFails: Object.assign(new Error('bind'), { kind: 'unknown' }) })
    expect(await connectSshGatewayFast({ cache: CACHE, ...deps })).toBeNull()
    expect(cancelled).toEqual([['api', 51000]])
  })

  test('a transport that cannot authenticate or reach the host fails as itself (no second attempt)', async () => {
    const { deps } = forwards(1, { apiFails: Object.assign(new Error('Permission denied'), { kind: 'auth-failed' }) })
    await expect(connectSshGatewayFast({ cache: CACHE, ...deps })).rejects.toMatchObject({ kind: 'auth-failed' })
  })

  test('a superseded boot rethrows after closing what it opened', async () => {
    const port = await controlSocket(gatewayAnswer())
    const { deps, cancelled } = forwards(port)

    const assertCurrent = () => {
      throw Object.assign(new Error('superseded'), { kind: 'superseded' })
    }

    await expect(connectSshGatewayFast({ cache: CACHE, ...deps, assertCurrent })).rejects.toMatchObject({ kind: 'superseded' })
    expect(cancelled).toHaveLength(2)
  })
})

describe('main wiring (createSshFastAttach + trySshFastAttach)', () => {
  function transport({ multiplexed = false } = {}) {
    const calls: string[] = []

    return {
      calls,
      ssh: {
        multiplexed,
        open: vi.fn(async () => void calls.push('open')),
        forward: vi.fn(async (_local: number, remotePort: number | null, remoteHost?: string) => void calls.push(`forward ${remotePort ?? remoteHost}`)),
        cancelForward: vi.fn(async (_local: number, remotePort: number | null, remoteHost?: string) => void calls.push(`cancel ${remotePort ?? remoteHost}`)),
        adoptOpenedByForward: vi.fn(() => void calls.push('adopt'))
      }
    }
  }

  // remote-lifecycle's openForward, with the socket forward landing on the test's control socket.
  const viaPorts = (controlPort: number) => ({
    openForward: async (spec: { forward: (localPort: number) => Promise<unknown> }, remotePort: number) => {
      const localPort = remotePort === 0 ? controlPort : 51000
      await spec.forward(localPort)

      return localPort
    },
    pickLocalPort: async () => 0
  })

  function wiring() {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fast-wiring-'))
    const logs: string[] = []

    return { dir, logs, fast: createSshFastAttach(() => path.join(dir, 'cache.json'), message => logs.push(message)) }
  }

  test('plans nothing when attaching is off; reads, writes and clears the entry when on', () => {
    const { dir, fast } = wiring()
    const attached: any = { gateway: { endpoint: { profile_id: CACHE.profileHome, control_home: null, api_origin: CACHE.apiOrigin } }, hermesHome: CACHE.hermesHome, hermesPath: CACHE.hermesPath, hermesVersion: CACHE.hermesVersion }

    expect(fast.plan(false, 'fp', '')).toEqual({ key: '', cache: null, openDeferred: false })
    const empty = fast.plan(true, 'fp', '')
    expect(empty.cache).toBeNull()
    fast.remember(empty, attached, CACHE.platform)
    expect(fast.plan(true, 'fp', '').cache).toMatchObject({ apiOrigin: CACHE.apiOrigin, hermesPath: CACHE.hermesPath })
    fast.remember(empty, null, CACHE.platform)
    expect(fast.plan(true, 'fp', '').cache).toBeNull()
    fs.rmSync(dir, { recursive: true, force: true })
  })

  test('a cache on a no-mux transport defers open(); no cache or a mux transport opens as usual', async () => {
    const { fast } = wiring()
    const plan = { key: 'k', cache: CACHE, openDeferred: false }
    const noMux = transport()
    expect(await fast.open(noMux.ssh, plan)).toMatchObject({ openDeferred: true })
    expect(noMux.calls).toEqual([])

    const mux = transport({ multiplexed: true })
    expect(await fast.open(mux.ssh, plan)).toMatchObject({ openDeferred: false })
    const cold = transport()
    expect(await fast.open(cold.ssh, { ...plan, cache: null })).toMatchObject({ openDeferred: false })
    expect([mux.calls, cold.calls]).toEqual([['open'], ['open']])
  })

  test('a recognised gateway: both forwards on the one transport, adopted as opened, no open()', async () => {
    const port = await controlSocket(gatewayAnswer())
    const { ssh, calls } = transport()
    const result = await trySshFastAttach(ssh, { key: 'k', cache: CACHE, openDeferred: true }, viaPorts(port))

    expect(result?.gateway.endpoint.instance_id).toBe('gw-1')
    expect(calls.sort()).toEqual(['adopt', 'forward /home/me/.hermes/gateway.sock', 'forward 9120'])
  })

  test('not recognised: both forwards closed, then the deferred open() runs for the full path', async () => {
    const port = await controlSocket(gatewayAnswer({ ...IDENTIFY, state: 'stopped' }))
    const { ssh, calls } = transport()

    expect(await trySshFastAttach(ssh, { key: 'k', cache: CACHE, openDeferred: true }, viaPorts(port))).toBeNull()
    expect(calls.at(-1)).toBe('open')
    expect(calls).toEqual(expect.arrayContaining(['cancel 9120', 'cancel /home/me/.hermes/gateway.sock']))
    expect(await trySshFastAttach(ssh, { key: '', cache: null, openDeferred: false }, viaPorts(port))).toBeNull()
  })
})
