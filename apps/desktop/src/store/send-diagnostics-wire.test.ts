// @vitest-environment node
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { HermesGateway } from '@/hermes'

import {
  closeSecondaryGateways,
  configureGatewayRegistry,
  setPrimaryGateway,
  setPrimaryGatewayConnection
} from './gateway'
import { primaryDialTarget } from './gateway-registry-state'
import {
  $sendDiagnostics,
  confirmSendDiagnostics,
  dismissSendDiagnostics,
  requestSendDiagnostics,
  type SendDiagnosticsOwner
} from './send-diagnostics'

// Which agent the gateway is told to collect for: the real store, routing, client and socket against a
// loopback gateway that bundles its launch profile's logs whenever a request names nobody.
let server: any
let url = ''
// `strict` refuses an unknown param, as releases with a wire contract do; `lax` (v2026.9.11) ignores it,
// and `ancient` has no capability probe either.
let olderGateway: 'ancient' | 'lax' | 'strict' | null = null
let probeFails = false
let roster = ['default', 'work']
let uploads: (string | undefined)[] = []

const WIRES = { legacy: '', native: '&native_dial=fixture&ticket=one-use' }

beforeEach(async () => {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  vi.stubGlobal('window', globalThis)
  url = `ws://127.0.0.1:${server.address().port}/api/ws?token=t`
  olderGateway = null
  probeFails = false
  roster = ['default', 'work']
  uploads = []
  server.on('connection', (socket: any) => {
    socket.send(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: {} } }))
    socket.on('message', (bytes: Buffer) => {
      const { id, method, params } = JSON.parse(bytes.toString())
      const answer = (body: object) => socket.send(JSON.stringify({ jsonrpc: '2.0', id, ...body }))

      if (method === 'gateway.capabilities' && (probeFails || olderGateway === 'ancient')) {
        answer({ error: probeFails ? { code: 5000, message: 'busy' } : { code: -32601, message: 'unknown method' } })
      } else if (method === 'gateway.capabilities') {
        answer({
          result: { per_session_exclusive_submit: true, ...(olderGateway ? {} : { diagnostics_profile: true }) }
        })
      } else if (method === 'profiles.list') {
        answer({ result: { profiles: roster.map(name => ({ name, path: `/srv/${name}` })) } })
      } else if (method !== 'diagnostics.share_nous') {
        answer({ result: { server_requests: [] } })
      } else if (olderGateway === 'strict' && params.profile !== undefined) {
        answer({ error: { code: 4000, message: 'invalid_params', data: { reason: 'invalid_params' } } })
      } else {
        uploads.push(params.profile)
        answer({ result: { ok: true, view_url: 'https://nas.example/view/u1' } })
      }
    })
  })
})

afterEach(async () => {
  dismissSendDiagnostics()
  closeSecondaryGateways()
  setPrimaryGateway(null)
  setPrimaryGatewayConnection(null)
  vi.unstubAllGlobals()

  for (const socket of server.clients) {
    socket.terminate()
  }

  await new Promise<void>(resolve => server.close(() => resolve()))
})

async function uploadFor(owner: SendDiagnosticsOwner, primary: Partial<HermesConnection>, wire = WIRES.native) {
  const client = new HermesGateway({ dialTarget: primaryDialTarget })
  configureGatewayRegistry({ onEvent: vi.fn() })
  setPrimaryGateway(client, primary.profile)
  setPrimaryGatewayConnection(primary as HermesConnection)

  try {
    await client.connect(url + wire)
    requestSendDiagnostics('crash', { owner })
    await confirmSendDiagnostics()

    return $sendDiagnostics.get()?.phase
  } finally {
    client.close()
  }
}

const globalRemote = (profile: string) =>
  ({ connectionId: 'office', mode: 'remote', profile, sharedPrimary: true }) as const

it.each([
  ['native', null],
  ['native', 'office'],
  ['legacy', null],
  ['legacy', 'office']
] as const)('names the window profile on a shared remote (%s wire, connection %s)', async (wire, connectionId) => {
  expect(await uploadFor({ connectionId, profile: 'work' }, globalRemote('work'), WIRES[wire])).toBe('done')
  expect(uploads).toEqual(['work'])
})

const ownGateway = (over: Partial<HermesConnection> = {}) =>
  ({ mode: 'remote', profile: 'mara', remoteKind: 'url', source: 'profile', ...over }) as const

it.each([
  ['the mapped name', { remoteProfile: 'work' }, ['default', 'work'], 'done', ['work']],
  ['its own name when that machine has it', {}, ['default', 'mara'], 'done', ['mara']],
  ['nobody when that machine has one agent', {}, ['default'], 'done', [undefined]],
  ['nothing when that machine has others only', {}, ['default', 'work'], 'error', []]
] as const)("sends %s to a profile's own gateway", async (_what, over, served, phase, sent) => {
  roster = [...served]

  expect(await uploadFor({ connectionId: null, profile: 'mara' }, ownGateway(over))).toBe(phase)
  expect(uploads).toEqual(sent)
})

it.each([
  ['an SSH host', { remoteKind: 'ssh', remoteProfile: 'work' }],
  ["a plugin's launcher", { launcher: { plugin: 'box' }, remoteProfile: 'work' }]
] as const)('leaves %s to its socket, which runs as the agent', async (_what, over) => {
  expect(await uploadFor({ connectionId: null, profile: 'mara' }, ownGateway(over))).toBe('done')
  expect(uploads).toEqual([undefined])
})

const OLDER = [
  ['native', 'strict'],
  ['native', 'lax'],
  ['legacy', 'strict'],
  ['legacy', 'lax'],
  ['legacy', 'ancient']
] as const

it.each(OLDER)('sends nothing for a named agent to an older gateway (%s wire, %s)', async (wire, older) => {
  olderGateway = older

  expect(await uploadFor({ connectionId: 'office', profile: 'work' }, globalRemote('work'), WIRES[wire])).toBe('error')
  expect(uploads).toEqual([])
})

it.each(OLDER)('still uploads for `default` on an older gateway (%s wire, %s)', async (wire, older) => {
  olderGateway = older

  expect(await uploadFor({ connectionId: null, profile: 'default' }, globalRemote('default'), WIRES[wire])).toBe('done')
  expect(uploads).toEqual([undefined])
})

it.each(OLDER)(
  'still uploads for `default` on an older gateway whose window profile is another (%s wire, %s)',
  async (wire, older) => {
    olderGateway = older
    vi.stubGlobal('hermesDesktop', { getConnection: async (profile: string) => globalRemote(profile) })

    expect(await uploadFor({ connectionId: null, profile: 'default' }, globalRemote('work'), WIRES[wire])).toBe('done')
    expect(uploads).toEqual([undefined])
  }
)

it.each(OLDER)(
  'still uploads for `default` over the socket of another agent of a saved older gateway (%s wire, %s)',
  async (wire, older) => {
    olderGateway = older
    const saved = {
      connectionId: 'office',
      mode: 'remote',
      profile: 'work',
      registryScoped: true,
      sharedRemote: true
    } as const
    vi.stubGlobal('hermesDesktop', { getConnectionFor: async () => ({ ...saved, profile: 'default' }) })

    expect(await uploadFor({ connectionId: 'office', profile: 'default' }, saved, WIRES[wire])).toBe('done')
    expect(uploads).toEqual([undefined])
  }
)

it('sends nothing when the gateway could not say what it supports', async () => {
  probeFails = true

  expect(await uploadFor({ connectionId: null, profile: 'default' }, globalRemote('default'))).toBe('error')
  expect(uploads).toEqual([])
})

it.each([
  [null, 'done', ['research']],
  ['lax', 'error', []],
  ['strict', 'error', []]
] as const)('names the agent of another saved shared gateway (older: %s)', async (older, phase, sent) => {
  olderGateway = older
  vi.stubGlobal('hermesDesktop', {
    getConnection: async (profile: string) => ({ mode: 'local', profile }),
    getConnectionFor: async ({ connectionId, profile }: { connectionId: string; profile: string }) => ({
      connectionId,
      mode: 'remote',
      profile,
      registryScoped: true,
      sharedRemote: true,
      wsUrl: url + WIRES.native
    }),
    getGatewayWsUrlFor: async () => url + WIRES.native
  })

  expect(await uploadFor({ connectionId: 'lab', profile: 'research' }, { mode: 'local', profile: 'default' })).toBe(
    phase
  )
  expect(uploads).toEqual(sent)
})
