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
let olderGateway = false
let uploads: (string | undefined)[] = []

const WIRES = { legacy: '', native: '&native_dial=fixture&ticket=one-use' }

beforeEach(async () => {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  vi.stubGlobal('window', globalThis)
  url = `ws://127.0.0.1:${server.address().port}/api/ws?token=t`
  olderGateway = false
  uploads = []
  server.on('connection', (socket: any) => {
    socket.send(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: {} } }))
    socket.on('message', (bytes: Buffer) => {
      const { id, method, params } = JSON.parse(bytes.toString())
      const answer = (body: object) => socket.send(JSON.stringify({ jsonrpc: '2.0', id, ...body }))

      if (method !== 'diagnostics.share_nous') {
        answer({ result: { server_requests: [] } })

        return
      }

      uploads.push(params.profile)
      answer(
        olderGateway && params.profile !== undefined
          ? { error: { code: 4000, message: 'invalid_params', data: { reason: 'invalid_params' } } }
          : { result: { ok: true, view_url: 'https://nas.example/view/u1' } }
      )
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

it('leaves a dedicated remote to its socket: it may know the agent under another name', async () => {
  const dedicated = { mode: 'remote', profile: 'mara', remoteProfile: 'work', source: 'profile' } as const

  expect(await uploadFor({ connectionId: null, profile: 'mara' }, dedicated)).toBe('done')
  expect(uploads).toEqual([undefined])
})

it.each(['native', 'legacy'] as const)(
  'never sends a named agent as nobody to an older gateway (%s wire)',
  async wire => {
    olderGateway = true

    expect(await uploadFor({ connectionId: 'office', profile: 'work' }, globalRemote('work'), WIRES[wire])).toBe(
      'error'
    )
    expect(uploads).toEqual(['work'])
  }
)

it.each(['native', 'legacy'] as const)('still uploads for `default` on an older gateway (%s wire)', async wire => {
  olderGateway = true

  expect(await uploadFor({ connectionId: null, profile: 'default' }, globalRemote('default'), WIRES[wire])).toBe('done')
  expect(uploads).toEqual(['default', undefined])
})

it.each(['native', 'legacy'] as const)(
  'still uploads for `default` on an older gateway whose window profile is another (%s wire)',
  async wire => {
    olderGateway = true
    vi.stubGlobal('hermesDesktop', { getConnection: async (profile: string) => globalRemote(profile) })

    expect(await uploadFor({ connectionId: null, profile: 'default' }, globalRemote('work'), WIRES[wire])).toBe('done')
    expect(uploads).toEqual(['default', undefined])
  }
)

it.each([
  [false, 'done'],
  [true, 'error']
])('names the agent of another saved shared gateway (older: %s)', async (older, phase) => {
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
  expect(uploads).toEqual(['research'])
})
