import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { UserDeviceDescriptor } from './gateway-contract.generated.js'
import { JsonRpcGatewayClient } from './json-rpc-gateway'
import type { UserDeviceDeclaration } from './user-device'

class FakeWebSocket extends EventTarget {
  static OPEN = 1
  static instances: FakeWebSocket[] = []

  readyState = 0
  sent: string[] = []

  readonly url: string

  constructor(url: string) {
    super()
    this.url = url
    FakeWebSocket.instances.push(this)
  }

  send(data: string): void {
    this.sent.push(data)
  }

  close(): void {
    this.readyState = 3
    this.dispatchEvent(new CloseEvent('close'))
  }

  open(): void {
    this.readyState = 1
    this.dispatchEvent(new Event('open'))
  }

  serverFrame(obj: unknown): void {
    this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(obj) }))
  }

  requests(): Array<{ id: string; method: string; params: Record<string, unknown> }> {
    return this.sent.map(line => JSON.parse(line))
  }

  answer(request: { id: string }, result: unknown): void {
    this.serverFrame({ id: request.id, jsonrpc: '2.0', result })
  }
}

const DEVICE: UserDeviceDescriptor = {
  arch: 'x64',
  cwd: '/home/me',
  device_id: 'dev-1',
  home: '/home/me',
  hostname: 'box',
  mode: 'ask',
  os: 'linux',
  os_version: 'Ubuntu 26.04',
  shell: '/bin/bash',
  shell_available: true,
  temp_dir: '/tmp',
  username: 'me'
}

/** A client offering a device whenever `device` is set (the Desktop on a remote connection). */
class DeviceClient extends JsonRpcGatewayClient {
  device: UserDeviceDeclaration | null = null

  protected override userDevice(): UserDeviceDeclaration | null {
    return this.device
  }
}

const ready = { jsonrpc: '2.0', method: 'event', params: { payload: { heartbeat: false }, type: 'gateway.ready' } }

async function connected(
  client: DeviceClient,
  deviceBridge: boolean,
  deviceProfiles = false,
  deviceConnections = false,
  allowlist = false,
  hardware = false
) {
  const dial = client.connect('ws://x')
  const socket = FakeWebSocket.instances.at(-1)!

  socket.open()
  await dial
  socket.serverFrame(ready)

  const probe = socket.requests().find(r => r.method === 'client.capabilities' && r.params.server_requests)!

  socket.answer(probe, {
    device_bridge: deviceBridge,
    device_bridge_allowlist: allowlist,
    device_bridge_connections: deviceConnections,
    device_bridge_hardware: hardware,
    device_bridge_profiles: deviceProfiles,
    server_requests: []
  })
  await client.waitForCapabilities()

  return socket
}

const declarationFrames = (socket: FakeWebSocket) =>
  socket.requests().filter(r => r.method === 'client.capabilities' && 'device' in r.params)

const declarations = (socket: FakeWebSocket) => declarationFrames(socket).map(r => r.params.device)

/** The backend's answer to the latest declaration (the channel sends the next one after it). */
const answerLatest = (socket: FakeWebSocket) => socket.answer(declarationFrames(socket).at(-1)!, { server_requests: [] })

describe('user device declaration', () => {
  beforeEach(() => {
    FakeWebSocket.instances = []
  })

  const makeClient = () =>
    new DeviceClient({
      connectTimeoutMs: 1000,
      heartbeatDeadlineMs: 0,
      heartbeatIntervalMs: 0,
      socketFactory: url => new FakeWebSocket(url) as unknown as WebSocket
    })

  it('declares once the backend answers device_bridge, re-declares the new mode, and withdraws with null', async () => {
    const client = makeClient()

    client.device = DEVICE

    const socket = await connected(client, true)

    await vi.waitFor(() => expect(declarations(socket)).toEqual([DEVICE]))
    answerLatest(socket)

    client.device = { ...DEVICE, mode: 'always' }
    client.redeclareDevice()
    await vi.waitFor(() => expect(declarations(socket)).toHaveLength(2))
    answerLatest(socket)

    client.device = null
    client.redeclareDevice()

    await vi.waitFor(() => expect(declarations(socket)).toEqual([DEVICE, { ...DEVICE, mode: 'always' }, null]))
  })

  it('names the agents it is Off for, and its connection, only to a backend that reads each', async () => {
    const perAgent = { ...DEVICE, connection_id: 'spark', off_profiles: ['code-review'] }
    const sockets = []

    for (const reads of [[false, false], [true, false], [true, true]]) {
      const client = makeClient()

      client.device = perAgent
      sockets.push(await connected(client, true, ...reads))
    }

    const [older, profilesOnly, current] = sockets

    await vi.waitFor(() => expect(declarations(older!)).toEqual([DEVICE]))
    await vi.waitFor(() => expect(declarations(profilesOnly!)).toEqual([{ ...DEVICE, off_profiles: ['code-review'] }]))
    await vi.waitFor(() => expect(declarations(current!)).toEqual([perAgent]))
  })

  it('sends the hardware only to a backend that reads it, on an allowlisted declaration too', async () => {
    const hardware = { cores: 32, cpu: 'Ryzen', gpus: ['RTX 4090 (24 GB)'], memory_gb: 254 }
    const listed = { ...DEVICE, connection_id: 'spark', on_profiles: ['coder'] }

    for (const plain of [DEVICE, listed]) {
      for (const reads of [false, true]) {
        const client = makeClient()

        client.device = { ...plain, hardware }
        const socket = await connected(client, true, true, true, true, reads)

        await vi.waitFor(() => expect(declarations(socket)).toEqual([reads ? { ...plain, hardware } : plain]))
      }
    }
  })

  it('never downgrades a profile allowlist to a machine-wide declaration on an older backend', async () => {
    const current = makeClient()
    const old = makeClient()
    const device = { ...DEVICE, connection_id: 'spark', on_profiles: ['coder'] }

    current.device = old.device = device
    const previous = await connected(old, true, true, true)
    const supported = await connected(current, true, true, true, true)

    await vi.waitFor(() => expect(declarations(supported)).toEqual([device]))
    expect(declarations(previous)).toEqual([])
    answerLatest(supported)
    const off = { connection_id: 'spark', device_id: DEVICE.device_id, mode: 'off' as const }

    current.device = old.device = off
    current.redeclareDevice()
    old.redeclareDevice()
    await vi.waitFor(() => expect(declarations(supported)).toEqual([device, off]))
    expect(declarations(previous)).toEqual([])
    supported.serverFrame({ id: 'after-off', jsonrpc: '2.0', method: 'device.authorize', params: {} })
    expect(supported.requests().find(r => r.id === 'after-off')).toMatchObject({ error: { code: 4404 } })
  })

  it('sends nothing to a backend without device_bridge, and no withdrawal where nothing was declared', async () => {
    const client = makeClient()

    client.device = DEVICE

    const old = await connected(client, false)

    client.redeclareDevice()

    const fresh = makeClient()
    const socket = await connected(fresh, true)

    fresh.redeclareDevice()
    await new Promise(resolve => setTimeout(resolve, 20))

    expect(declarations(old)).toEqual([])
    expect(declarations(socket)).toEqual([])
  })

  it('answers device.* only on a connection it declared on, and 4404 elsewhere', async () => {
    const seen: string[] = []
    const never = makeClient()

    never.onRequest(request => void seen.push(`never:${request.method}`))

    const undeclared = await connected(never, true)
    const declaredClient = makeClient()

    declaredClient.device = DEVICE
    declaredClient.onRequest(request => void seen.push(`declared:${request.method}`))

    const declared = await connected(declaredClient, true)

    await vi.waitFor(() => expect(declarations(declared)).toEqual([DEVICE]))

    const exec = { id: 'srv-1', jsonrpc: '2.0', method: 'device.exec', params: { device_id: 'dev-1', grant_id: 'g' } }

    undeclared.serverFrame(exec)
    declared.serverFrame({ ...exec, id: 'srv-2' })

    expect(seen).toEqual(['declared:device.exec'])
    expect(undeclared.requests().find(r => r.id === 'srv-1')).toMatchObject({ error: { code: 4404 } })
  })
})
