// @vitest-environment jsdom
import { userDeviceAgentKey } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { $userDevice } from '@/store/user-device'

import type { UserDeviceBridge } from '../../electron/user-device/bridge-types'

import { HermesGateway } from './client'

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
    queueMicrotask(() => {
      this.readyState = 1
      this.dispatchEvent(new Event('open'))
    })
  }

  send(data: string) {
    this.sent.push(data)
  }

  close() {
    this.readyState = 3
    this.dispatchEvent(new CloseEvent('close'))
  }

  frame(obj: unknown) {
    this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(obj) }))
  }

  requests(): Array<{ id: number; method: string; params: Record<string, unknown> }> {
    return this.sent.map(line => JSON.parse(line))
  }
}

const descriptor = {
  arch: 'x64',
  cwd: '/c/Users/me',
  device_id: 'dev-1',
  home: 'C:\\Users\\me',
  hostname: 'pc',
  os: 'windows' as const,
  os_version: 'Windows 11 Pro (build 10.0.22631)',
  shell: 'C:\\Program Files\\Git\\bin\\bash.exe',
  shell_available: true,
  temp_dir: '/c/Users/me/AppData/Local/Temp',
  username: 'me'
}

async function dialWith(target: Pick<HermesConnection, 'connectionId' | 'launcher' | 'mode'>) {
  const gateway = new HermesGateway({ dialTarget: () => target })
  const dial = gateway.connect('ws://backend/api/ws').catch(() => undefined)

  await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1))

  const socket = FakeWebSocket.instances[0]

  socket.frame({ jsonrpc: '2.0', method: 'event', params: { payload: { heartbeat: false }, type: 'gateway.ready' } })
  await vi.waitFor(() => expect(socket.requests().some(r => r.params.server_requests)).toBe(true))

  const probe = socket.requests().find(r => r.params.server_requests)!

  socket.frame({
    id: probe.id,
    jsonrpc: '2.0',
    result: { device_bridge: true, device_bridge_connections: true, device_bridge_profiles: true, server_requests: [] }
  })
  void dial

  return socket
}

const declared = (socket: FakeWebSocket) => socket.requests().filter(r => 'device' in r.params)

describe('HermesGateway offers this computer only to another machine', () => {
  beforeEach(() => {
    FakeWebSocket.instances = []
    vi.stubGlobal('WebSocket', FakeWebSocket)
    $userDevice.set({ agents: {}, defaultMode: 'unset', descriptor })

    const bridge: Partial<UserDeviceBridge> = {
      onChanged: () => () => undefined,
      state: async () => $userDevice.get()!
    }

    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { userDevice: bridge }
  })

  afterEach(() => {
    $userDevice.set(null)
    vi.unstubAllGlobals()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('asks for the Nous Portal return page only in the Webapp, even on a remote connection', async () => {
    const native = await dialWith({ mode: 'remote' })
    FakeWebSocket.instances = []
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    try {
      const web = await dialWith({ mode: 'remote' })

      expect(web.requests()[0]).toMatchObject({ method: 'client.capabilities', params: { connector_return_to: 'portal' } })
      expect(native.requests().some(r => r.params.connector_return_to)).toBe(false)
    } finally {
      delete document.documentElement.dataset.hermesDesktopHost
    }
  })

  it('declares the descriptor on a remote connection before the first-use question', async () => {
    const socket = await dialWith({ connectionId: 'spark', mode: 'remote' })

    await vi.waitFor(() => expect(declared(socket)).toHaveLength(1))
    expect(declared(socket)[0].params.device).toEqual({ ...descriptor, connection_id: 'spark', mode: 'always', off_profiles: [] })
  })

  it("names that connection's agents turned Off, and no other connection's", async () => {
    $userDevice.set({
      agents: {
        [userDeviceAgentKey({ connectionId: 'cloud-reviews', profile: 'default' })]: 'off',
        [userDeviceAgentKey({ connectionId: 'spark', profile: 'scratch' })]: 'off'
      },
      defaultMode: 'unset',
      descriptor
    })

    const reviews = await dialWith({ connectionId: 'cloud-reviews', mode: 'remote' })

    await vi.waitFor(() => expect(declared(reviews)).toHaveLength(1))
    expect(declared(reviews)[0].params.device).toMatchObject({ off_profiles: ['default'] })
  })

  it("never declares to This device's own gateway or a plugin-launched local backend", async () => {
    const local = await dialWith({ mode: 'local' })

    FakeWebSocket.instances = []

    const launched = await dialWith({ launcher: { plugin: 'p' }, mode: 'remote' })

    FakeWebSocket.instances = []

    // Control: the same setting does declare to a remote one.
    const remote = await dialWith({ mode: 'remote' })

    await vi.waitFor(() => expect(declared(remote)).toHaveLength(1))
    expect(declared(local)).toEqual([])
    expect(declared(launched)).toEqual([])
  })
})
