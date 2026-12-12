// @vitest-environment node
import { expect, test } from 'vitest'

import { type GatewayDialTarget, HermesGateway } from './client'

// The silent-turn watchdog probes `session.active_list` with empty params to ask whether a running
// turn is still alive. On a shared remote socket the probe carries no session id, so the pinning
// below must name the profile the socket was dialed for: unpinned, the launch profile's authority
// answers and never lists the dialed profile's sessions, and the watchdog reads the missing runtime
// as an ended turn — the false "no reply" card over a live turn.
async function activeListThrough(target: GatewayDialTarget | null, params: Record<string, unknown>) {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: any[] = []

  server.on('connection', (socket: any) => {
    socket.on('message', (bytes: Buffer) => {
      const frame = JSON.parse(bytes.toString())

      if (frame.method === 'client.capabilities') {
        socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result: { server_requests: [] } }))

        return
      }

      sent.push(frame)
      socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result: { sessions: [] } }))
    })
  })
  const client = new HermesGateway(target ? { dialTarget: () => target } : {})
  const url = `ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?native_dial=fixture&ticket=one-use`

  try {
    await client.connect(url)
    await client.request('session.active_list', params)

    return sent.find(frame => frame.method === 'session.active_list')?.params
  } finally {
    client.close()

    for (const socket of server.clients) {
      socket.terminate()
    }

    await new Promise<void>(resolve => server.close(() => resolve()))
  }
}

test('a shared remote socket names its dialed profile on the session-less active_list probe', async () => {
  const target: GatewayDialTarget = { connectionId: 'c', mode: 'remote', profile: 'jarvis', sharedRemote: true }

  expect(await activeListThrough(target, {})).toEqual({ profile: 'jarvis' })
})

test('an explicit profile on the probe outranks the dial target', async () => {
  const target: GatewayDialTarget = { connectionId: 'c', mode: 'remote', profile: 'jarvis', sharedRemote: true }

  expect(await activeListThrough(target, { profile: 'work' })).toEqual({ profile: 'work' })
})

test('a dedicated socket sends the probe unchanged', async () => {
  const target: GatewayDialTarget = { connectionId: 'c', mode: 'remote', profile: 'jarvis' }

  expect(await activeListThrough(target, {})).toEqual({})
  expect(await activeListThrough(null, {})).toEqual({})
})