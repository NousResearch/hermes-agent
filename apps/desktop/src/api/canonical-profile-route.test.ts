// @vitest-environment node
import { expect, test } from 'vitest'

import { type GatewayDialTarget, HermesGateway, withExplicitOwner } from './client'

// R5: the primary socket serves every multiplexed profile and the authority selects one PER
// REQUEST from `profile`. A sibling session's rebuilt requests (CAS mutations, prompt replies,
// the compress follow-up resume) must keep the route, or they reach the launch profile.
test('a sibling profile route survives canonical request translation', async () => {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: any[] = []
  server.on('connection', (socket: any) => {
    socket.on('message', (bytes: Buffer) => {
      const frame = JSON.parse(bytes.toString())
      if (frame.method === 'client.capabilities') { socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result: { server_requests: [] } })); return }
      sent.push(frame)

      const snapshot = { session_id: 's', stored_session_id: 's', revision: 2, execution_generation: 5, messages: [],
        prompts: [{ kind: 'approval', prompt_id: 'p1', execution_generation: 5, command: 'rm -rf build', choices: ['once', 'deny'] }] }

      const result = frame.method === 'session.resume' ? snapshot
        : frame.method === 'session.mutate' ? { session_id: 's', revision: 3, operation: frame.params.operation, title: 'Renamed', message_count: 1 }
          : { status: 'resolved' }

      socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result }))
    })
  })
  const client = new HermesGateway()
  const delivered: any[] = []
  client.onRequest(request => { delivered.push(request) })

  try {
    const address = server.address() as { port: number }
    await client.connect(`ws://127.0.0.1:${address.port}/api/ws?native_dial=fixture&ticket=one-use`)
    await client.request('session.resume', { session_id: 's', profile: 'sibling' })
    await client.request('session.title', { session_id: 's', title: 'Renamed', profile: 'sibling' })
    await client.request('session.compress', { session_id: 's', profile: 'sibling' })
    delivered[0]?.respond({ choice: 'once' })
    await new Promise(resolve => setTimeout(resolve, 50))

    expect(sent.map(frame => [frame.method, frame.params.profile])).toEqual([
      ['session.resume', 'sibling'],
      ['session.mutate', 'sibling'],
      ['session.mutate', 'sibling'],
      ['session.resume', 'sibling'],
      ['approval.respond', 'sibling']
    ])
  } finally {
    client.close()

    for (const socket of server.clients) { socket.terminate() }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

// #162250 / #164361: a shared remote secondary is dialed for one profile, but a dashboard/OAuth
// grant binds the socket to the launch profile. An unpinned resume (cold, or the first one after a
// reconnect cleared the learned routes) must still name the dialed profile; a learned one wins.
test('a shared remote socket names its dialed profile on unpinned session requests', async () => {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: any[] = []
  server.on('connection', (socket: any) => {
    socket.on('message', (bytes: Buffer) => {
      const frame = JSON.parse(bytes.toString())
      if (frame.method !== 'client.capabilities') { sent.push(frame) }
      socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result: frame.method === 'session.resume' ? { session_id: frame.params.session_id, messages: [] } : { server_requests: [] } }))
    })
  })
  const target: GatewayDialTarget = { connectionId: 'c', mode: 'remote', profile: 'work', sharedRemote: true }
  const client = new HermesGateway({ dialTarget: () => target })
  const url = `ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?native_dial=fixture&ticket=one-use`

  try {
    await client.connect(url)
    await client.request('session.resume', { session_id: 'a' })
    await client.request('session.resume', { session_id: 'b', profile: 'default' })
    await client.request('session.resume', { session_id: 'b' })
    client.close()
    await client.connect(url)
    await client.request('session.resume', { session_id: 'a' })

    expect(sent.map(frame => [frame.params.session_id, frame.params.profile])).toEqual([
      ['a', 'work'], ['b', 'default'], ['b', undefined], ['a', 'work']
    ])
  } finally {
    client.close()

    for (const socket of server.clients) { socket.terminate() }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

// #170300: an Inbox read names its owner (default) on the primary socket, while another profile's
// open tile resumed the same session id there. The learned id owner must not re-stamp the frame.
test('an explicitly routed owner beats the profile a same-id tile taught the socket', async () => {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: any[] = []
  server.on('connection', (socket: any) => {
    socket.on('message', (bytes: Buffer) => {
      const frame = JSON.parse(bytes.toString())
      if (frame.method !== 'client.capabilities') { sent.push(frame) }
      socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result: frame.method === 'session.resume' ? { session_id: frame.params.session_id, messages: [] } : frame.method === 'client.capabilities' ? { server_requests: [] } : { items: [], session_id: frame.params.session_id } }))
    })
  })
  const client = new HermesGateway()

  try {
    await client.connect(`ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?native_dial=fixture&ticket=one-use`)
    await client.request('session.resume', { session_id: 'x', profile: 'other' })
    await client.request('inbox.list', withExplicitOwner({ limit: 1, session_id: 'x' }, 'default'))
    await client.request('inbox.read', withExplicitOwner({ session_id: 'x', read: false }, 'default'))
    await client.request('inbox.list', withExplicitOwner({ limit: 1, session_id: 'x' }, 'other'))
    await client.request('inbox.list', { limit: 1, session_id: 'x' })
    await client.request('inbox.list', withExplicitOwner({ limit: 1, session_id: 'fresh' }, 'default'))

    expect(sent.map(frame => [frame.method, frame.params.profile, Object.keys(frame.params).length])).toEqual([
      ['session.resume', 'other', 2],
      ['inbox.list', 'default', 3],
      ['inbox.read', 'default', 3],
      ['inbox.list', 'other', 3],
      ['inbox.list', 'other', 3],
      ['inbox.list', undefined, 2]
    ])
  } finally {
    client.close()

    for (const socket of server.clients) { socket.terminate() }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})
