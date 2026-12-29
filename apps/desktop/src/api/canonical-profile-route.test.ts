// @vitest-environment node
import { expect, test } from 'vitest'

import { type GatewayDialTarget, HermesGateway } from './client'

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
      if (frame.method === 'client.capabilities') {
        socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result: { server_requests: [] } }))
        return
      }
      sent.push(frame)

      const snapshot = {
        session_id: 's',
        stored_session_id: 's',
        revision: 2,
        execution_generation: 5,
        messages: [],
        prompts: [
          {
            kind: 'approval',
            prompt_id: 'p1',
            execution_generation: 5,
            command: 'rm -rf build',
            choices: ['once', 'deny']
          }
        ]
      }

      const result =
        frame.method === 'session.resume'
          ? snapshot
          : frame.method === 'session.mutate'
            ? { session_id: 's', revision: 3, operation: frame.params.operation, title: 'Renamed', message_count: 1 }
            : { status: 'resolved' }

      socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result }))
    })
  })
  const client = new HermesGateway()
  const delivered: any[] = []
  client.onRequest(request => {
    delivered.push(request)
  })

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

    for (const socket of server.clients) {
      socket.terminate()
    }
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
      if (frame.method !== 'client.capabilities') {
        sent.push(frame)
      }
      socket.send(
        JSON.stringify({
          jsonrpc: '2.0',
          id: frame.id,
          result:
            frame.method === 'session.resume'
              ? { session_id: frame.params.session_id, messages: [] }
              : { server_requests: [] }
        })
      )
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
      ['a', 'work'],
      ['b', 'default'],
      ['b', undefined],
      ['a', 'work']
    ])
  } finally {
    client.close()

    for (const socket of server.clients) {
      socket.terminate()
    }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

// #170968: the same socket answered a request naming no chat (`session.active_list`) for the launch
// profile. A method, or an older gateway, that takes no `profile` still gets the request as written.
test('a shared remote socket names its dialed profile on requests that name no chat', async () => {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: any[] = []
  server.on('connection', (socket: any) => {
    socket.on('message', (bytes: Buffer) => {
      const { id, method, params } = JSON.parse(bytes.toString())
      if (method !== 'client.capabilities') {
        sent.push([method, params.profile])
      }
      const reply =
        method === 'image.generate' && params.profile
          ? { error: { code: 4001, message: 'invalid_params', data: { reason: 'invalid_params' } } }
          : { result: method === 'client.capabilities' ? { server_requests: [] } : {} }
      socket.send(JSON.stringify({ jsonrpc: '2.0', id, ...reply }))
    })
  })
  const target: GatewayDialTarget = { connectionId: 'c', mode: 'remote', profile: 'wren', sharedRemote: true }
  const client = new HermesGateway({ dialTarget: () => target })

  try {
    await client.connect(
      `ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?native_dial=fixture&ticket=one-use`
    )
    await client.request('session.active_list')
    await client.request('session.active_list', { profile: 'default' })
    await client.request('image.generate', {})
    await client.request('image.generate', {})

    expect(sent).toEqual([
      ['session.active_list', 'wren'],
      ['session.active_list', 'default'],
      ['image.generate', 'wren'],
      ['image.generate', undefined],
      ['image.generate', undefined]
    ])
  } finally {
    client.close()

    for (const socket of server.clients) {
      socket.terminate()
    }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

async function withLocalChat(
  launch: string,
  run: (client: HermesGateway, sent: unknown[], redial: () => Promise<void>) => Promise<void>
) {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: unknown[] = []
  server.on('connection', (socket: any) => {
    socket.on('message', (bytes: Buffer) => {
      const { id, method, params } = JSON.parse(bytes.toString())
      if (method !== 'client.capabilities') {
        sent.push([method, params.profile])
      }
      const result =
        method === 'client.capabilities'
          ? { server_requests: [] }
          : method === 'prompt.submit'
            ? { admission_id: params.submission_id, status: 'queued', ref: { session_id: 's' } }
            : {
                session_id: 's',
                info: { profile_name: params.profile ?? launch },
                revision: 1,
                execution_generation: 1,
                messages: []
              }
      socket.send(JSON.stringify({ jsonrpc: '2.0', id, result }))
    })
  })
  const client = new HermesGateway({ dialTarget: () => ({ connectionId: 'local', mode: 'local', profile: launch }) })
  const url = `ws://127.0.0.1:${server.address().port}/api/ws?native_dial=fixture&ticket=one-use`
  try {
    await client.connect(url)
    await run(client, sent, async () => {
      client.close()
      launch = 'default'
      await client.connect(url)
    })
  } finally {
    client.close()
    for (const socket of server.clients) {
      socket.terminate()
    }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
}

test.each(['default', 'work'])('a %s chat keeps its owner on first send and after a local redial', async owner => {
  await withLocalChat('default', async (client, sent, redial) => {
    await client.request('session.create', { profile: owner })
    await client.request('prompt.submit', { session_id: 's', text: 'first' })
    await redial()
    await client.request('prompt.submit', { session_id: 's', text: 'second' })
    expect(sent).toEqual([
      ['session.create', owner],
      ['prompt.submit', owner],
      ['session.resume', owner],
      ['prompt.submit', owner]
    ])
  })
})

test('an implicit resume does not pin the launch profile across a local redial', async () => {
  await withLocalChat('work', async (client, sent, redial) => {
    await client.request('session.create', {})
    await client.request('prompt.submit', { session_id: 's', text: 'first' })
    await client.request('session.resume', { session_id: 's' })
    await redial()
    await client.request('prompt.submit', { session_id: 's', text: 'second' })
    expect(sent).toEqual([
      ['session.create', undefined],
      ['prompt.submit', 'work'],
      ['session.resume', 'work'],
      ['session.resume', undefined],
      ['prompt.submit', undefined]
    ])
  })
})

test('a resolved segment keeps its confirmed owner across redial and a failed attachment', async () => {
  const owner = 'work'
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: unknown[] = []
  server.on('connection', (socket: any) => {
    socket.on('message', (bytes: Buffer) => {
      const { id, method, params } = JSON.parse(bytes.toString())
      if (method !== 'client.capabilities') {
        sent.push([method, params.profile, params.session_id])
      }
      if (method === 'session.resume' && params.profile === 'default') {
        socket.send(JSON.stringify({ jsonrpc: '2.0', id, error: { code: -32000, message: 'not_found' } }))
        return
      }
      const result =
        method === 'client.capabilities'
          ? { server_requests: [] }
          : method === 'prompt.submit'
            ? { admission_id: params.submission_id, status: 'queued', ref: { session_id: params.session_id } }
            : {
                session_id: params.profile === owner ? 's' : 'other',
                info: { profile_name: params.profile ?? 'default' },
                revision: 1,
                execution_generation: 1,
                messages: []
              }
      socket.send(JSON.stringify({ jsonrpc: '2.0', id, result }))
    })
  })
  const client = new HermesGateway({ dialTarget: () => ({ connectionId: 'local', mode: 'local', profile: 'default' }) })
  const url = `ws://127.0.0.1:${server.address().port}/api/ws?native_dial=fixture&ticket=one-use`
  try {
    await client.connect(url)
    await client.request('session.resume', { profile: owner, session_id: 'segment' })
    await client.request('prompt.submit', { session_id: 'segment', text: 'first' })
    client.close()
    await client.connect(url)
    await expect(client.request('session.resume', { session_id: 's', profile: 'default' })).rejects.toThrow('not_found')
    await client.request('prompt.submit', { session_id: 'segment', text: 'second' })
    await client.request('prompt.submit', { session_id: 's', text: 'third' })
    client.close()
    await client.connect(url)
    await client.request('session.workspace.move', { session_key: 's', cwd: '/work' })
    expect(sent).toEqual([
      ['session.resume', owner, 'segment'],
      ['prompt.submit', owner, 's'],
      ['session.resume', 'default', 's'],
      ['session.resume', owner, 'segment'],
      ['prompt.submit', owner, 's'],
      ['prompt.submit', owner, 's'],
      ['session.resume', owner, 's'],
      ['session.mutate', owner, 's']
    ])
  } finally {
    client.close()
    for (const socket of server.clients) {
      socket.terminate()
    }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})
