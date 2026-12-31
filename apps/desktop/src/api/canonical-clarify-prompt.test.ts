// @vitest-environment node
import { JsonRpcGatewayClient } from '@hermes/shared'
import { afterEach, expect, test, vi } from 'vitest'

import { HermesGateway } from './client'

test('a reopened sibling chat delivers retained questions before returning and replies on its route', async () => {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: any[] = []

  const snapshot = {
    session_id: 's',
    revision: 2,
    execution_generation: 7,
    prompts: [
      { kind: 'clarify', prompt_id: 'c1', execution_generation: 7, question: 'Which target?', choices: [] },
      { kind: 'approval', prompt_id: 'a1', execution_generation: 7, command: 'build', choices: ['once'] }
    ]
  }

  server.on('connection', (socket: any) =>
    socket.on('message', (bytes: Buffer) => {
      const frame = JSON.parse(bytes.toString())
      if (frame.method === 'client.capabilities') {
        socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result: { server_requests: [] } }))
        return
      }
      sent.push(frame)
      socket.send(
        JSON.stringify({
          jsonrpc: '2.0',
          id: frame.id,
          result: frame.method === 'session.resume' ? snapshot : { status: 'resolved' }
        })
      )
    })
  )
  const client = new HermesGateway()
  const delivered: any[] = []
  client.onRequest(request => {
    delivered.push(request)
  })

  try {
    const address = server.address() as { port: number }
    await client.connect(`ws://127.0.0.1:${address.port}/api/ws?native_dial=fixture&ticket=one-use`)
    await client.request('session.resume', { session_id: 's', profile: 'sibling' })
    expect(delivered.map(request => [request.method, request.replayed])).toEqual([
      ['clarify', true],
      ['approval', true]
    ])
    await client.request('clarify.lock', { request_id: 'c1', answer: 'staging' })
    delivered[1].respond({ choice: 'once' })
    await new Promise<void>(resolve => {
      const check = () => (sent.some(frame => frame.method === 'approval.respond') ? resolve() : setTimeout(check, 5))
      check()
    })
    expect(sent.map(frame => frame.method)).toEqual(['session.resume', 'clarify.respond', 'approval.respond'])
    expect(sent.slice(1).map(frame => frame.params.profile)).toEqual(['sibling', 'sibling'])
  } finally {
    client.close()

    for (const socket of server.clients) {
      socket.terminate()
    }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

// A canonical shared clarify prompt reaches the question card in its one `questions[]` shape,
// and the card's `clarify.lock` lands as the generation-fenced `clarify.respond`.
test('a canonical clarify prompt drives the question card and its lock answers on the fenced wire', async () => {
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
      socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result: { status: 'resolved' } }))
    })
    socket.send(
      JSON.stringify({
        jsonrpc: '2.0',
        method: 'event',
        params: {
          type: 'clarify.request',
          session_id: 's',
          payload: {
            kind: 'clarify',
            prompt_id: 'c1',
            execution_generation: 7,
            question: 'Which target?',
            choices: ['staging', 'prod'],
            multi_select: false
          }
        }
      })
    )
  })
  const client = new HermesGateway()
  let delivered: any
  let received!: () => void
  const ready = new Promise<void>(resolve => {
    received = resolve
  })
  client.onRequest(request => {
    delivered = request
    received()
  })

  try {
    const address = server.address() as { port: number }
    await client.connect(`ws://127.0.0.1:${address.port}/api/ws?native_dial=fixture&ticket=one-use`)
    await ready
    expect(delivered.method).toBe('clarify')
    expect(delivered.params.questions).toEqual([
      { qid: 'c1', question: 'Which target?', choices: ['staging', 'prod'], multi_select: false }
    ])

    // Skips arrive as a null lock: the fenced respond records them as the empty answer.
    sent.length = 0
    await client.request('clarify.lock', { request_id: 'c1', question_id: 'c1', answer: null })
    expect(sent.map(frame => [frame.method, frame.params])).toEqual([
      ['session.resume', { session_id: 's', profile: 'default', defer_history: true, omit_messages: true }],
      ['clarify.respond', { session_id: 's', profile: 'default', execution_generation: 7, prompt_id: 'c1', answer: '' }]
    ])
  } finally {
    client.close()

    for (const socket of server.clients) {
      socket.terminate()
    }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

afterEach(() => vi.restoreAllMocks())

// #169095: a redial wipes the delivered-prompt record while the card stays up. The answer must still
// reach the owner as the fenced `clarify.respond`, not the generic lock the owner answers `expired`.
test('a clarify answered after a redial still reaches its prompt owner', async () => {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: any[] = []
  let dials = 0

  const prompt = { kind: 'clarify', prompt_id: 'c1', execution_generation: 7, question: 'Which target?', choices: [] }

  server.on('connection', (socket: any) => {
    socket.on('message', (bytes: Buffer) => {
      const frame = JSON.parse(bytes.toString())
      if (frame.method === 'client.capabilities') {
        socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result: { server_requests: [] } }))
        return
      }
      sent.push(frame)
      socket.send(
        JSON.stringify({
          jsonrpc: '2.0',
          id: frame.id,
          result:
            frame.method === 'session.resume'
              ? { session_id: 's', revision: 2, execution_generation: 7, prompts: [prompt] }
              : { status: 'resolved' }
        })
      )
    })

    if (++dials === 1) {
      socket.send(
        JSON.stringify({
          jsonrpc: '2.0',
          method: 'event',
          params: { type: 'clarify.request', session_id: 's', payload: prompt }
        })
      )
    }
  })
  const client = new HermesGateway()
  let received!: () => void
  const ready = new Promise<void>(resolve => {
    received = resolve
  })
  client.onRequest(() => {
    received()
  })

  try {
    const url = `ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?native_dial=fixture&ticket=one-use`
    await client.connect(url)
    await ready
    client.close()
    await client.connect(url)

    sent.length = 0
    await client.request('clarify.lock', { request_id: 'c1', question_id: 'c1', answer: 'staging' })
    expect(sent.map(frame => [frame.method, frame.params])).toEqual([
      ['session.resume', { session_id: 's', profile: 'default', defer_history: true, omit_messages: true }],
      [
        'clarify.respond',
        { session_id: 's', profile: 'default', execution_generation: 7, prompt_id: 'c1', answer: 'staging' }
      ]
    ])
  } finally {
    client.close()

    for (const socket of server.clients) {
      socket.terminate()
    }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

test('a clarify lock whose prompt owner record is gone refuses instead of silently expiring', async () => {
  vi.spyOn(JsonRpcGatewayClient.prototype, 'connect').mockResolvedValue()
  const wire = vi.spyOn(JsonRpcGatewayClient.prototype, 'request').mockResolvedValue({ status: 'ok' } as never)
  const client = new HermesGateway()

  try {
    await client.connect('ws://localhost/api/ws?native_dial=fixture&ticket=fixture')
    await expect(
      client.request('clarify.lock', { request_id: 'gone', question_id: 'gone', answer: 'staging' })
    ).rejects.toThrow('Clarify prompt owner unavailable')
    expect(wire).not.toHaveBeenCalled()

    // Batch server requests still lock on the generic wire.
    await expect(
      client.request('clarify.lock', { request_id: 'srq-1', question_id: 'q1', answer: 'staging' })
    ).resolves.toEqual({ status: 'ok' })
    expect(wire).toHaveBeenCalledWith(
      'clarify.lock',
      { request_id: 'srq-1', question_id: 'q1', answer: 'staging' },
      expect.any(Number),
      undefined
    )
  } finally {
    client.close()
  }
})
