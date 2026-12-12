// @vitest-environment node
import { expect, test } from 'vitest'

import { HermesGateway } from './client'

// The owner asks a multi-question clarify as ONE request (the card's single form) only for a turn
// whose submit declared `clarify_batch`; an older owner's closed submit params refuse the key, so the
// Desktop declares it only where `client.capabilities` advertised `canonical_clarify_batch`.
async function submitThrough(capabilities: Record<string, unknown> | null, dial = 'native_dial=fixture&ticket=t') {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const submits: Record<string, unknown>[] = []
  let advertised = 0

  server.on('connection', (socket: any) => {
    socket.send(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: {} } }))
    socket.on('message', (bytes: Buffer) => {
      const frame = JSON.parse(bytes.toString())
      const reply = (result: unknown) => socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result }))

      if (frame.method === 'client.capabilities') {
        if (frame.params.server_requests) {
          advertised++
        }

        if (frame.params.canonical_clarify_projection_v1) {
          setTimeout(() => reply({ canonical_clarify_projection_v1: true }), 80)
          return
        }
        return capabilities
          ? reply({ server_requests: ['clarify'], ...capabilities })
          : socket.send(
              JSON.stringify({ jsonrpc: '2.0', id: frame.id, error: { code: -32601, message: 'unknown method' } })
            )
      }

      if (frame.method === 'session.resume') {
        return reply({
          session_id: 's',
          revision: 1,
          execution_generation: 1,
          replay_epoch: 'e',
          last_sequence: 0,
          prompts: []
        })
      }

      if (frame.method === 'prompt.submit') {
        submits.push(frame.params)
      }

      reply({
        admission_id: `a${submits.length}`,
        ref: { session_id: 's' },
        sequence: 1,
        status: 'queued',
        outcome: null,
        authority_epoch: 1,
        execution_generation: 1
      })
    })
  })
  const client = new HermesGateway()

  try {
    await client.connect(`ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?${dial}`)
    await expect.poll(() => advertised).toBe(1)
    // Let the capability answer land before the turn, as the app's boot does.
    await new Promise(resolve => setTimeout(resolve, 20))
    await client.request('prompt.submit', { session_id: 's', text: 'one' })
    await client.request('prompt.submit', { session_id: 's', text: 'two' })

    return submits
  } finally {
    client.close()

    for (const socket of server.clients) {
      socket.terminate()
    }

    await new Promise<void>(resolve => server.close(() => resolve()))
  }
}

test('every turn declares clarify_batch to an owner advertising canonical_clarify_batch', async () => {
  const submits = await submitThrough({ declines_not_shown: true, canonical_clarify_batch: true })
  expect(submits.map(params => params.clarify_batch)).toEqual([true, true])
})

test('acknowledged canonical projection is selected on each submit', async () => {
  const submits = await submitThrough({ canonical_clarify_batch: true, canonical_clarify_projection_v1: true })
  expect(submits.map(params => params.clarify_projection)).toEqual(['canonical_batch_v1', 'canonical_batch_v1'])
})

test('an older owner (no field, or no client.capabilities at all) never sees the key', async () => {
  for (const capabilities of [{ declines_not_shown: true }, null]) {
    const submits = await submitThrough(capabilities)
    expect(submits).toHaveLength(2)
    expect(submits.some(params => 'clarify_batch' in params)).toBe(false)
  }
})

test.each(['fold', 'fallback'] as const)(
  'projection selection follows client.hello (%s) before an early browser-native submit',
  async mode => {
    const wsPackage = 'ws'
    const { WebSocketServer } = await import(wsPackage)
    const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })

    await new Promise<void>(resolve => server.once('listening', resolve))
    const calls: Array<{ method: string; params: Record<string, unknown> }> = []
    const capabilities = { canonical_clarify_batch: true, canonical_clarify_projection_v1: true }

    server.on(
      'connection',
      (peer: { send: (frame: string) => void; on: (event: 'message', handler: (bytes: Buffer) => void) => void }) => {
        setTimeout(
          () =>
            peer.send(
              JSON.stringify({
                jsonrpc: '2.0',
                method: 'event',
                params: { type: 'gateway.ready', payload: { resumed_handshake: true } }
              })
            ),
          20
        )
        peer.on('message', (bytes: Buffer) => {
          const call = JSON.parse(bytes.toString())
          const { id, method, params } = call
          const reply = (result: unknown) => peer.send(JSON.stringify({ jsonrpc: '2.0', id, result }))

          if (method === 'client.capabilities' && params.client) {
            return reply({})
          }
          calls.push(call)

          if (method === 'client.hello') {
            return mode === 'fold'
              ? reply({ capabilities_result: capabilities, per_session_replay: [], open_requests: [] })
              : peer.send(JSON.stringify({ jsonrpc: '2.0', id, error: { code: -32601, message: 'unknown method' } }))
          }

          if (method === 'client.capabilities') {
            return reply(capabilities)
          }

          if (method === 'prompt.submit') {
            return reply({ admission_id: 'a', ref: { session_id: 's' }, sequence: 1, status: 'queued' })
          }

          return reply({ session_id: 's', revision: 1, execution_generation: 1, replay_epoch: 'e', prompts: [] })
        })
      }
    )
    const client = new HermesGateway()

    try {
      await client.connect(
        `ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?native_dial=browser&ticket=t`
      )
      await client.request('prompt.submit', { session_id: 's', text: 'one' })
      expect(calls.map(call => call.method)).toEqual([
        'client.hello',
        ...(mode === 'fallback' ? ['client.capabilities'] : []),
        'client.capabilities',
        'session.resume',
        'prompt.submit'
      ])
      expect(calls.at(-3)?.params).toEqual({ canonical_clarify_projection_v1: true })
      expect(calls.at(-1)?.params).toMatchObject({ clarify_batch: true, clarify_projection: 'canonical_batch_v1' })
    } finally {
      client.close()

      for (const peer of server.clients) {
        peer.terminate()
      }

      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  }
)
