// @vitest-environment node
import { expect, test } from 'vitest'

import { HermesGateway } from './client'

// The owner asks a sibling chat's multi-question clarify as one `srq-` server request, and the card
// answers it with `clarify.lock {request_id, question_id, answer}`: no session id rides on the lock,
// so the request's own session names the route. Unrouted, a shared socket sends the lock to the
// launch profile, which does not own the request and answers `expired` while the turn keeps waiting.
async function lockThrough(profile: string | undefined) {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: any[] = []
  let ask: (() => void) | undefined

  server.on('connection', (socket: any) => {
    ask = () =>
      socket.send(
        JSON.stringify({
          jsonrpc: '2.0',
          id: 'srq-1',
          method: 'clarify',
          params: { session_id: 's', questions: [{ id: 'q0', question: 'Which?', choices: ['A', 'B'] }] }
        })
      )
    socket.on('message', (bytes: Buffer) => {
      const frame = JSON.parse(bytes.toString())
      const reply = (result: unknown) => socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result }))

      if (frame.method === 'client.capabilities') {
        return reply({ server_requests: ['clarify'], canonical_clarify_batch: true })
      }

      sent.push(frame)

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

      reply({ status: 'ok', remaining: [] })
    })
  })
  const client = new HermesGateway()
  const delivered: any[] = []
  client.onRequest(request => {
    delivered.push(request)
  })

  try {
    await client.connect(
      `ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?native_dial=fixture&ticket=t`
    )
    await client.request('session.resume', { session_id: 's', ...(profile ? { profile } : {}) })
    ask!()
    await expect.poll(() => delivered.length).toBe(1)
    await client.request('clarify.lock', { request_id: 'srq-1', question_id: 'q0', answer: 'B' })

    return sent.find(frame => frame.method === 'clarify.lock')?.params
  } finally {
    client.close()

    for (const socket of server.clients) {
      socket.terminate()
    }

    await new Promise<void>(resolve => server.close(() => resolve()))
  }
}

test("a sibling chat's batch clarify lock routes to the profile that asked it", async () => {
  expect(await lockThrough('sibling')).toEqual({
    request_id: 'srq-1',
    question_id: 'q0',
    answer: 'B',
    profile: 'sibling'
  })
})

test("the launch profile's own batch clarify lock stays unscoped", async () => {
  expect(await lockThrough(undefined)).toEqual({ request_id: 'srq-1', question_id: 'q0', answer: 'B' })
})
