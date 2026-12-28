// @vitest-environment node
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { $notifications, clearNotifications } from '@/store/notifications'

import { HermesGateway } from './client'

beforeEach(() => clearNotifications())
afterEach(() => vi.restoreAllMocks())

/** An owner that, like the real one, takes a question's answer only from a socket attached to its chat. */
async function questionOwner(status: 'expired' | 'ok') {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: any[] = []
  let dials = 0

  server.on('connection', (socket: any) => {
    let attached = ++dials === 1

    if (attached) {
      const params = { session_id: 's', questions: [{ qid: 'q0', question: 'Which target?' }] }
      socket.send(JSON.stringify({ jsonrpc: '2.0', id: 'srq-1', method: 'clarify', params }))
    }

    socket.on('message', (bytes: Buffer) => {
      const frame = JSON.parse(bytes.toString())
      const reply = (result: unknown) => socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, result }))

      if (frame.method === 'client.capabilities') {
        return reply({ server_requests: ['clarify'] })
      }

      sent.push(frame)

      if (frame.method === 'session.resume') {
        attached = true

        return reply({ session_id: 's', revision: 1, execution_generation: 1, replay_epoch: 'e', prompts: [] })
      }

      reply(frame.method === 'clarify.lock' ? { status: attached ? status : 'expired', remaining: [] } : {})
    })
  })

  const client = new HermesGateway()
  const asked = new Promise<void>(resolve => client.onRequest(() => resolve()))
  const url = `ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?native_dial=fixture&ticket=t`
  await client.connect(url)
  await asked

  return {
    client,
    redial: async () => {
      client.close()
      await client.connect(url)
      sent.length = 0
    },
    sent,
    stop: async () => {
      client.close()

      for (const socket of server.clients) {
        socket.terminate()
      }

      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  }
}

const lock = { answer: 'staging', question_id: 'q0', request_id: 'srq-1' }

// #169095: the socket a redial opens is attached to no chat, and the owner answers `expired` there.
test('a question answered right after a redial re-attaches its chat first', async () => {
  const owner = await questionOwner('ok')

  try {
    await owner.redial()
    await expect(owner.client.request('clarify.lock', lock)).resolves.toMatchObject({ status: 'ok' })
    expect(owner.sent.map(frame => frame.method)).toEqual(['session.resume', 'clarify.lock'])
    // The gateway refuses a lock with any other key.
    expect(owner.sent[1].params).not.toHaveProperty('session_id')
    expect($notifications.get()).toEqual([])
  } finally {
    await owner.stop()
  }
})

test('an answer to a question that already closed says so; a skip does not', async () => {
  const owner = await questionOwner('expired')

  try {
    await owner.client.request('clarify.lock', { ...lock, answer: null })
    await new Promise(resolve => setTimeout(resolve, 50))
    expect($notifications.get()).toEqual([])

    await owner.client.request('clarify.lock', lock)
    await vi.waitFor(() =>
      expect($notifications.get().map(item => item.message)).toEqual([
        'This question had already closed, so Hermes may not have used your answer. Send it as a message if it still matters.'
      ])
    )
  } finally {
    await owner.stop()
  }
})
