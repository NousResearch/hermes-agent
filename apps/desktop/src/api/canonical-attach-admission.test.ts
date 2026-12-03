// @vitest-environment node
import { expect, test } from 'vitest'

import { type FixtureFrame, type FixtureSocket, listen, publicUrl, readyFrame, reply, shut } from '../test/ws-gateway-fixture'

import { HermesGateway } from './client'

// The owner admits these verbs only on a socket subscribed to the session (gateway/session_ancillary.py,
// session_images.py, session_tui_side.py) and refuses the rest with permission_denied. The composer
// sends them on whichever socket owns the session, which is not always one that resumed it (a profile
// split, a redial), so each must resume the session on THIS socket first, like prompt.submit.
const staged = { attached: true, name: 'pasted.txt', path: '/work/pasted.txt', ref_text: '@file:pasted.txt' }

const verbs = [
  { method: 'file.attach', params: { name: 'pasted.txt', path: '/work/pasted.txt' }, result: staged },
  { method: 'image.attach_bytes', params: { content_base64: 'aGk=', filename: 'shot.png' }, result: staged },
  { method: 'prompt.btw', params: { text: 'what changed?' }, result: { task_id: 'btw-1' } },
  { method: 'prompt.background', params: { text: 'run the suite' }, result: { task_id: 'bg-1' } }
] as const

test.each(verbs)('$method resumes the session on this socket first', async ({ method, params, result }) => {
  const server = await listen()
  const frames: FixtureFrame[] = []
  let connection = 0
  server.on('connection', (socket: FixtureSocket) => {
    const dial = ++connection

    socket.on('message', bytes => {
      const frame: FixtureFrame = JSON.parse(bytes.toString())

      if (frame.method !== 'client.capabilities') {
        frames.push(frame)
      }

      if (frame.method === 'session.resume') {
        reply(socket, frame, {
          session_id: 'same', stored_session_id: 'same', revision: 2, execution_generation: 7,
          authority_epoch: 1, replay_epoch: `${dial}`, last_sequence: 0,
          subscription_id: `${dial}`, running: true, message_count: 0,
          messages: [], pending: [], prompts: [], info: { profile_name: 'alpha', desktop_protocol: 'hermes-gateway-v1' }
        })
      } else if (frame.method === method) {
        reply(socket, frame, result)
      } else {
        reply(socket, frame)
      }
    })
    socket.send(readyFrame())
  })
  const client = new HermesGateway()
  const url = publicUrl(server)
  const sent = () => frames.filter(frame => frame.method === method || frame.method === 'session.resume')
  const send = () => client.request(method, { session_id: 'same', profile: 'alpha', ...params })

  try {
    await client.connect(url)
    expect(client.sessionWire).toBe('canonical')
    await expect(send()).resolves.toEqual(result)
    expect(sent().map(frame => frame.method)).toEqual(['session.resume', method])
    expect(sent()[0].params).toEqual({ session_id: 'same', profile: 'alpha', defer_history: true, omit_messages: true })
    expect(sent()[1].params).toEqual({ session_id: 'same', profile: 'alpha', ...params })

    // Subscribed now: the next call on this socket does not resume again.
    frames.length = 0
    await expect(send()).resolves.toEqual(result)
    expect(sent().map(frame => frame.method)).toEqual([method])

    // A redial drops the subscription: the call resumes on the new socket again.
    client.close()
    await client.connect(url)
    frames.length = 0
    await expect(send()).resolves.toEqual(result)
    expect(connection).toBe(2)
    expect(sent().map(frame => frame.method)).toEqual(['session.resume', method])
  } finally {
    await shut(client, server)
  }
})
