// @vitest-environment node
import { expect, test } from 'vitest'

import { type FixtureFrame, type FixtureSocket, listen, publicUrl, readyFrame, reply, shut } from '../test/ws-gateway-fixture'

import { HermesGateway } from './client'

// The authority admits an attachment only on a socket that holds that session's
// subscription (gateway/session_ancillary.py, gateway/session_images.py), so an
// attach sent on a socket that never resumed the session is refused with
// permission_denied. The composer attaches on whichever socket owns the session,
// which is not always the one that resumed it (a profile split, a redial, an
// owner-routed request), so the attach must resume the session on THIS socket
// first, exactly like the canonical controls above.
const attachments = [
  { method: 'file.attach', params: { name: 'pasted.txt', path: '/tmp/pasted.txt' } },
  { method: 'image.attach_bytes', params: { content_base64: 'aGk=', filename: 'shot.png' } }
] as const

test.each(attachments)('$method attaches the session on this socket before staging', async ({ method, params }) => {
  const server = await listen()
  const frames: FixtureFrame[] = []
  let connection = 0
  server.on('connection', (socket: FixtureSocket) => {
    const dial = ++connection

    socket.on('message', bytes => {
      const frame: FixtureFrame = JSON.parse(bytes.toString())

      if (frame.method !== 'client.capabilities') { frames.push(frame) }

      if (frame.method === 'session.resume') {
        reply(socket, frame, {
          session_id: 'same', stored_session_id: 'same', revision: 2, execution_generation: 7,
          authority_epoch: 1, replay_epoch: `${dial}`, last_sequence: 0,
          subscription_id: `${dial}`, running: true, message_count: 0,
          messages: [], pending: [], prompts: [], info: { profile_name: 'alpha', desktop_protocol: 'hermes-gateway-v1' }
        })
      } else if (frame.method === method) {
        reply(socket, frame, { attached: true, name: 'pasted.txt', path: '/tmp/pasted.txt', ref_path: 'pasted.txt', ref_text: '@file:pasted.txt', uploaded: false })
      } else {
        reply(socket, frame)
      }
    })
    socket.send(readyFrame())
  })
  const client = new HermesGateway()
  const url = publicUrl(server)
  const sent = () => frames.filter(frame => frame.method === method || frame.method === 'session.resume')

  try {
    // No native_dial shortcut and no prior resume supplies the subscription.
    await client.connect(url)
    expect(client.sessionWire).toBe('canonical')
    await expect(client.request(method, { session_id: 'same', profile: 'alpha', ...params })).resolves.toEqual({
      attached: true, name: 'pasted.txt', path: '/tmp/pasted.txt', ref_path: 'pasted.txt', ref_text: '@file:pasted.txt', uploaded: false
    })
    expect(sent().map(frame => frame.method)).toEqual(['session.resume', method])
    expect(sent()[0].params).toEqual({ session_id: 'same', profile: 'alpha', defer_history: true, omit_messages: true })
    expect(sent()[1].params).toEqual({ session_id: 'same', profile: 'alpha', ...params })

    // The resumed session is attached on this socket: a second attach must not resume again.
    frames.length = 0
    await expect(client.request(method, { session_id: 'same', profile: 'alpha', ...params })).resolves.toEqual({
      attached: true, name: 'pasted.txt', path: '/tmp/pasted.txt', ref_path: 'pasted.txt', ref_text: '@file:pasted.txt', uploaded: false
    })
    expect(sent().map(frame => frame.method)).toEqual([method])

    // A redial drops the attachment: the attach resumes on the new socket again.
    client.close()
    await client.connect(url)
    frames.length = 0
    await expect(client.request(method, { session_id: 'same', profile: 'alpha', ...params })).resolves.toEqual({
      attached: true, name: 'pasted.txt', path: '/tmp/pasted.txt', ref_path: 'pasted.txt', ref_text: '@file:pasted.txt', uploaded: false
    })
    expect(connection).toBe(2)
    expect(sent().map(frame => frame.method)).toEqual(['session.resume', method])
  } finally {
    await shut(client, server)
  }
})
