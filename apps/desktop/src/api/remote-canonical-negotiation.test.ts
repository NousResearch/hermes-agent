// @vitest-environment node
import type { IncomingMessage } from 'node:http'

import { expect, test } from 'vitest'

import { type FixtureFrame, type FixtureSocket, listen, publicUrl, readyFrame, reply, shut, transportOpened } from '../test/ws-gateway-fixture'

import { HermesGateway } from './client'

const snapshot = {
  session_id: 'chat', stored_session_id: 'chat', messages: [], prompts: [], pending: [],
  revision: 1, execution_generation: 1, authority_epoch: 1, replay_epoch: 'fixture',
  last_sequence: 0, running: false, info: { profile_name: 'engineer' }
}

// The composer options must cross the public negotiated path too: a private native dial
// can convert these fields correctly while URL-based remote sessions still send legacy fields.
test.each([
  { credential: 'ticket', prefix: '', effort: 'none' },
  { credential: 'ticket', prefix: '/hermes/team', effort: 'high' },
  { credential: 'token', prefix: '', effort: 'high' },
  { credential: 'token', prefix: '/hermes/team', effort: 'none' }
])('a public $credential dial at $prefix retains its route and maps thinking $effort', async ({ credential, prefix, effort }) => {
  const server = await listen()
  const frames: FixtureFrame[] = []
  let receivedUrl = ''
  let subprotocol: unknown
  server.on('connection', (socket: FixtureSocket, request: IncomingMessage) => {
    receivedUrl = request.url ?? ''
    subprotocol = request.headers['sec-websocket-protocol']
    socket.on('message', bytes => {
      const frame = JSON.parse(bytes.toString())
      frames.push(frame)
      reply(socket, frame, frame.method === 'session.create'
        ? snapshot
        : {})
    })
    socket.send(readyFrame())
  })
  const client = new HermesGateway()
  const secret = 'synthetic+credential/with=escapes'
  const route = `${prefix}/api/ws?${credential}=${encodeURIComponent(secret)}`

  try {
    await client.connect(`ws://127.0.0.1:${(server.address() as { port: number }).port}${route}`)
    await client.request('session.create', {
      source: 'desktop', profile: 'engineer', cols: 96, fast: false, reasoning_effort: effort
    })
    expect(receivedUrl).toBe(route)
    expect(subprotocol).toBeUndefined()
    const created = frames.find(frame => frame.method === 'session.create')?.params
    expect(created).toMatchObject({ source: 'gui', profile: 'engineer', reasoning: effort, service_tier: 'normal', request_id: expect.any(String) })
    expect(created).not.toHaveProperty('cols')
    expect(created).not.toHaveProperty('reasoning_effort')
    expect(created).not.toHaveProperty('fast')
    expect(frames.some(frame => frame.method === 'client.capabilities' && frame.params.desktop_local)).toBe(false)
    expect(JSON.stringify(frames)).not.toContain(secret)
    expect(JSON.stringify(frames)).not.toContain(encodeURIComponent(secret))
  } finally {
    await shut(client, server)
  }
})

test('a public authenticated canonical gateway retains the attached profile and prepares submissions', async () => {
  const server = await listen()
  const frames: FixtureFrame[] = []
  let protocol: unknown
  server.on('connection', (socket: FixtureSocket, request: IncomingMessage) => {
    protocol = request.headers['sec-websocket-protocol']
    socket.on('message', bytes => {
      const frame = JSON.parse(bytes.toString())
      frames.push(frame)

      if (frame.method === 'prompt.submit' && (frame.params.profile !== 'engineer' || typeof frame.params.submission_id !== 'string')) {
        socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, error: { code: 4001, message: 'permission_denied' } }))

        return
      }

      reply(socket, frame, frame.method === 'session.resume' ? snapshot : frame.method === 'prompt.submit'
        ? { admission_id: 'admission', ref: { session_id: 'chat' }, sequence: 1, status: 'queued', outcome: null, authority_epoch: 1, execution_generation: 1 }
        : {})
    })
    socket.send(readyFrame())
  })
  const client = new HermesGateway()

  try {
    await client.connect(publicUrl(server))
    await client.request('session.resume', { session_id: 'chat', profile: 'engineer' })
    await expect(client.request('prompt.submit', { session_id: 'chat', text: 'fixture input' })).resolves.toMatchObject({ status: 'queued' })
    expect(frames.find(frame => frame.method === 'prompt.submit')?.params).toMatchObject({
      session_id: 'chat', profile: 'engineer', submission_id: expect.any(String)
    })
    expect(protocol).toBeUndefined()
  } finally {
    await shut(client, server)
  }
})

test.each([{}, { session_authority: false }, { session_authority: 'true' }])('a reconnect resets protocol selection for a non-canonical advertisement %j', async advertisement => {
  const server = await listen()
  const creates: Record<string, unknown>[] = []
  let connection = 0
  server.on('connection', (socket: FixtureSocket) => {
    const canonical = ++connection === 1
    socket.on('message', bytes => {
      const frame = JSON.parse(bytes.toString())

      if (frame.method === 'session.create') {creates.push(frame.params)}
      reply(socket, frame)
    })
    socket.send(readyFrame(canonical ? { session_authority: true } : advertisement))
  })
  const client = new HermesGateway()
  const url = publicUrl(server)

  try {
    await client.connect(url)
    await client.request('session.create', { source: 'desktop', cols: 80, request_id: 'first' })
    expect(creates[0]).toHaveProperty('request_id', 'first')
    client.close()
    await client.connect(url)
    expect(client.sessionWire).toBe('legacy')
    await client.request('session.create', { source: 'desktop', cols: 80, request_id: 'second' })
    expect(creates[1]).not.toHaveProperty('request_id')
  } finally {
    await shut(client, server)
  }
})

// Whoever closes it, an opened socket that never became ready fails its dial with one text, which
// names the closed connection the way the transport does.
test.each(['viewer', 'peer'] as const)('%s disconnect rejects an unfinished public protocol handshake', async closer => {
  const server = await listen()
  let peer: FixtureSocket | undefined
  server.on('connection', (socket: FixtureSocket) => { peer = socket })
  const client = new HermesGateway()
  const opened = transportOpened(client)
  const rejected = expect(client.connect(publicUrl(server))).rejects.toThrow('Hermes gateway connection closed before protocol readiness')

  try {
    await opened

    if (closer === 'viewer') { client.close() } else { peer?.terminate() }
    await rejected
  } finally {
    await shut(client, server)
  }
})

test('strips canonical-only attachments from prompt.submit on legacy dials while keeping submission_id and canonical attachments', async () => {
  const server = await listen()
  const submits: Record<string, unknown>[] = []
  let connection = 0
  server.on('connection', (socket: FixtureSocket) => {
    const canonical = ++connection === 1
    socket.on('message', bytes => {
      const frame = JSON.parse(bytes.toString())

      if (frame.method === 'prompt.submit') { submits.push(frame.params) }
      reply(socket, frame, frame.method === 'session.resume' ? snapshot : frame.method === 'prompt.submit'
        ? { admission_id: 'admission', ref: { session_id: 'chat' }, sequence: 1, status: 'queued', outcome: null, authority_epoch: 1, execution_generation: 1 }
        : {})
    })
    socket.send(readyFrame(canonical ? { session_authority: true } : {}))
  })
  const client = new HermesGateway()
  const url = publicUrl(server)
  const attachments = [{ path: '/profile/cache/images/upload_1.png', mime: 'image/png' }]

  try {
    await client.connect(url)
    await client.request('session.resume', { session_id: 'chat', profile: 'engineer' })
    await client.request('prompt.submit', { session_id: 'chat', text: 'canonical image', attachments })
    expect(submits[0]).toMatchObject({ attachments, text: 'canonical image' })

    client.close()
    await client.connect(url)
    expect(client.sessionWire).toBe('legacy')
    await client.request('prompt.submit', {
      session_id: 'chat', text: 'legacy image', submission_id: 'keep-for-4000-retry', attachments
    })
    expect(submits[1]).not.toHaveProperty('attachments')
    expect(submits[1]).toHaveProperty('submission_id', 'keep-for-4000-retry')
  } finally {
    await shut(client, server)
  }
})
