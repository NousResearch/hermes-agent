// @vitest-environment node
import type { ClientOrigin } from '@hermes/shared'
import { expect, test } from 'vitest'

import { type FixtureFrame, type FixtureSocket, listen, publicUrl, readyFrame, reply, shut } from '../../test/ws-gateway-fixture'
import { desktopClientOrigin, withDefaultDesktopOrigin } from '../canonical-protocol'
import { HermesGateway } from '../client'

const ORIGIN_REJECTION = 'invalid params for prompt.submit: client_origin: Extra inputs are not permitted'

function submits(frames: FixtureFrame[]): Record<string, unknown>[] {
  return frames.filter(frame => frame.method === 'prompt.submit').map(frame => frame.params)
}

test('legacy server rejecting client_origin retries once without it and latches for later sends', async () => {
  const server = await listen()
  const frames: FixtureFrame[] = []
  server.on('connection', (socket: FixtureSocket) => {
    socket.on('message', bytes => {
      const frame = JSON.parse(bytes.toString())
      frames.push(frame)
      if (frame.method === 'prompt.submit' && 'client_origin' in frame.params) {
        socket.send(JSON.stringify({
          jsonrpc: '2.0',
          id: frame.id,
          error: { code: 4000, message: ORIGIN_REJECTION }
        }))

        return
      }

      reply(socket, frame, frame.method === 'prompt.submit' ? { ok: true } : {})
    })
    socket.send(readyFrame({}))
  })
  const client = new HermesGateway()

  try {
    await client.connect(publicUrl(server))
    await expect(
      client.request('prompt.submit', { session_id: 's', text: 'hi', submission_id: 'u1' })
    ).resolves.toEqual({ ok: true })

    const first = submits(frames)

    expect(first).toHaveLength(2)
    expect(first[0]).toMatchObject({
      session_id: 's',
      text: 'hi',
      submission_id: 'u1',
      client_origin: { client_id: 'desktop', input_kind: 'text' }
    })
    expect(first[1]).toEqual({ session_id: 's', text: 'hi', submission_id: 'u1' })
    expect(first[1]).not.toHaveProperty('client_origin')

    // The latch remembers the server cannot accept the field: the next send omits it on the first wire call.
    await expect(
      client.request('prompt.submit', { session_id: 's', text: 'again', submission_id: 'u2' })
    ).resolves.toEqual({ ok: true })
    const after = submits(frames)

    expect(after).toHaveLength(3)
    expect(after[2]).toEqual({ session_id: 's', text: 'again', submission_id: 'u2' })
  } finally {
    await shut(client, server)
  }
})

test('a non-origin transport error neither strips client_origin nor latches', async () => {
  const server = await listen()
  const frames: FixtureFrame[] = []
  server.on('connection', (socket: FixtureSocket) => {
    socket.on('message', bytes => {
      const frame = JSON.parse(bytes.toString())
      frames.push(frame)
      if (frame.method === 'prompt.submit') {
        socket.send(JSON.stringify({
          jsonrpc: '2.0',
          id: frame.id,
          error: { code: 4009, message: 'session busy' }
        }))

        return
      }

      reply(socket, frame, {})
    })
    socket.send(readyFrame({}))
  })
  const client = new HermesGateway()

  try {
    await client.connect(publicUrl(server))
    await expect(
      client.request('prompt.submit', { session_id: 's', text: 'one', submission_id: 'u1' })
    ).rejects.toThrow('session busy')
    expect(submits(frames)).toHaveLength(1)

    await expect(
      client.request('prompt.submit', { session_id: 's', text: 'two', submission_id: 'u2' })
    ).rejects.toThrow('session busy')
    const all = submits(frames)

    expect(all).toHaveLength(2)
    expect(all[1]).toHaveProperty('client_origin', { client_id: 'desktop', input_kind: 'text' })
  } finally {
    await shut(client, server)
  }
})

test('a malformed client_origin validation error surfaces without stripping or latching', async () => {
  const server = await listen()
  const frames: FixtureFrame[] = []
  server.on('connection', (socket: FixtureSocket) => {
    socket.on('message', bytes => {
      const frame = JSON.parse(bytes.toString())
      frames.push(frame)
      if (frame.method === 'prompt.submit') {
        socket.send(JSON.stringify({
          jsonrpc: '2.0',
          id: frame.id,
          error: { code: 4000, message: 'invalid params for prompt.submit: client_origin: client_id failed format validation' }
        }))

        return
      }

      reply(socket, frame, {})
    })
    socket.send(readyFrame({}))
  })
  const client = new HermesGateway()

  try {
    await client.connect(publicUrl(server))
    await expect(
      client.request('prompt.submit', { session_id: 's', text: 'one', submission_id: 'u1' })
    ).rejects.toThrow('client_id failed format validation')
    expect(submits(frames)).toHaveLength(1)

    await expect(
      client.request('prompt.submit', { session_id: 's', text: 'two', submission_id: 'u2' })
    ).rejects.toThrow('client_id failed format validation')
    const all = submits(frames)

    expect(all).toHaveLength(2)
    expect(all[0]).toHaveProperty('client_origin', { client_id: 'desktop', input_kind: 'text' })
    expect(all[1]).toHaveProperty('client_origin', { client_id: 'desktop', input_kind: 'text' })
  } finally {
    await shut(client, server)
  }
})

test('desktopClientOrigin uses the shared generated ClientOrigin type', () => {
  const voice: ClientOrigin = desktopClientOrigin({ voiceTurn: true })
  const labelled: ClientOrigin = {
    ...withDefaultDesktopOrigin('prompt.submit', { session_id: 's', text: 'hi' }).client_origin as ClientOrigin,
    device_label: 'phone'
  }

  expect(voice).toEqual({ client_id: 'desktop', input_kind: 'voice' })
  expect(labelled).toEqual({ client_id: 'desktop', input_kind: 'text', device_label: 'phone' })
})
