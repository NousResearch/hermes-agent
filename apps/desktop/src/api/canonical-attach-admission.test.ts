// @vitest-environment node
import { expect, test } from 'vitest'

import {
  type FixtureFrame,
  type FixtureSocket,
  listen,
  publicUrl,
  readyFrame,
  reply,
  shut
} from '../test/ws-gateway-fixture'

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
  { method: 'prompt.background', params: { text: 'run the suite' }, result: { task_id: 'bg-1' } },
  { method: 'preview.restart', params: { url: 'http://127.0.0.1:5173/' }, result: { task_id: 'preview-1' } }
] as const

// A fake owner whose session.resume answers `owner` (a stored transcript segment resumes as its
// logical owner under another id) and records every non-handshake frame.
const fakeOwner = async (method: string, result: unknown, owner: string) => {
  const server = await listen()
  const frames: FixtureFrame[] = []
  const state: { connection: number; socket?: FixtureSocket } = { connection: 0 }
  server.on('connection', (socket: FixtureSocket) => {
    const dial = ++state.connection
    state.socket = socket

    socket.on('message', bytes => {
      const frame: FixtureFrame = JSON.parse(bytes.toString())

      if (frame.method !== 'client.capabilities') {
        frames.push(frame)
      }

      if (frame.method === 'session.resume') {
        reply(socket, frame, {
          session_id: owner,
          stored_session_id: frame.params.session_id,
          revision: 2,
          execution_generation: 7,
          authority_epoch: 1,
          replay_epoch: `${dial}`,
          last_sequence: 0,
          subscription_id: `${dial}`,
          running: true,
          message_count: 0,
          messages: [],
          pending: [],
          prompts: [],
          info: { profile_name: 'alpha', desktop_protocol: 'hermes-gateway-v1' }
        })
      } else if (frame.method === method) {
        reply(socket, frame, result)
      } else {
        reply(socket, frame)
      }
    })
    socket.send(readyFrame())
  })

  return {
    server,
    frames,
    state,
    sent: () => frames.filter(frame => frame.method === method || frame.method === 'session.resume')
  }
}

test.each(verbs)('$method resumes the session on this socket first', async ({ method, params, result }) => {
  const { server, frames, state, sent } = await fakeOwner(method, result, 'same')
  const client = new HermesGateway()
  const url = publicUrl(server)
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
    expect(state.connection).toBe(2)
    expect(sent().map(frame => frame.method)).toEqual(['session.resume', method])
  } finally {
    await shut(client, server)
  }
})

// The subscription is keyed by the owner id the resume returned, not the segment id the caller named.
test('a segment id is sent as the owner id its resume returned, once per socket', async () => {
  const image = { content_base64: 'aGk=', filename: 'shot.png' }
  const { server, frames, sent } = await fakeOwner('image.attach_bytes', staged, 'local-owner')
  const client = new HermesGateway()
  const url = publicUrl(server)
  const send = () => client.request('image.attach_bytes', { session_id: 'segment-2', profile: 'alpha', ...image })

  try {
    await client.connect(url)
    await expect(send()).resolves.toEqual(staged)
    expect(sent().map(frame => [frame.method, frame.params.session_id])).toEqual([
      ['session.resume', 'segment-2'],
      ['image.attach_bytes', 'local-owner']
    ])

    frames.length = 0
    await expect(send()).resolves.toEqual(staged)
    expect(sent().map(frame => [frame.method, frame.params.session_id])).toEqual([
      ['image.attach_bytes', 'local-owner']
    ])

    // The mapping is this socket's: a redial resumes the segment again.
    client.close()
    await client.connect(url)
    frames.length = 0
    await expect(send()).resolves.toEqual(staged)
    expect(sent().map(frame => [frame.method, frame.params.session_id])).toEqual([
      ['session.resume', 'segment-2'],
      ['image.attach_bytes', 'local-owner']
    ])
  } finally {
    await shut(client, server)
  }
})

// The gateway parks every subscription an archived chat had (gateway/session_viewer_close.py park_viewers)
// until it is resumed. Its id is no longer attached here, so using the reopened chat resumes it on this socket first.
test('an archived chat is resumed again before its next request', async () => {
  const image = { content_base64: 'aGk=', filename: 'shot.png' }
  const { server, frames, sent, state } = await fakeOwner('image.attach_bytes', staged, 'local-owner')
  const client = new HermesGateway()
  const updated: unknown[] = []
  client.onEvent(event => {
    if ((event.type as string) === 'session.updated') {
      updated.push(event.payload)
    }
  })

  const send = (session_id: string) => client.request('image.attach_bytes', { session_id, profile: 'alpha', ...image })

  const update = async (archived: boolean) => {
    const seen = updated.length
    state.socket!.send(
      JSON.stringify({
        jsonrpc: '2.0',
        method: 'event',
        params: {
          type: 'session.updated',
          session_id: 'local-owner',
          replay_epoch: '1',
          seq: seen + 1,
          payload: { session_id: 'local-owner', operation: 'sidebar', archived }
        }
      })
    )
    await expect.poll(() => updated.length).toBe(seen + 1)
    frames.length = 0
  }

  try {
    await client.connect(publicUrl(server))
    await send('segment-2')
    await update(false)
    await send('segment-2')
    expect(sent().map(frame => frame.method)).toEqual(['image.attach_bytes'])

    for (const id of ['segment-2', 'local-owner']) {
      await update(true)
      await send(id)
      expect(sent().map(frame => frame.method)).toEqual(['session.resume', 'image.attach_bytes'])
    }
  } finally {
    await shut(client, server)
  }
})

// Right-clicking a sidebar row ("Fork this session" / "Move to project") or branching a segment id
// resumes the parent first. The authority returns the logical owner id and caches revision/generation
// under that owner, so the follow-up canonical mutation must address the owner id — not the segment.
const parentMutations = [
  {
    method: 'session.branch_stored',
    params: { cols: 96, source: 'desktop', parent_session_id: 'segment-2' },
    operation: 'branch',
    payload: {},
    replyBody: {
      session_id: 'local-owner',
      revision: 3,
      operation: 'branch',
      branched_session_id: 'child-1',
      copied_messages: 4
    }
  },
  {
    method: 'session.branch_whole',
    params: { session_id: 'segment-2' },
    operation: 'branch',
    payload: {},
    replyBody: {
      session_id: 'local-owner',
      revision: 3,
      operation: 'branch',
      branched_session_id: 'child-1',
      copied_messages: 4
    }
  },
  {
    method: 'session.branch',
    params: { session_id: 'segment-2', through_message_id: 41 },
    operation: 'branch',
    payload: { through_message_id: 41 },
    replyBody: {
      session_id: 'local-owner',
      revision: 3,
      operation: 'branch',
      branched_session_id: 'child-1',
      copied_messages: 2
    }
  },
  {
    method: 'session.workspace.move',
    params: { session_key: 'segment-2', cwd: '/work' },
    operation: 'workspace',
    payload: { cwd: '/work' },
    replyBody: { session_id: 'local-owner', revision: 3, operation: 'workspace', cwd: '/work' }
  }
] as const

test.each(parentMutations)(
  '$method rewrites a resumed segment id to its logical owner before preparing the mutation',
  async ({ method, params, operation, payload, replyBody }) => {
    const { server, frames, sent } = await fakeOwner('session.mutate', replyBody, 'local-owner')
    const client = new HermesGateway()
    const url = publicUrl(server)
    const send = () => client.request(method, { profile: 'alpha', ...params })

    try {
      await client.connect(url)
      await expect(send()).resolves.toMatchObject(operation === 'branch' ? { session_id: 'child-1' } : { ok: true })
      expect(sent().map(frame => [frame.method, frame.params.session_id])).toEqual([
        ['session.resume', 'segment-2'],
        ['session.mutate', 'local-owner']
      ])
      expect(sent()[1].params).toMatchObject({
        session_id: 'local-owner',
        profile: 'alpha',
        operation,
        payload,
        expected_revision: 2,
        expected_generation: 7
      })

      // Already attached on this socket: a second call skips session.resume and still addresses the owner.
      frames.length = 0
      await expect(send()).resolves.toMatchObject(operation === 'branch' ? { session_id: 'child-1' } : { ok: true })
      expect(sent().map(frame => [frame.method, frame.params.session_id])).toEqual([['session.mutate', 'local-owner']])

      // Redial clears socket attachments: resumes the segment again and rewrites to the owner.
      client.close()
      await client.connect(url)
      frames.length = 0
      await expect(send()).resolves.toMatchObject(operation === 'branch' ? { session_id: 'child-1' } : { ok: true })
      expect(sent().map(frame => [frame.method, frame.params.session_id])).toEqual([
        ['session.resume', 'segment-2'],
        ['session.mutate', 'local-owner']
      ])
    } finally {
      await shut(client, server)
    }
  }
)

test('session.branch_stored on a segment id resolves an implicit named launch profile and caches both routes', async () => {
  const replyBody = {
    session_id: 'local-owner',
    revision: 3,
    operation: 'branch',
    branched_session_id: 'child-1',
    copied_messages: 4
  }
  const { server, frames, sent } = await fakeOwner('session.mutate', replyBody, 'local-owner')
  const client = new HermesGateway()

  try {
    await client.connect(publicUrl(server))
    await expect(
      client.request('session.branch_stored', { cols: 96, source: 'desktop', parent_session_id: 'segment-2' })
    ).resolves.toMatchObject({ session_id: 'child-1', stored_session_id: 'child-1' })
    expect(sent().map(frame => [frame.method, frame.params.session_id, frame.params.profile])).toEqual([
      ['session.resume', 'segment-2', undefined],
      ['session.mutate', 'local-owner', 'alpha']
    ])

    // Follow-up naming the resolved profile directly reuses the owner mapping without re-resuming.
    frames.length = 0
    await expect(
      client.request('session.branch_stored', {
        cols: 96,
        source: 'desktop',
        parent_session_id: 'segment-2',
        profile: 'alpha'
      })
    ).resolves.toMatchObject({ session_id: 'child-1' })
    expect(sent().map(frame => [frame.method, frame.params.session_id, frame.params.profile])).toEqual([
      ['session.mutate', 'local-owner', 'alpha']
    ])
  } finally {
    await shut(client, server)
  }
})

// A fake multi-profile server whose launch profile is `alpha` and where `segment-2` exists in
// both `alpha` (`alpha-owner`, revision 2) and explicit `default` (`default-owner`, revision 5).
const fakeMultiProfileOwner = async () => {
  const server = await listen()
  const frames: FixtureFrame[] = []
  server.on('connection', (socket: FixtureSocket) => {
    socket.on('message', bytes => {
      const frame: FixtureFrame = JSON.parse(bytes.toString())

      if (frame.method !== 'client.capabilities') {
        frames.push(frame)
      }

      if (frame.method === 'session.resume') {
        const isDefault = frame.params.profile === 'default'
        const owner = isDefault ? 'default-owner' : 'alpha-owner'
        const profileName = isDefault ? 'default' : 'alpha'

        reply(socket, frame, {
          session_id: owner,
          stored_session_id: frame.params.session_id,
          revision: isDefault ? 5 : 2,
          execution_generation: isDefault ? 9 : 7,
          authority_epoch: 1,
          replay_epoch: isDefault ? 'r-default' : 'r-alpha',
          last_sequence: 0,
          subscription_id: isDefault ? 'sub-default' : 'sub-alpha',
          running: false,
          message_count: 0,
          messages: [],
          pending: [],
          prompts: [],
          info: { profile_name: profileName, desktop_protocol: 'hermes-gateway-v1' }
        })
      } else if (frame.method === 'session.mutate') {
        const operation = String(frame.params.operation ?? '')
        const owner = String(frame.params.session_id ?? '')
        const isDefault = owner === 'default-owner'

        reply(
          socket,
          frame,
          operation === 'branch'
            ? {
                session_id: owner,
                revision: isDefault ? 6 : 3,
                operation: 'branch',
                branched_session_id: isDefault ? 'default-child' : 'alpha-child',
                copied_messages: 2
              }
            : { session_id: owner, revision: isDefault ? 6 : 3, operation, cwd: '/work' }
        )
      } else {
        reply(socket, frame)
      }
    })
    socket.send(readyFrame())
  })

  return {
    server,
    frames,
    sent: () => frames.filter(frame => frame.method === 'session.mutate' || frame.method === 'session.resume')
  }
}

test.each(parentMutations)(
  '$method keeps omitted launch-profile and explicit default segment mappings isolated in both orders',
  async ({ method, params, operation }) => {
    // Order 1: omitted profile -> explicit 'default' -> omitted profile
    const first = await fakeMultiProfileOwner()
    const client1 = new HermesGateway()

    try {
      await client1.connect(publicUrl(first.server))
      await expect(client1.request(method, { ...params })).resolves.toMatchObject(
        operation === 'branch' ? { session_id: 'alpha-child' } : { ok: true }
      )
      await expect(client1.request(method, { ...params, profile: 'default' })).resolves.toMatchObject(
        operation === 'branch' ? { session_id: 'default-child' } : { ok: true }
      )
      await expect(client1.request(method, { ...params })).resolves.toMatchObject(
        operation === 'branch' ? { session_id: 'alpha-child' } : { ok: true }
      )
      expect(first.sent().map(frame => [frame.method, frame.params.session_id, frame.params.profile])).toEqual([
        ['session.resume', 'segment-2', undefined],
        ['session.mutate', 'alpha-owner', 'alpha'],
        ['session.resume', 'segment-2', 'default'],
        ['session.mutate', 'default-owner', 'default'],
        ['session.mutate', 'alpha-owner', 'alpha']
      ])
    } finally {
      await shut(client1, first.server)
    }

    // Order 2: explicit 'default' -> omitted profile
    const second = await fakeMultiProfileOwner()
    const client2 = new HermesGateway()

    try {
      await client2.connect(publicUrl(second.server))
      await expect(client2.request(method, { ...params, profile: 'default' })).resolves.toMatchObject(
        operation === 'branch' ? { session_id: 'default-child' } : { ok: true }
      )
      await expect(client2.request(method, { ...params })).resolves.toMatchObject(
        operation === 'branch' ? { session_id: 'alpha-child' } : { ok: true }
      )
      expect(second.sent().map(frame => [frame.method, frame.params.session_id, frame.params.profile])).toEqual([
        ['session.resume', 'segment-2', 'default'],
        ['session.mutate', 'default-owner', 'default'],
        ['session.resume', 'segment-2', undefined],
        ['session.mutate', 'alpha-owner', 'alpha']
      ])
    } finally {
      await shut(client2, second.server)
    }
  }
)

test('omitted launch-profile and explicit default stay isolated when one profile keeps owner === requested', async () => {
  const runScenario = async (
    alphaOwner: string,
    defaultOwner: string,
    order: Array<{ profile?: string; expectedOwner: string; expectedProfile: string; expectedRevision: number }>
  ) => {
    const server = await listen()
    const frames: FixtureFrame[] = []
    server.on('connection', (socket: FixtureSocket) => {
      socket.on('message', bytes => {
        const frame: FixtureFrame = JSON.parse(bytes.toString())

        if (frame.method !== 'client.capabilities') {
          frames.push(frame)
        }

        if (frame.method === 'session.resume') {
          const isDefault = frame.params.profile === 'default'
          const owner = isDefault ? defaultOwner : alphaOwner
          reply(socket, frame, {
            session_id: owner,
            stored_session_id: frame.params.session_id,
            revision: isDefault ? 5 : 2,
            execution_generation: isDefault ? 9 : 7,
            authority_epoch: 1,
            replay_epoch: isDefault ? 'r-default' : 'r-alpha',
            last_sequence: 0,
            subscription_id: isDefault ? 'sub-default' : 'sub-alpha',
            running: false,
            message_count: 0,
            messages: [],
            pending: [],
            prompts: [],
            info: { profile_name: isDefault ? 'default' : 'alpha', desktop_protocol: 'hermes-gateway-v1' }
          })
        } else if (frame.method === 'session.mutate') {
          const owner = String(frame.params.session_id ?? '')
          const isDefault = frame.params.profile === 'default'
          reply(socket, frame, {
            session_id: owner,
            revision: isDefault ? 6 : 3,
            operation: 'branch',
            branched_session_id: isDefault ? 'default-child' : 'alpha-child',
            copied_messages: 2
          })
        } else {
          reply(socket, frame)
        }
      })
      socket.send(readyFrame())
    })

    const client = new HermesGateway()
    const relevant = () =>
      frames.filter(frame => frame.method === 'session.mutate' || frame.method === 'session.resume')

    try {
      await client.connect(publicUrl(server))

      for (const step of order) {
        frames.length = 0
        await expect(
          client.request('session.branch_stored', {
            cols: 96,
            source: 'desktop',
            parent_session_id: 'segment-2',
            ...(step.profile ? { profile: step.profile } : {})
          })
        ).resolves.toMatchObject({
          session_id: step.expectedProfile === 'default' ? 'default-child' : 'alpha-child'
        })
        expect(relevant().map(frame => [frame.method, frame.params.session_id, frame.params.profile])).toEqual([
          ['session.resume', 'segment-2', step.profile],
          ['session.mutate', step.expectedOwner, step.expectedProfile]
        ])
        expect(relevant()[1].params).toMatchObject({ expected_revision: step.expectedRevision })
      }
    } finally {
      await shut(client, server)
    }
  }

  // Explicit 'default' keeps owner === requested ('segment-2'): subsequent omitted-profile call must still resume alpha.
  await runScenario('alpha-owner', 'segment-2', [
    { profile: 'default', expectedOwner: 'segment-2', expectedProfile: 'default', expectedRevision: 5 },
    { profile: undefined, expectedOwner: 'alpha-owner', expectedProfile: 'alpha', expectedRevision: 2 }
  ])

  // Omitted-profile keeps owner === requested ('segment-2') on alpha: subsequent explicit 'default' call must not alias to alpha.
  await runScenario('segment-2', 'default-owner', [
    { profile: undefined, expectedOwner: 'segment-2', expectedProfile: 'alpha', expectedRevision: 2 },
    { profile: 'default', expectedOwner: 'default-owner', expectedProfile: 'default', expectedRevision: 5 }
  ])
})
