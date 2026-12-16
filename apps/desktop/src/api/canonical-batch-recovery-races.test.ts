// @vitest-environment node
import type { ServerRequest } from '@hermes/shared'
import { expect, test } from 'vitest'

import { handleLifecycleEvent } from '@/app/session/hooks/use-message-stream/gateway-event/lifecycle'
import type { GatewayEventContext } from '@/app/session/hooks/use-message-stream/gateway-event/types'
import { primaryResumeParams } from '@/app/session/hooks/use-session-actions/resume-owner'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $sessionResumeRequest, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'

import { canonicalOwnerProfile } from './canonical-protocol'
import { HermesGateway } from './client'

const identity = { profile_id: '/profiles/work', authority_epoch: 1, stream_id: 'stream', execution_generation: 1 }
const batch = {
  request_id: 'srq-b',
  identity,
  questions: [
    { qid: 'q0', question: 'Colour?', choices: ['red', 'blue'], multi_select: true },
    { qid: 'q1', question: 'Size?', multi_select: false }
  ],
  answers: {},
  replayed: false
}

async function fixture(
  run: (f: any) => Promise<void>,
  {
    attach = true,
    renderer = true,
    folded = false,
    projection = true,
    failSelectedFold = false,
    snapshotGap = false,
    ownerProfile = 'work'
  } = {}
) {
  const ws = 'ws'
  const { WebSocketServer } = await import(ws)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const calls: any[] = []
  const cards: ServerRequest[] = []
  const events: any[] = []
  let socket: any
  let snapshots: any[] = []
  let watermark = 0
  let registryWatermark: any = undefined
  let delay: (() => void) | undefined
  let mutationReply: any = undefined
  let rawBeforeSelection = false
  const replayEvents: any[] = []
  const heldLiveEvents: any[] = []
  server.on('connection', (s: any) => {
    socket = s
    let projected = false
    const attached = new Set<string>()
    const capabilities = { canonical_clarify_batch: true, canonical_clarify_projection_v1: projection }
    const foldedReply = (replay: boolean) => ({
      capabilities_result: capabilities,
      open_requests:
        replay && !projected && rawBeforeSelection
          ? [{ id: batch.request_id, method: 'clarify', params: { session_id: 's', questions: batch.questions } }]
          : [],
      per_session_replay: replay
        ? [
            {
              session_id: 's',
              replay_epoch: 'epoch',
              events: replayEvents,
              ...(projected
                ? {
                    clarify_batches: attached.has(ownerProfile) ? snapshots : [],
                    clarify_batch_watermark: registryWatermark
                  }
                : {})
            }
          ]
        : []
    })
    const replyFallbackReplay = (params: any, reply: (result: any) => void) => {
      const eligible =
        !snapshotGap && params.session_id === 's' && params.profile === ownerProfile && params.replay_epoch === 'epoch'
      reply({
        events: eligible ? replayEvents : [],
        latest_seq: 2,
        open_requests: [],
        replay_epoch: snapshotGap ? 'new-epoch' : 'epoch',
        snapshot_required: !eligible,
        ...(projected && eligible
          ? { clarify_batches: attached.has(ownerProfile) ? snapshots : [], clarify_batch_watermark: registryWatermark }
          : {})
      })
    }
    const replySession = (f: any, reply: (result: any) => void) => {
      const profile = f.params.profile
      if (f.method === 'session.resume' && f.params.session_id === 's') {
        attached.add(profile)
        if (projected && profile === ownerProfile) {
          for (const params of heldLiveEvents.splice(0)) {
            s.send(JSON.stringify({ jsonrpc: '2.0', method: 'event', params }))
          }
        }
      }
      const result = {
        session_id: 's',
        revision: 1,
        execution_generation: 1,
        replay_epoch: profile === 'beta' ? 'beta-epoch' : snapshotGap && snapshots.length ? 'new-epoch' : 'epoch',
        last_sequence: watermark,
        clarify_batch_watermark: registryWatermark,
        info: {
          profile_id: profile === 'beta' ? '/profiles/beta' : '/profiles/work',
          profile_name: profile === 'beta' ? 'beta' : ownerProfile
        },
        prompts: [],
        ...(projected ? { clarify_batches: attached.has(profile) ? snapshots : [] } : {})
      }
      if (delay) {
        const keep = delay
        delay = () => {
          reply(result)
          keep()
        }
        return
      }
      reply(result)
    }
    s.send(
      JSON.stringify({
        jsonrpc: '2.0',
        method: 'event',
        params: { type: 'gateway.ready', payload: { session_authority: true, resumed_handshake: folded } }
      })
    )
    s.on('message', (bytes: Buffer) => {
      const f = JSON.parse(bytes.toString())
      if (!f.method) {
        return
      }
      calls.push(f)
      const reply = (result: any) => s.send(JSON.stringify({ jsonrpc: '2.0', id: f.id, result }))
      if (f.method === 'client.capabilities') {
        projected ||= f.params.canonical_clarify_projection_v1 === true
        return reply(capabilities)
      }
      if (f.method === 'client.hello') {
        if (failSelectedFold && projected && f.params.watermarks.s) {
          return s.send(
            JSON.stringify({ jsonrpc: '2.0', id: f.id, error: { code: -32603, message: 'Fold unavailable' } })
          )
        }
        return reply(foldedReply(Boolean(f.params.watermarks.s)))
      }
      if (failSelectedFold && f.method === 'session.events.since') {
        return replyFallbackReplay(f.params, reply)
      }
      if (f.method === 'session.resume' || f.method === 'session.events.since') {
        return replySession(f, reply)
      }
      if (mutationReply !== undefined) {
        return reply(mutationReply)
      }
      return reply(f.method === 'clarify.batch.lock' ? { status: 'ok', remaining: ['q1'] } : { status: 'ok' })
    })
  })
  const client = new HermesGateway()
  if (renderer) {
    client.onRequest(r => {
      cards.push(r)
      return true
    })
  }
  client.onAny(e => events.push(e))
  try {
    await client.connect(`ws://127.0.0.1:${(server.address() as any).port}/api/ws`)
    await client.waitForCapabilities()
    if (attach) {
      await client.request('session.resume', { session_id: 's', profile: ownerProfile })
    }
    await run({
      client,
      calls,
      cards,
      events,
      watermark: (value: number) => {
        watermark = value
      },
      registryWatermark: (value: any) => {
        registryWatermark = value
      },
      rawBatch: () =>
        socket.send(
          JSON.stringify({
            jsonrpc: '2.0',
            id: batch.request_id,
            method: 'clarify',
            params: { session_id: 's', questions: batch.questions }
          })
        ),
      emit: (type: string, payload: any, generation = 1, seq = 1, epoch = 'epoch') =>
        socket.send(
          JSON.stringify({
            jsonrpc: '2.0',
            method: 'event',
            params: { type, session_id: 's', replay_epoch: epoch, execution_generation: generation, seq, payload }
          })
        ),
      snapshot: (value: any[]) => {
        snapshots = value
      },
      reply: (value: any) => {
        mutationReply = value
      },
      foldedReplay: (events: any[], raw: boolean, held: any[]) => {
        replayEvents.push(...events)
        rawBeforeSelection = raw
        heldLiveEvents.push(...held)
      },
      reconnect: async (resume = true) => {
        client.close()
        await client.connect(`ws://127.0.0.1:${(server.address() as any).port}/api/ws`)
        await client.waitForCapabilities()
        if (resume) {
          await client.request('session.resume', { session_id: 's', profile: ownerProfile })
        }
      },
      hold: () => {
        delay = () => {}
      },
      release: () => delay?.()
    })
  } finally {
    client.close()
    for (const s of server.clients) {
      s.terminate()
    }
    await new Promise<void>(r => server.close(() => r()))
  }
}

test.each([false, true])(
  'folded reconnect selects projection then attaches to recover one card (legacy handles: %s)',
  raw =>
    fixture(
      async f => {
        f.emit('message.delta', { text: 'fixture' }, 1, 1)
        await expect.poll(() => f.client.getSeqWatermarks().s).toBe(1)
        f.registryWatermark({ replay_epoch: 'epoch', last_sequence: 20 })
        f.snapshot([{ ...batch, replayed: true, answers: { q0: 'red' } }])
        f.foldedReplay(
          [
            {
              type: 'clarify.batch.request',
              session_id: 's',
              replay_epoch: 'epoch',
              execution_generation: 1,
              seq: 19,
              payload: { ...batch, request_id: 'already-closed' }
            }
          ],
          raw,
          [
            {
              type: 'clarify.batch.request',
              session_id: 's',
              replay_epoch: 'epoch',
              execution_generation: 1,
              seq: 20,
              payload: batch
            }
          ]
        )
        const before = f.calls.length
        f.hold()
        await f.reconnect(false)
        await expect.poll(() => f.calls.slice(before).filter((c: any) => c.method === 'session.resume').length).toBe(1)
        expect(f.cards).toHaveLength(0)
        const reconnectCalls = f.calls.slice(before)
        const selection = reconnectCalls.findIndex((c: any) => c.params?.canonical_clarify_projection_v1 === true)
        const resume = reconnectCalls.findIndex((c: any) => c.method === 'session.resume')
        expect(selection).toBeGreaterThan(0)
        expect(resume).toBeGreaterThan(selection)
        expect(reconnectCalls[resume].params).toMatchObject({ session_id: 's', profile: 'work', omit_messages: true })
        f.release()
        await expect.poll(() => f.cards.length).toBe(1)
        expect(f.cards[0]).toMatchObject({
          id: expect.stringMatching(/^canonical-batch:/),
          replayed: true,
          params: { answers: { q0: 'red' } }
        })
      },
      { folded: true }
    )
)

test('failed post-selection hello falls back to event replay then attaches to recover one clarification card', () =>
  fixture(
    async f => {
      f.emit('message.delta', { text: 'before disconnect' })
      await expect.poll(() => f.client.getSeqWatermarks().s).toBe(1)
      f.registryWatermark({ replay_epoch: 'epoch', last_sequence: 2 })
      f.snapshot([{ ...batch, replayed: true, answers: { q0: 'red' } }])
      f.foldedReplay(
        [{ type: 'message.delta', session_id: 's', replay_epoch: 'epoch', seq: 2, payload: { text: 'while offline' } }],
        true,
        []
      )
      const before = f.calls.length
      f.hold()
      await f.reconnect(false)
      await expect.poll(() => f.client.getSeqWatermarks().s).toBe(2)
      expect(f.cards).toHaveLength(0)
      await expect
        .poll(() => f.calls.slice(before).map((call: any) => call.method))
        .toEqual(['client.hello', 'client.capabilities', 'client.hello', 'session.events.since', 'session.resume'])
      const [hello, selection, retry, replay, resume] = f.calls.slice(before)

      expect(hello.params).toMatchObject({ watermarks: { s: 1 }, session_profiles: { s: 'work' } })
      expect(selection.params).toEqual({ canonical_clarify_projection_v1: true })
      expect(retry.params).toEqual(hello.params)
      expect(replay.params).toMatchObject({ session_id: 's', profile: 'work', replay_epoch: 'epoch', last_seen: 1 })
      expect(resume.params).toMatchObject({ session_id: 's', profile: 'work', omit_messages: true })
      f.release()
      await expect.poll(() => f.cards.length).toBe(1)
      expect(f.cards[0]).toMatchObject({
        id: expect.stringMatching(/^canonical-batch:/),
        replayed: true,
        params: { answers: { q0: 'red' } }
      })
      expect(f.calls.slice(before).filter((call: any) => call.method === 'session.resume')).toHaveLength(1)
    },
    { folded: true, failSelectedFold: true }
  ))

test.each([
  { viewer: 'visible', ownerProfile: 'default' },
  { viewer: 'visible', ownerProfile: 'work' },
  { viewer: 'background', ownerProfile: 'work' },
  { viewer: 'off route', ownerProfile: 'work' },
  { viewer: 'different owner', ownerProfile: 'work' }
])(
  'a per-session replay gap recovers the batch with exactly one scoped resume ($viewer, $ownerProfile)',
  ({ viewer, ownerProfile }) =>
    fixture(
      async f => {
        f.emit('message.delta', { text: 'before disconnect' })
        await expect.poll(() => f.client.getSeqWatermarks().s).toBe(1)
        f.registryWatermark({ replay_epoch: 'new-epoch', last_sequence: 2 })
        f.snapshot([{ ...batch, replayed: true, answers: { q0: 'red' } }])

        setSessionOwnerHint('s', {
          connectionId: 'remote',
          mode: 'remote',
          profile: viewer === 'different owner' ? 'beta' : ownerProfile
        })
        const offStore = $sessionResumeRequest.listen(request => {
          if (request?.authoritativeSnapshot && viewer !== 'off route') {
            // Model the pane's deferred effect using its real request atom and wire params.
            void Promise.resolve().then(() =>
              f.client.request('session.resume',
                primaryResumeParams(request.sessionId, false, request.authoritativeSnapshot, request.ownerRoute?.profile))
            )
          }
        })
        const offEvent = f.client.onEvent((event: GatewayEventContext['event']) => {
          if (event.type === 'session.replay_gap') {
            handleLifecycleEvent({
              deps: {
                activeSessionIdRef: { current: viewer === 'background' ? 'another' : 's' },
                canResumeReplayGap: id => viewer !== 'off route' && id === 's',
                sessionStateByRuntimeIdRef: { current: new Map([['s', createClientSessionState('s')]]) }
              },
              event: { ...event, connectionId: 'remote', profile: canonicalOwnerProfile(event) ?? 'default' }
            } as GatewayEventContext)
          }
        })
        try {
          const before = f.calls.length
          await f.reconnect(false)
          await expect.poll(() => f.cards.length).toBe(1)
          const reconnectCalls = f.calls.slice(before)
          expect(reconnectCalls.map((call: any) => call.method)).toEqual([
            'client.hello', 'client.capabilities', 'client.hello', 'session.events.since', 'session.resume'
          ])
          expect(reconnectCalls[3].params).toMatchObject({ session_id: 's', profile: ownerProfile, replay_epoch: 'epoch' })
          expect(reconnectCalls[4].params).toMatchObject({
            session_id: 's',
            profile: ownerProfile,
            defer_history: viewer !== 'visible',
            omit_messages: viewer !== 'visible'
          })
          expect($sessionResumeRequest.get()?.authoritativeSnapshot ?? false).toBe(viewer === 'visible' || viewer === 'off route')
          expect(f.cards[0]).toMatchObject({ replayed: true, params: { answers: { q0: 'red' } } })
        } finally {
          offEvent()
          offStore()
          $sessionResumeRequest.set(null)
          _resetSessionOwnerHintsForTests()
        }
      },
      { folded: true, failSelectedFold: true, snapshotGap: true, ownerProfile }
    )
)

test('initial attach drains only openings beyond the registry watermark', () =>
  fixture(
    async f => {
      f.registryWatermark({ replay_epoch: 'epoch', last_sequence: 20 })
      f.hold()
      const attach = f.client.request('session.resume', { session_id: 's', profile: 'work' })
      await expect.poll(() => f.calls.some((c: any) => c.method === 'session.resume')).toBe(true)
      f.emit('clarify.batch.request', { ...batch, request_id: 'already-closed' }, 1, 19)
      f.emit('clarify.batch.request', batch, 1, 21)
      await expect.poll(() => f.client.getSeqWatermarks().s).toBe(21)
      expect(f.cards).toHaveLength(0)
      f.release()
      await attach
      expect(f.cards).toHaveLength(1)
      expect(f.cards[0]).toMatchObject({ replayed: false })
    },
    { attach: false }
  ))

test('an identity-bearing cancellation keeps the native RPC ID for a raw recipient', () =>
  fixture(
    async f => {
      f.rawBatch()
      await expect.poll(() => f.cards[0]?.id).toBe(batch.request_id)
      f.emit('request.cancel', { id: batch.request_id, method: 'clarify', reason: 'resolved', identity })
      await expect.poll(() => f.events.find((e: any) => e.type === 'request.cancel')?.payload.id).toBe(f.cards[0].id)
    },
    { projection: false }
  ))

test('cancellation before a projected card exists tombstones stale recovery without inventing a local ID', () =>
  fixture(async f => {
    f.snapshot([{ ...batch, replayed: true }])
    f.hold()
    const read = f.client.request('session.resume', { session_id: 's', profile: 'work' })
    try {
      await expect.poll(() => f.calls.filter((c: any) => c.method === 'session.resume').length).toBe(2)
      f.emit('request.cancel', { id: batch.request_id, method: 'clarify', reason: 'resolved', identity })
      await expect.poll(() => f.events.some((e: any) => e.type === 'request.cancel')).toBe(true)
    } finally {
      f.release()
      await read
    }
    expect(f.cards).toHaveLength(0)
    expect(f.events.find((e: any) => e.type === 'request.cancel').payload.id).toBe(batch.request_id)
  }))

test('a cancellation queued during first attach prevents stale snapshot delivery', () =>
  fixture(
    async f => {
      f.snapshot([{ ...batch, replayed: true }])
      f.hold()
      const read = f.client.request('session.resume', { session_id: 's', profile: 'work' })
      try {
        await expect.poll(() => f.calls.some((c: any) => c.method === 'session.resume')).toBe(true)
        f.emit('request.cancel', { id: batch.request_id, method: 'clarify', reason: 'resolved', identity })
        await expect.poll(() => f.client.getSeqWatermarks().s).toBe(1)
      } finally {
        f.release()
        await read
      }
      expect(f.cards).toHaveLength(0)
    },
    { attach: false }
  ))

test('a projected viewer without a renderer declines with the exact batch identity', () =>
  fixture(
    async f => {
      f.emit('clarify.batch.request', batch)
      const responses = () => f.calls.filter((c: any) => c.method === 'clarify.batch.respond')
      await expect.poll(() => responses().length).toBe(1)
      expect(responses()[0].params).toEqual({
        session_id: 's',
        profile: 'work',
        request_id: batch.request_id,
        identity,
        result: { answers: {}, outcome: 'declined' }
      })

      // The ACK records one recipient's decline, but another viewer can still
      // hold the batch open. A new socket that receives it is a new recipient.
      await expect.poll(() => f.events.some((e: any) => e.type === 'request.cancel')).toBe(true)
      f.snapshot([{ ...batch, replayed: true }])
      await f.reconnect()
      await expect.poll(() => responses().length).toBe(2)
      expect(responses()[1].params).toEqual(responses()[0].params)
    },
    { renderer: false }
  ))

test('review: an opening newer than the authoritative snapshot is fresh', async () =>
  fixture(async f => {
    f.watermark(20)
    await f.client.request('session.resume', { session_id: 's', profile: 'work' })
    f.emit('clarify.batch.request', batch, 1, 21)
    await expect.poll(() => f.cards.length).toBe(1)
    expect(f.cards[0].replayed).toBe(false)
  }))

test('review: live/snapshot overlap is one silent restored card', async () =>
  fixture(async f => {
    f.watermark(20)
    f.snapshot([{ ...batch, replayed: true, answers: { q0: 'red' } }])
    await f.client.request('session.resume', { session_id: 's', profile: 'work' })
    f.emit('clarify.batch.request', batch, 1, 19)
    await new Promise(r => setTimeout(r, 60))
    expect(f.cards).toHaveLength(1)
    expect(f.cards[0].replayed).toBe(true)
    expect(f.cards[0].params.answers).toEqual({ q0: 'red' })
  }))

test('review: authoritative empty snapshot fences a queued older opening before cancellation arrives', async () =>
  fixture(async f => {
    f.watermark(20)
    f.snapshot([])
    await f.client.request('session.resume', { session_id: 's', profile: 'work' })
    f.emit('clarify.batch.request', batch, 1, 19)
    await new Promise(r => setTimeout(r, 60))
    // The authoritative read is after this request's terminal settlement. The
    // fanout mailbox can lag its request-local reply. A later cancellation must
    // not be needed to avoid rendering/attention for an already closed batch.
    expect(f.cards).toHaveLength(0)
  }))

test('review: old renderer lock capability is invalid after reconnect restores same request', async () =>
  fixture(async f => {
    f.emit('clarify.batch.request', batch, 1, 1)
    await expect.poll(() => f.cards.length).toBe(1)
    const oldId = f.cards[0].id
    const oldRendererLock = () =>
      f.client.request('clarify.lock', {
        request_id: oldId,
        question_id: 'q0',
        answer: 'stale pre-reconnect draft'
      })
    f.snapshot([{ ...batch, replayed: true }])
    await f.reconnect()
    expect(f.cards).toHaveLength(2)
    const before = f.calls.filter((c: any) => c.method === 'clarify.batch.lock').length
    await expect(oldRendererLock()).rejects.toThrow()
    expect(f.calls.filter((c: any) => c.method === 'clarify.batch.lock')).toHaveLength(before)
  }))

test('registry watermark, not earlier attach cursor, fences a queued opening', async () =>
  fixture(async f => {
    f.registryWatermark({ replay_epoch: 'epoch', last_sequence: 20 })
    await f.client.request('session.resume', { session_id: 's', profile: 'work' })
    f.emit('clarify.batch.request', batch, 1, 19)
    await new Promise(r => setTimeout(r, 60))
    expect(f.cards).toHaveLength(0)
  }))

test('new stream/replay epoch never inherits the prior epoch numeric watermark', async () =>
  fixture(async f => {
    f.watermark(20)
    await f.client.request('session.resume', { session_id: 's', profile: 'work' })
    f.emit(
      'clarify.batch.request',
      { ...batch, identity: { ...identity, stream_id: 'replacement', authority_epoch: 2 } },
      1,
      1,
      'replacement-epoch'
    )
    await expect.poll(() => f.cards.length).toBe(1)
    expect(f.cards[0].replayed).toBe(false)
  }))

test('another owner with equal session ID does not inherit recovery watermark', async () =>
  fixture(async f => {
    f.watermark(20)
    await f.client.request('session.resume', { session_id: 's', profile: 'work' })
    f.watermark(0)
    await f.client.request('session.resume', { session_id: 's', profile: 'beta' })
    f.emit(
      'clarify.batch.request',
      { ...batch, identity: { ...identity, profile_id: '/profiles/beta' } },
      1,
      1,
      'beta-epoch'
    )
    await expect.poll(() => f.cards.length).toBe(1)
  }))

test('newer opening during delayed empty read is retained; queued older opening is not', async () =>
  fixture(async f => {
    f.watermark(20)
    f.hold()
    const read = f.client.request('session.resume', { session_id: 's', profile: 'work' })
    await new Promise(r => setTimeout(r, 30))
    f.emit('clarify.batch.request', { ...batch, request_id: 'newer' }, 1, 21)
    await expect.poll(() => f.cards.length).toBe(1)
    f.release()
    await read
    expect(f.events.filter((e: any) => e.type === 'request.cancel')).toHaveLength(0)
    f.emit('clarify.batch.request', batch, 1, 19)
    await new Promise(r => setTimeout(r, 60))
    expect(f.cards).toHaveLength(1)
  }))

test('same-identity replacement revokes old lock ID and withdraws exactly the old card', async () =>
  fixture(async f => {
    f.emit('clarify.batch.request', batch, 1, 1)
    await expect.poll(() => f.cards.length).toBe(1)
    const old = f.cards[0]
    f.watermark(20)
    f.snapshot([{ ...batch, replayed: true, answers: { q0: 'red' } }])
    await f.client.request('session.resume', { session_id: 's', profile: 'work' })
    expect(f.cards).toHaveLength(2)
    expect(f.cards[1].id).not.toBe(old.id)
    expect(f.events.filter((e: any) => e.type === 'request.cancel').map((e: any) => e.payload.id)).toEqual([old.id])
    const count = f.calls.filter((c: any) => c.method === 'clarify.batch.lock').length
    await expect(
      f.client.request('clarify.lock', { request_id: old.id, question_id: 'q1', answer: 'stale' })
    ).rejects.toThrow()
    expect(f.calls.filter((c: any) => c.method === 'clarify.batch.lock')).toHaveLength(count)
    f.reply({ status: 'ok', remaining: [] })
    await f.client.request('clarify.lock', { request_id: f.cards[1].id, question_id: 'q1', answer: 'new' })
    expect(f.calls.filter((c: any) => c.method === 'clarify.batch.lock')).toHaveLength(count + 1)
  }))

test('accepted partial lock during delayed recovery is not overwritten by the older snapshot', async () =>
  fixture(async f => {
    f.emit('clarify.batch.request', batch, 1, 1)
    await expect.poll(() => f.cards.length).toBe(1)
    f.watermark(20)
    f.snapshot([{ ...batch, replayed: true }])
    f.hold()
    const read = f.client.request('session.resume', { session_id: 's', profile: 'work' })
    await new Promise(r => setTimeout(r, 30))
    await f.client.request('clarify.lock', { request_id: f.cards[0].id, question_id: 'q0', answer: 'red' })
    f.release()
    await read
    expect(f.cards).toHaveLength(1)
    expect(f.events.filter((e: any) => e.type === 'request.cancel')).toHaveLength(0)
  }))
