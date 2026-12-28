// @vitest-environment node
import { expect, test, vi } from 'vitest'

import { HermesGateway } from './client'

// andrexibiza F2: a canonical viewer that observed 1-2 and lost its socket while the owner kept
// 3-5 must replay that window to the SAME owner profile on reconnect. The shared client keeps the
// cursor and its replay epoch across the transport replacement; the epoch's owner must outlive the
// socket with it, or the replay is refused locally with no request and no gap.
const reconnectCases = [
  ['native', true],
  ['public', true],
  ['public', false]
] as const
test.each(reconnectCases)('%s replays to the epoch owner (live frames before drop: %s)', async (mode, live) => {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sid = 'review-chat'
  const epoch = 'epoch-alpha'

  const frame = (seq: number, type: string, payload: Record<string, unknown>) => ({
    type,
    session_id: sid,
    seq,
    replay_epoch: epoch,
    payload
  })

  const ring = [
    frame(1, 'message.delta', { text: 'before ' }),
    frame(2, 'tool.start', { tool_id: 't0', name: 'read_file' }),
    frame(3, 'message.delta', { text: 'during ' }),
    frame(4, 'tool.start', { tool_id: 't1', name: 'read_file' }),
    frame(5, 'tool.complete', { tool_id: 't1', name: 'read_file' }),
    frame(6, 'message.delta', { text: 'after' })
  ]

  const calls: any[] = []
  const peers: any[] = []
  const push = (peer: any, event: unknown) =>
    peer.send(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: event }))

  server.on('connection', (peer: any) => {
    peers.push(peer)

    if (mode === 'public') {
      setTimeout(() => push(peer, { type: 'gateway.ready', payload: { session_authority: true } }), 20)
    }

    peer.on('message', (bytes: Buffer) => {
      const request = JSON.parse(bytes.toString())
      calls.push(request)
      const { method, params } = request

      // The owner only answers its own profile; an unrouted replay is a different session.
      const result =
        method === 'session.events.since'
          ? params.profile === 'alpha' && params.replay_epoch === epoch
            ? {
                events: ring.filter(event => event.seq > params.last_seen && event.seq <= 5),
                latest_seq: 5,
                replay_epoch: epoch,
                snapshot_required: false
              }
            : { events: [], latest_seq: 0, replay_epoch: 'other', snapshot_required: true }
          : {
              session_id: sid,
              revision: 1,
              execution_generation: 1,
              replay_epoch: epoch,
              last_sequence: peers.length === 1 ? 2 : 5,
              prompts: []
            }

      peer.send(JSON.stringify({ jsonrpc: '2.0', id: request.id, result }))
    })
  })

  const client = new HermesGateway()
  const seen: Array<{ seq?: number; type: string; profile?: string }> = []
  client.onAny(event => {
    if (event.session_id === sid) {
      seen.push({ seq: event.seq, type: event.type, profile: event.profile })
    }
  })
  const query = mode === 'native' ? 'native_dial=fixture&ticket=one-use' : 'ticket=public-fixture'
  const url = `ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?${query}`

  try {
    await client.connect(url)
    await client.request('session.resume', { session_id: sid, profile: 'alpha' })
    // An idle chat may receive no event at all before sleep (#176855).
    const before = live ? [1, 2] : []
    if (live) {
      push(peers[0], ring[0])
      push(peers[0], ring[1])
      await vi.waitFor(() => expect(seen.map(event => event.seq)).toEqual(before))
    }

    // The viewer's transport drops; the owner keeps producing 3-5 into its ring.
    const closed = new Promise<void>(resolve =>
      client.onState(state => {
        if (state === 'closed') {
          resolve()
        }
      })
    )
    peers[0].terminate()
    await closed

    await client.connect(url)
    await vi.waitFor(() => expect(seen.map(event => event.seq)).toEqual([...before, 3, 4, 5]))
    push(peers[1], ring[5])
    await vi.waitFor(() => expect(seen.map(event => event.seq)).toEqual([...before, 3, 4, 5, 6]))

    const replays = calls.filter(call => call.method === 'session.events.since')
    expect(replays).toHaveLength(1)
    expect(replays[0].params).toMatchObject({ session_id: sid, profile: 'alpha', last_seen: 2, replay_epoch: epoch })
    expect(seen.filter(event => event.type === 'tool.complete')).toHaveLength(1)
    expect(new Set(seen.map(event => event.profile))).toEqual(new Set(['alpha']))
  } finally {
    client.close()

    for (const peer of server.clients) {
      peer.terminate()
    }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

test.each([
  ['native', 'live'],
  ['public', 'live'],
  ['public', 'quiet']
] as const)('%s folded client.hello reconnect routes a sibling profile (%s)', async (mode, scenario) => {
  const quiet = scenario === 'quiet'
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sid = 'review-chat'
  const epoch = 'epoch-alpha'

  const frame = (seq: number, type: string, payload: Record<string, unknown>) => ({
    type,
    session_id: sid,
    seq,
    replay_epoch: epoch,
    payload
  })

  const ring = [
    frame(1, 'message.delta', { text: 'before ' }),
    frame(2, 'tool.start', { tool_id: 't0', name: 'read_file' }),
    frame(3, 'message.delta', { text: 'during ' }),
    frame(4, 'tool.start', { tool_id: 't1', name: 'read_file' }),
    frame(5, 'tool.complete', { tool_id: 't1', name: 'read_file' }),
    frame(6, 'message.delta', { text: 'after' })
  ]

  const calls: any[] = []
  const peers: any[] = []
  const push = (peer: any, event: unknown) =>
    peer.send(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: event }))

  server.on('connection', (peer: any) => {
    peers.push(peer)
    setTimeout(
      () => push(peer, { type: 'gateway.ready', payload: { session_authority: true, resumed_handshake: true } }),
      mode === 'public' ? 20 : 5
    )

    peer.on('message', (bytes: Buffer) => {
      const request = JSON.parse(bytes.toString())
      calls.push(request)
      const { method, params } = request

      if (method === 'client.hello') {
        const replay = Object.entries((params.watermarks ?? {}) as Record<string, number>).map(
          ([sessionId, lastSeen]) => {
            const prof = (params.session_profiles as Record<string, string> | undefined)?.[sessionId]
            const ep = (params.session_epochs as Record<string, string> | undefined)?.[sessionId]

            if (sessionId === sid && prof === 'alpha' && ep === epoch) {
              const events = quiet ? [] : ring.filter(event => event.seq > lastSeen && event.seq <= 5)

              return {
                count: events.length,
                epoch,
                error: null,
                events,
                last_sequence: 5,
                latest_seq: 5,
                open_requests: null,
                replay_epoch: quiet ? 'new-owner-epoch' : epoch,
                session_id: sessionId,
                snapshot_required: quiet,
                truncated: false
              }
            }

            return {
              count: 0,
              epoch: '',
              error: 'not_found',
              events: [],
              last_sequence: 0,
              latest_seq: 0,
              open_requests: null,
              replay_epoch: '',
              session_id: sessionId,
              snapshot_required: false,
              truncated: false
            }
          }
        )

        peer.send(
          JSON.stringify({
            id: request.id,
            jsonrpc: '2.0',
            result: {
              capabilities_result: {
                canonical_clarify_batch: true,
                client_activity: true,
                declines_not_shown: true,
                project_sessions_paging: true
              },
              open_requests: [],
              per_session_replay: replay,
              skin_etag: ''
            }
          })
        )

        return
      }

      const result = {
        execution_generation: 1,
        last_sequence: 0,
        prompts: [],
        replay_epoch: epoch,
        revision: 1,
        session_id: sid
      }

      peer.send(JSON.stringify({ id: request.id, jsonrpc: '2.0', result }))
    })
  })

  const client = new HermesGateway()
  const seen: Array<{ seq?: number; type: string; profile?: string }> = []
  client.onAny(event => {
    if (event.session_id === sid) {
      seen.push({ profile: event.profile, seq: event.seq, type: event.type })
    }
  })
  const url = (ticket: string, nonce: string) => {
    const baseQuery = mode === 'native' ? `native_dial=${nonce}` : 'scope=public'

    return `ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?${baseQuery}&ticket=${ticket}`
  }

  try {
    await client.connect(url('one', '11111111-1111-4111-8111-111111111111'))
    await vi.waitFor(() => expect(calls.some(call => call.method === 'client.hello')).toBe(true))
    await client.request('session.resume', { profile: 'alpha', session_id: sid })
    if (!quiet) {
      push(peers[0], ring[0])
      push(peers[0], ring[1])
      await vi.waitFor(() => expect(seen.map(event => event.seq)).toEqual([1, 2]))
      // A late snapshot must not rewind a cursor that live events already advanced.
      await client.request('session.resume', { profile: 'alpha', session_id: sid })
    }

    const closed = new Promise<void>(resolve =>
      client.onState(state => {
        if (state === 'closed') {
          resolve()
        }
      })
    )
    peers[0].terminate()
    await closed

    await client.connect(url('two', '22222222-2222-4222-8222-222222222222'))
    if (quiet) {
      await vi.waitFor(() => expect(seen).toMatchObject([{ profile: 'alpha', type: 'session.replay_gap' }]))
    } else {
      await vi.waitFor(() => expect(seen.map(event => event.seq)).toEqual([1, 2, 3, 4, 5]))
      push(peers[1], ring[5])
      await vi.waitFor(() => expect(seen.map(event => event.seq)).toEqual([1, 2, 3, 4, 5, 6]))
    }

    const hellos = calls.filter(call => call.method === 'client.hello')
    expect(hellos).toHaveLength(2)
    expect(hellos[1].params.watermarks).toEqual({ [sid]: quiet ? 0 : 2 })
    expect(hellos[1].params.session_profiles).toEqual({ [sid]: 'alpha' })
    expect(calls.filter(call => call.method === 'session.events.since')).toHaveLength(0)
    expect(new Set(seen.map(event => event.profile))).toEqual(new Set(['alpha']))
  } finally {
    client.close()

    for (const peer of server.clients) {
      peer.terminate()
    }
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
})
