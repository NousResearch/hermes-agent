// @vitest-environment node
import { expect, test, vi } from 'vitest'

import { HermesGateway } from './client'

async function startPagingServer(handler: (peer: any, req: any, peerIndex: number) => unknown) {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const peers: any[] = []
  const calls: Array<{ peerIndex: number; req: any }> = []
  const push = (peer: any, event: unknown) =>
    peer.send(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: event }))

  server.on('connection', (peer: any) => {
    const peerIndex = peers.length
    peers.push(peer)
    push(peer, {
      type: 'gateway.ready',
      payload: {
        replay_epoch: 'gw-epoch',
        replay_paging: true,
        resumed_handshake: true,
        session_authority: true,
        skin: {}
      }
    })
    peer.on('message', (bytes: Buffer) => {
      const req = JSON.parse(bytes.toString())
      calls.push({ peerIndex, req })
      const out = handler(peer, req, peerIndex)
      if (out && typeof out === 'object' && '__error' in out) {
        peer.send(JSON.stringify({ jsonrpc: '2.0', id: req.id, error: (out as { __error: unknown }).__error }))
      } else {
        peer.send(JSON.stringify({ jsonrpc: '2.0', id: req.id, result: out }))
      }
    })
  })

  const url = `ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?ticket=test`

  return { calls, close: () => new Promise<void>(r => server.close(() => r())), peers, push, url }
}

test('reconnect replay prioritizes focusedRuntimeId over a later background resume and reacts to focus changes without RPC', async () => {
  const srv = await startPagingServer((_peer, req) => {
    if (req.method === 'client.hello') {
      return { capabilities_result: { server_requests: true }, per_session_replay: [] }
    }
    if (req.method === 'session.resume') {
      const sid = req.params.session_id
      return {
        session_id: sid,
        revision: 1,
        execution_generation: 1,
        replay_epoch: `ep-${sid}`,
        last_sequence: 1,
        prompts: []
      }
    }
    return {}
  })

  let focused: string | null = 'screen'
  const client = new HermesGateway({ focusedRuntimeId: () => focused })
  try {
    await client.connect(srv.url)
    await vi.waitFor(() => expect(srv.calls.some(c => c.peerIndex === 0 && c.req.method === 'client.hello')).toBe(true))
    await client.request('session.resume', { session_id: 'screen' })
    srv.push(srv.peers[0], {
      type: 'message.delta',
      session_id: 'screen',
      seq: 1,
      replay_epoch: 'ep-screen',
      payload: { text: 'a' }
    })
    // Background resume finishes AFTER screen while screen stays focused.
    await client.request('session.resume', { session_id: 'busy' })
    srv.push(srv.peers[0], {
      type: 'message.delta',
      session_id: 'busy',
      seq: 1,
      replay_epoch: 'ep-busy',
      payload: { text: 'b' }
    })
    await vi.waitFor(() => expect(client.getSeqWatermarks()).toEqual({ screen: 1, busy: 1 }))

    // Reconnect 1: screen must come before busy despite busy resuming last.
    client.invalidate('drop-1')
    await client.connect(srv.url)
    await vi.waitFor(() => expect(srv.calls.some(c => c.peerIndex === 1 && c.req.method === 'client.hello')).toBe(true))
    const hello1 = srv.calls.find(c => c.peerIndex === 1 && c.req.method === 'client.hello')!.req
    expect(Object.keys(hello1.params.watermarks)).toEqual(['screen', 'busy'])

    // Switch focus to busy with NO session RPC, then reconnect again: busy must come first.
    focused = 'busy'
    client.invalidate('drop-2')
    await client.connect(srv.url)
    await vi.waitFor(() => expect(srv.calls.some(c => c.peerIndex === 2 && c.req.method === 'client.hello')).toBe(true))
    const hello2 = srv.calls.find(c => c.peerIndex === 2 && c.req.method === 'client.hello')!.req
    expect(Object.keys(hello2.params.watermarks)).toEqual(['busy', 'screen'])

    // Focused runtime on another gateway (or null) falls back to most-recently-active order without failing.
    focused = 'other-gateway-chat'
    client.invalidate('drop-3')
    await client.connect(srv.url)
    await vi.waitFor(() => expect(srv.calls.some(c => c.peerIndex === 3 && c.req.method === 'client.hello')).toBe(true))
    const hello3 = srv.calls.find(c => c.peerIndex === 3 && c.req.method === 'client.hello')!.req
    expect(Object.keys(hello3.params.watermarks)).toHaveLength(2)
  } finally {
    client.close()
    await srv.close()
  }
})

test.each(['refusal', 'hello snapshot', 'page snapshot'] as const)(
  'routes replay gap to sibling profile: %s',
  async mode => {
    const snapshot = {
      events: [],
      latest_seq: 5,
      replay_epoch: 'ep-work-new',
      snapshot_required: true,
      truncated: true
    }
    const srv = await startPagingServer((_peer, req, peerIndex) => {
      if (req.method === 'session.resume') {
        return {
          session_id: 'work-chat',
          revision: 1,
          execution_generation: 1,
          replay_epoch: 'ep-work',
          last_sequence: 1,
          prompts: []
        }
      }
      if (req.method === 'client.hello' && peerIndex === 1) {
        return {
          capabilities_result: { server_requests: true },
          per_session_replay: [
            {
              session_id: 'work-chat',
              replay_epoch: 'ep-work',
              latest_seq: 5,
              more: mode !== 'hello snapshot',
              events: [
                {
                  type: 'message.delta',
                  session_id: 'work-chat',
                  seq: 2,
                  replay_epoch: 'ep-work',
                  payload: { text: 'p1' }
                }
              ],
              ...(mode === 'hello snapshot' ? snapshot : {})
            }
          ]
        }
      }
      if (req.method === 'session.events.since') {
        return mode === 'page snapshot' ? snapshot : { __error: { code: 5001, message: 'boom' } }
      }
      return { capabilities_result: { server_requests: true }, per_session_replay: [] }
    })

    const client = new HermesGateway()
    const gaps: Array<{ session_id?: string; profile?: string; replay_epoch?: string; payload_epoch?: unknown }> = []
    client.onAny(ev => {
      if (ev.type === 'session.replay_gap') {
        gaps.push({
          session_id: ev.session_id,
          profile: ev.profile,
          replay_epoch: ev.replay_epoch,
          payload_epoch: (ev.payload as { replay_epoch?: unknown } | undefined)?.replay_epoch
        })
      }
    })

    try {
      await client.connect(srv.url)
      await vi.waitFor(() =>
        expect(srv.calls.some(c => c.peerIndex === 0 && c.req.method === 'client.hello')).toBe(true)
      )
      await client.request('session.resume', { session_id: 'work-chat', profile: 'work' })
      srv.push(srv.peers[0], {
        type: 'message.delta',
        session_id: 'work-chat',
        seq: 1,
        replay_epoch: 'ep-work',
        payload: { text: 'a' }
      })
      await vi.waitFor(() => expect(client.getSeqWatermarks()).toEqual({ 'work-chat': 1 }))

      // Recovery must reach work before the new socket reattaches the chat, keeping the server's epoch in payload.
      client.invalidate('drop')
      await client.connect(srv.url)
      await vi.waitFor(() => expect(gaps).toHaveLength(1))
      expect(gaps[0]).toEqual({
        session_id: 'work-chat',
        profile: 'work',
        replay_epoch: 'ep-work',
        payload_epoch: mode === 'refusal' ? 'ep-work' : 'ep-work-new'
      })
    } finally {
      client.close()
      await srv.close()
    }
  }
)
