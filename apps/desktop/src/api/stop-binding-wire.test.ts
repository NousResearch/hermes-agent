// @vitest-environment node
import { afterEach, expect, test, vi } from 'vitest'

import { withSessionNotFoundResume } from '@/app/session/hooks/use-prompt-actions/utils'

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
import { USER_STOP } from './pending-stops'

// A person's Stop through the real client against a fixture owner: bound to the run it was clicked
// on, and resent after a real socket loss only to that same run.
type InterruptReply = 'drain' | 'gone' | 'hang' | 'ok' | 'stale'

const INTERRUPT_REPLIES: Record<InterruptReply, (socket: FixtureSocket, frame: FixtureFrame) => void> = {
  drain: (socket, frame) =>
    socket.send(
      JSON.stringify({
        jsonrpc: '2.0',
        id: frame.id,
        error: { code: 4009, message: 'draining', data: { reason: 'runtime_draining' } }
      })
    ),
  gone: (socket, frame) =>
    socket.send(
      JSON.stringify({
        jsonrpc: '2.0',
        id: frame.id,
        error: { code: 4001, message: 'session not found', data: { reason: 'not_found' } }
      })
    ),
  hang: () => undefined,
  ok: (socket, frame) => reply(socket, frame, { ok: true }),
  stale: (socket, frame) =>
    socket.send(
      JSON.stringify({
        jsonrpc: '2.0',
        id: frame.id,
        error: { code: 4009, message: 'stale', data: { reason: 'stale_generation' } }
      })
    )
}

async function owner() {
  const server = await listen()
  const frames: FixtureFrame[] = []
  const sockets: FixtureSocket[] = []
  // `profileName`: the socket is dialed for a named launch profile, which only the attach reveals.
  const state = { generation: 3, running: true, interrupt: 'ok' as InterruptReply, profileName: '' }

  server.on('connection', (socket: FixtureSocket) => {
    sockets.push(socket)
    socket.on('message', bytes => {
      const frame = JSON.parse(bytes.toString())
      frames.push(frame)

      if (frame.method === 'session.interrupt') {
        return INTERRUPT_REPLIES[state.interrupt](socket, frame)
      }

      reply(
        socket,
        frame,
        frame.method === 'session.resume'
          ? {
              session_id: frame.params.session_id,
              stored_session_id: frame.params.session_id,
              revision: 1,
              execution_generation: state.generation,
              running: state.running,
              messages: [],
              prompts: [],
              ...(state.profileName ? { info: { profile_name: state.profileName } } : {})
            }
          : {}
      )
    })
    socket.send(readyFrame())
  })

  const port = (server.address() as { port: number }).port

  return {
    server,
    state,
    interrupts: () => frames.filter(frame => frame.method === 'session.interrupt').map(frame => frame.params),
    nativeUrl: `ws://127.0.0.1:${port}/api/ws?native_dial=fixture&ticket=one-use`,
    publicUrl: publicUrl(server),
    // An owner event on the live socket, e.g. the `session.info` that reports a turn ended.
    emit(type: string, payload: Record<string, unknown>) {
      sockets
        .at(-1)!
        .send(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type, session_id: 's', payload } }))
    },
    // Drops the client's socket from the owner side, as a lost connection does.
    async drop(client: HermesGateway) {
      const closed = new Promise<void>(resolve =>
        client.onState(next => {
          if (next === 'closed') {
            resolve()
          }
        })
      )
      sockets.at(-1)!.terminate()
      await closed
    }
  }
}

const userStop = (params: Record<string, unknown>) => ({ ...params, [USER_STOP]: true })

// The owner answers frames of one socket in order: this reply proves every earlier frame arrived.
const barrier = (client: HermesGateway) => client.request('session.resume', { session_id: 'barrier' })

afterEach(() => {
  vi.restoreAllMocks()
})

test('a Stop clicked while a dial is still negotiating keeps the run it was clicked on, not the one the attach finds', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.publicUrl)
    await client.request('session.resume', { session_id: 's' })
    await fixture.drop(client)

    // The redial's readiness is not settled yet when the Stop is clicked; its attach then sees a newer run.
    fixture.state.generation = 4
    fixture.state.interrupt = 'stale'
    const redial = client.connect(fixture.publicUrl)
    const stop = client.request('session.interrupt', userStop({ session_id: 's' }))
    await redial

    await expect(stop).rejects.toThrow()
    expect(fixture.interrupts()).toEqual([{ session_id: 's', execution_generation: 3 }])
  } finally {
    await shut(client, fixture.server)
  }
})

test('a Stop refused while the owner drains is resent once after a reconnect to the same running run', async () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', userStop({ session_id: 's', hold_queue: true }))).rejects.toThrow()
    await fixture.drop(client)

    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    // A second attach of the same run finds the Stop already sent (or in flight): no third frame.
    await client.request('session.resume', { session_id: 's' })
    await barrier(client)

    expect(fixture.interrupts()).toEqual([
      { session_id: 's', execution_generation: 3, hold_queue: true },
      { session_id: 's', execution_generation: 3, hold_queue: true }
    ])
    await vi.waitFor(() => expect(warn).toHaveBeenCalledWith(expect.stringContaining('generation 3): accepted')))
  } finally {
    await shut(client, fixture.server)
  }
})

test('a buffered Stop is dropped when the reconnect finds a newer run', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', userStop({ session_id: 's' }))).rejects.toThrow()
    await fixture.drop(client)

    fixture.state.generation = 4
    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await barrier(client)

    expect(fixture.interrupts()).toHaveLength(1)
  } finally {
    await shut(client, fixture.server)
  }
})

test('Retry after a reconnect sends one Stop: the attach it triggers does not also resend the buffered one', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', userStop({ session_id: 's' }))).rejects.toThrow()
    await fixture.drop(client)

    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.interrupt', userStop({ session_id: 's' }))

    expect(fixture.interrupts()).toEqual([
      { session_id: 's', execution_generation: 3 },
      { session_id: 's', execution_generation: 3 }
    ])
  } finally {
    await shut(client, fixture.server)
  }
})

test('Retry that cannot bind after a redial (a named launch profile) still sends one Stop, not the buffered one too', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    fixture.state.profileName = 'work'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', userStop({ session_id: 's' }))).rejects.toThrow()
    await fixture.drop(client)

    // The redial forgets the route to `work` until an attach re-learns it, so Retry finds no cached generation.
    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.interrupt', userStop({ session_id: 's' }))

    expect(fixture.interrupts()).toEqual([
      { session_id: 's', profile: 'work', execution_generation: 3 },
      { session_id: 's', profile: 'work', execution_generation: 3 }
    ])
  } finally {
    await shut(client, fixture.server)
  }
})

test("the app's transport retry of a Stop keeps the run the click captured, not the one the reconnect found", async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await fixture.drop(client)

    // Clicked while the socket is down; useGatewayRequest re-sends these same params after the reconnect.
    const params = userStop({ session_id: 's' })
    await expect(client.request('session.interrupt', params)).rejects.toThrow()

    fixture.state.generation = 4
    fixture.state.interrupt = 'stale'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await expect(client.request('session.interrupt', params)).rejects.toThrow('no longer running')

    // The retry is not sent at all: it needs the reconnect to find the clicked run still running.
    expect(fixture.interrupts()).toEqual([])
  } finally {
    await shut(client, fixture.server)
  }
})

test("the app's delayed transport retry of an older click does not drop the newer Stop buffered meanwhile", async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await fixture.drop(client)

    // Both clicked while the socket is down; useGatewayRequest re-sends the first click's params after the reconnect.
    const older = userStop({ session_id: 's' })
    await expect(client.request('session.interrupt', older)).rejects.toThrow()
    await expect(client.request('session.interrupt', userStop({ session_id: 's', hold_queue: true }))).rejects.toThrow()

    await client.connect(fixture.nativeUrl)
    await client.request('session.interrupt', older)
    await barrier(client)

    expect(fixture.interrupts()).toHaveLength(2)
    expect(fixture.interrupts()).toContainEqual({ session_id: 's', execution_generation: 3, hold_queue: true })
  } finally {
    await shut(client, fixture.server)
  }
})

// A named launch profile: the redial forgets the route the Stop was bound under, and the Resume names no profile.
test.each(['', 'work'])(
  'a buffered Stop resent after the person resumed its held queue does not hold the queue again (launch profile %j)',
  async (profileName: string) => {
    const fixture = await owner()
    const client = new HermesGateway()
    const route = profileName ? { profile: profileName } : {}

    try {
      fixture.state.profileName = profileName
      await client.connect(fixture.nativeUrl)
      await client.request('session.resume', { session_id: 's' })
      fixture.state.interrupt = 'drain'
      await expect(
        client.request('session.interrupt', userStop({ session_id: 's', hold_queue: true }))
      ).rejects.toThrow()
      await fixture.drop(client)

      // Resume needs an attach on the new socket; that attach resends the buffered Stop first.
      fixture.state.interrupt = 'ok'
      await client.connect(fixture.nativeUrl)
      await client.request('prompt.resume_queue', { session_id: 's' })
      await barrier(client)

      expect(fixture.interrupts()).toEqual([
        { session_id: 's', ...route, execution_generation: 3, hold_queue: true },
        { session_id: 's', ...route, execution_generation: 3, hold_queue: false }
      ])
    } finally {
      await shut(client, fixture.server)
    }
  }
)

test("an interrupt that is not a person's Stop (a delete, a rewind, /stop, a bot round) is never resent", async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', { session_id: 's' })).rejects.toThrow()
    await fixture.drop(client)

    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await barrier(client)

    expect(fixture.interrupts()).toEqual([{ session_id: 's', execution_generation: 3 }])
  } finally {
    await shut(client, fixture.server)
  }
})

test('a Stop still in flight when the client closes is not resent after the next dial', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'hang'
    const stop = client.request('session.interrupt', userStop({ session_id: 's' }))
    await vi.waitFor(() => expect(fixture.interrupts()).toHaveLength(1))
    client.close()
    await expect(stop).rejects.toThrow()

    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await barrier(client)

    expect(fixture.interrupts()).toHaveLength(1)
  } finally {
    await shut(client, fixture.server)
  }
})

test('a Stop clicked while a named launch profile redials keeps that profile and the run it was clicked on', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    fixture.state.profileName = 'work'
    await client.connect(fixture.publicUrl)
    await client.request('session.resume', { session_id: 's' })
    await fixture.drop(client)

    // The redial forgets the route to `work`; its attach then finds a newer run.
    fixture.state.generation = 4
    fixture.state.interrupt = 'stale'
    const redial = client.connect(fixture.publicUrl)
    const stop = client.request('session.interrupt', userStop({ session_id: 's' }))
    await redial

    await expect(stop).rejects.toThrow()
    expect(fixture.interrupts()).toEqual([{ session_id: 's', profile: 'work', execution_generation: 3 }])
  } finally {
    await shut(client, fixture.server)
  }
})

test('a Stop with no profile after a redial is refused when its session was last attached under several profiles', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's', profile: 'alpha' })
    await client.request('session.resume', { session_id: 's', profile: 'beta' })
    await fixture.drop(client)

    await client.connect(fixture.nativeUrl)
    await expect(client.request('session.interrupt', userStop({ session_id: 's' }))).rejects.toThrow('several profiles')
    await barrier(client)

    expect(fixture.interrupts()).toEqual([])
  } finally {
    await shut(client, fixture.server)
  }
})

test("the app's transport retry of a Stop keeps the profile its click captured when the same ID attaches under another first", async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's', profile: 'alpha' })
    await fixture.drop(client)

    const params = userStop({ session_id: 's' })
    await expect(client.request('session.interrupt', params)).rejects.toThrow()

    // Both runs are generation 3: only the profile tells them apart.
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's', profile: 'beta' })
    await client.request('session.interrupt', params)

    expect(fixture.interrupts()).toEqual([{ session_id: 's', profile: 'alpha', execution_generation: 3 }])
  } finally {
    await shut(client, fixture.server)
  }
})

test("the app's transport retry of a Stop does not hold a queue the person resumed after the click", async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await fixture.drop(client)

    const params = userStop({ session_id: 's', hold_queue: true })
    await expect(client.request('session.interrupt', params)).rejects.toThrow()

    await client.connect(fixture.nativeUrl)
    await client.request('prompt.resume_queue', { session_id: 's' })
    await client.request('session.interrupt', params)
    await barrier(client)

    // The buffered resend (on the Resume's attach) and the retry both leave the queue running.
    expect(fixture.interrupts()).toEqual([
      { session_id: 's', execution_generation: 3, hold_queue: false },
      { session_id: 's', execution_generation: 3, hold_queue: false }
    ])
  } finally {
    await shut(client, fixture.server)
  }
})

test("the app's transport retry of a Stop is not sent when the reconnect finds the clicked run no longer running", async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await fixture.drop(client)

    const params = userStop({ session_id: 's', hold_queue: true })
    await expect(client.request('session.interrupt', params)).rejects.toThrow()

    // Same generation, but idle: the owner's generation check would pass, and the hold would park the queue.
    fixture.state.running = false
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await expect(client.request('session.interrupt', params)).rejects.toThrow('no longer running')
    await barrier(client)

    expect(fixture.interrupts()).toEqual([])
  } finally {
    await shut(client, fixture.server)
  }
})

// The owner's report after the attach decides: the turn it found running ended (or a newer run started),
// or a stale replay from an older run / a running update that changes nothing.
test.each([
  { info: { execution_generation: 3, running: false }, sent: false },
  { info: { execution_generation: 4, running: true }, sent: false },
  { info: { execution_generation: 2, running: false }, sent: true },
  { info: { execution_generation: 3, running: true }, sent: true }
])(
  "the app's transport retry of a Stop after the reconnect's attach respects the owner's later report %j",
  async ({ info, sent }) => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const fixture = await owner()
    const client = new HermesGateway()
    client.onAny(() => undefined)

    try {
      await client.connect(fixture.nativeUrl)
      await client.request('session.resume', { session_id: 's' })
      await fixture.drop(client)

      const params = userStop({ session_id: 's', hold_queue: true })
      await expect(client.request('session.interrupt', params)).rejects.toThrow()

      // The attach finds the clicked run running and resends the buffered Stop: the one valid frame.
      await client.connect(fixture.nativeUrl)
      await client.request('session.resume', { session_id: 's' })
      fixture.emit('session.info', info)
      await barrier(client)

      const retry = client.request('session.interrupt', params)
      await (sent ? retry : expect(retry).rejects.toThrow('no longer running'))
      await barrier(client)

      expect(fixture.interrupts()).toHaveLength(sent ? 2 : 1)
      await vi.waitFor(() => expect(warn).toHaveBeenCalledWith(expect.stringContaining('generation 3): accepted')))
    } finally {
      await shut(client, fixture.server)
    }
  }
)

test('a queue Resume releases the hold of a tile Stop still awaiting its route; a Stop clicked after it holds', async () => {
  const fixture = await owner()
  const client = new HermesGateway()
  const route = { session_id: 's', profile: 'research' }

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', route)

    // The tile pinned its Stop, then the person resumed the queue before the route lookup settled.
    const pinned = client.pinRoutedStop(userStop({ session_id: 's', hold_queue: true }), 'research')
    await client.request('prompt.resume_queue', route)
    await client.request('session.interrupt', { ...pinned })
    await client.request(
      'session.interrupt',
      client.pinRoutedStop(userStop({ session_id: 's', hold_queue: true }), 'research')
    )

    expect(fixture.interrupts()).toEqual([
      { ...route, execution_generation: 3, hold_queue: false },
      { ...route, execution_generation: 3, hold_queue: true }
    ])
  } finally {
    await shut(client, fixture.server)
  }
})

test("a queue Resume releases the hold of an older Stop a second one displaced, which the app's retry re-sends", async () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await fixture.drop(client)

    const older = userStop({ session_id: 's', hold_queue: true })
    await expect(client.request('session.interrupt', older)).rejects.toThrow()
    await expect(client.request('session.interrupt', userStop({ session_id: 's', hold_queue: true }))).rejects.toThrow()

    // The Resume's attach resends the newer Stop; then useGatewayRequest retries the older click.
    await client.connect(fixture.nativeUrl)
    await client.request('prompt.resume_queue', { session_id: 's' })
    await client.request('session.interrupt', older)
    await barrier(client)

    expect(fixture.interrupts()).toEqual([
      { session_id: 's', execution_generation: 3, hold_queue: false },
      { session_id: 's', execution_generation: 3, hold_queue: false }
    ])
    await vi.waitFor(() => expect(warn).toHaveBeenCalledWith(expect.stringContaining('generation 3): accepted')))
  } finally {
    await shut(client, fixture.server)
  }
})

test('a Stop pinned on its owning client before a route lookup keeps the run it was clicked on; another client refuses it', async () => {
  const fixture = await owner()
  const client = new HermesGateway()
  const other = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's', profile: 'research' })

    // The tile's route lookup is still awaiting when the owning client sees a newer run.
    const pinned = client.pinRoutedStop(userStop({ session_id: 's' }), 'research')
    fixture.state.generation = 4
    await client.request('session.resume', { session_id: 's', profile: 'research' })
    fixture.state.interrupt = 'stale'
    await expect(client.request('session.interrupt', { ...pinned })).rejects.toThrow()

    await other.connect(fixture.nativeUrl)
    await expect(other.request('session.interrupt', { ...pinned })).rejects.toThrow('Stop owner changed')

    expect(fixture.interrupts()).toEqual([{ session_id: 's', profile: 'research', execution_generation: 3 }])
  } finally {
    other.close()
    await shut(client, fixture.server)
  }
})

test('a Stop the owner refuses as not_found is not re-aimed by session recovery at the run a resume finds', async () => {
  const fixture = await owner()
  const client = new HermesGateway()
  const requestGateway = <T>(method: string, params?: Record<string, unknown>) => client.request<T>(method, params)

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'gone'
    fixture.state.generation = 4

    // Chat and tile build fresh params inside the recovery callback, so the click is not recognizable there.
    const stop = withSessionNotFoundResume(
      's',
      's',
      liveId => requestGateway('session.interrupt', userStop({ session_id: liveId })),
      { requestGateway, resolveProfile: async () => undefined }
    )

    await expect(stop).rejects.toThrow('no longer available')
    await barrier(client)

    expect(fixture.interrupts()).toEqual([{ session_id: 's', execution_generation: 3 }])
  } finally {
    await shut(client, fixture.server)
  }
})

test("an unbound Stop for one profile keeps another profile's buffered Stop of the same session ID", async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's', profile: 'alpha' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', userStop({ session_id: 's', profile: 'alpha' }))).rejects.toThrow()
    // `beta` has no cached generation yet, so its Stop cannot bind.
    await expect(client.request('session.interrupt', userStop({ session_id: 's', profile: 'beta' }))).rejects.toThrow()
    await fixture.drop(client)

    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's', profile: 'alpha' })
    await barrier(client)

    expect(fixture.interrupts().filter(frame => frame.profile === 'alpha')).toEqual([
      { session_id: 's', profile: 'alpha', execution_generation: 3 },
      { session_id: 's', profile: 'alpha', execution_generation: 3 }
    ])
  } finally {
    await shut(client, fixture.server)
  }
})
