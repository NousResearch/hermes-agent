import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, screen } from '@testing-library/react'
import { useLayoutEffect, useRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, test, vi } from 'vitest'

import { useSessionTileDelegate } from '@/app/contrib/hooks/use-session-tile-delegate'
import { createGatewayEventDedupe } from '@/app/gateway/gateway-event-dedupe'
import { useMessageStream } from '@/app/session/hooks/use-message-stream'
import { useSessionStateCache } from '@/app/session/hooks/use-session-state-cache'
import type * as HermesModule from '@/hermes'
import { I18nProvider } from '@/i18n/context'
import { $clarifyRequests } from '@/store/clarify'
import {
  closeSecondaryGateways,
  configureGatewayRegistry,
  gatewayRouteState,
  openGatewayForAgent,
  requestGatewayForAgent,
  setPrimaryGateway
} from '@/store/gateway'
import { $gatewayState, _resetSessionOwnerHintsForTests, setGatewayState, setSessions } from '@/store/session'
import { $sessionStates, $sessionTiles, recordSessionEventScope } from '@/store/session-states'

import { SessionTilePane } from './session-tile'

const { readTranscript } = vi.hoisted(() => ({
  readTranscript: vi.fn(async () => ({ messages: [], session_id: 'tile' }))
}))
vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesModule>()),
  getLatestSessionMessages: readTranscript
}))

const owner = { connectionId: 'fixture', profile: 'work' }
const storedId = 'stored-tile'
const epoch = 'fixture-epoch'
const queryClient = new QueryClient()
const noop = () => undefined
const asyncNoop = async () => undefined
const unexpectedAmbientRequest = async () => {
  throw new Error('Unexpected ambient request')
}

class Peer extends EventTarget {
  static readonly OPEN = 1
  static peers: Peer[] = []
  readyState = Peer.OPEN
  calls: { method: string; params: Record<string, unknown> }[] = []
  gap?: (snapshotRequired?: boolean) => void
  snapshot?: (answer?: string) => void
  readonly replacement: boolean
  readonly profile: string
  readonly epoch: string

  constructor(readonly url: string) {
    super()
    this.profile = new URL(url).searchParams.get('profile') ?? 'default'
    this.replacement = Peer.peers.some(peer => peer.url === url)
    this.epoch = `${epoch}-${this.profile}-${Peer.peers.length}`
    Peer.peers.push(this)
    queueMicrotask(() => {
      this.dispatchEvent(new Event('open'))
      this.event({ type: 'gateway.ready', payload: { session_authority: true } })
    })
  }

  frame(data: object) {
    this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify({ jsonrpc: '2.0', ...data }) }))
  }

  event(params: object) {
    this.frame({ method: 'event', params })
  }

  send(data: string) {
    const { method, params, id } = JSON.parse(data)
    if (typeof method !== 'string') {
      return
    }
    this.calls.push({ method, params })
    const reply = (result: object) => this.frame({ id, result })
    const capabilities = { canonical_clarify_batch: true, canonical_clarify_projection_v1: true }
    if (method === 'client.capabilities') {
      queueMicrotask(() => reply(capabilities))
    } else if (method === 'session.events.since') {
      this.gap = (snapshotRequired = true) =>
        reply({
          events: [],
          latest_seq: snapshotRequired ? 0 : 1,
          replay_epoch: snapshotRequired ? this.epoch : params.replay_epoch,
          snapshot_required: snapshotRequired
        })
    } else if (method === 'session.resume') {
      const respond = (answer = 'Authoritative answer') =>
        reply({
          session_id: 'tile',
          revision: 1,
          execution_generation: 1,
          running: this.replacement,
          last_sequence: 0,
          replay_epoch: this.epoch,
          info: { profile_name: this.profile, profile_id: `/profiles/${this.profile}` },
          messages: params.omit_messages
            ? []
            : [
                { role: 'user', content: 'Fixture prompt' },
                { role: 'assistant', content: answer }
              ],
          ...(this.replacement
            ? {
                clarify_batches: [
                  {
                    request_id: 'card',
                    identity: {
                      profile_id: `/profiles/${this.profile}`,
                      authority_epoch: 1,
                      stream_id: 'stream',
                      execution_generation: 1
                    },
                    questions: [
                      { qid: 'q0', question: 'Recovered question?', choices: ['yes', 'no'], multi_select: false }
                    ],
                    answers: {},
                    replayed: true
                  }
                ]
              }
            : {})
        })
      if (this.replacement) {
        this.snapshot = respond
      } else {
        queueMicrotask(() => respond())
      }
    } else {
      queueMicrotask(() => reply({}))
    }
  }

  close() {
    this.readyState = 3
    this.dispatchEvent(new CloseEvent('close', { code: 1000 }))
  }
}

function Wiring({ onGap, afterGap }: { onGap: () => void; afterGap: () => void }) {
  const busyRef = useRef(false)
  const cache = useSessionStateCache({
    activeSessionId: null,
    busyRef,
    selectedStoredSessionId: null,
    setAwaitingResponse: noop,
    setBusy: noop,
    setMessages: noop
  })
  const { activeSessionIdRef, sessionStateByRuntimeIdRef, runtimeIdByStoredSessionIdRef, updateSessionState } = cache
  const { handleGatewayEvent, handleServerRequest } = useMessageStream({
    activeSessionIdRef,
    sessionStateByRuntimeIdRef,
    updateSessionState,
    hydrateFromStoredSession: asyncNoop,
    queryClient,
    refreshHermesConfig: asyncNoop,
    refreshSessions: asyncNoop
  })
  useSessionTileDelegate({
    archiveSession: asyncNoop,
    branchLoadedSession: async () => false,
    branchStoredSession: asyncNoop,
    executeSlashCommand: async () => false,
    removeSession: asyncNoop,
    requestGateway: unexpectedAmbientRequest,
    sessionStateByRuntimeIdRef,
    runtimeIdByStoredSessionIdRef,
    updateSessionState
  })
  useLayoutEffect(() => {
    const dedupe = createGatewayEventDedupe()
    configureGatewayRegistry({
      onEvent: event => {
        if (!dedupe.admit(event)) {
          return
        }
        recordSessionEventScope(event)
        if (event.type === 'session.replay_gap') {
          onGap()
        }
        handleGatewayEvent(event)
        if (event.type === 'session.replay_gap') {
          afterGap()
        }
      },
      onServerRequest: request => {
        handleServerRequest(request)
      }
    })
  }, [afterGap, onGap, handleGatewayEvent, handleServerRequest])
  return null
}

afterEach(() => {
  cleanup()
  closeSecondaryGateways()
  setPrimaryGateway(null)
  configureGatewayRegistry({ onEvent: noop })
  setSessions([])
  _resetSessionOwnerHintsForTests({ storage: true })
  $sessionTiles.set([])
  $sessionStates.set({})
  $clarifyRequests.set({})
  Peer.peers = []
  vi.unstubAllGlobals()
  queryClient.clear()
})

const openRoute = (route = owner) =>
  openGatewayForAgent(route.connectionId, route.profile, { spawnPriority: 'foreground' })
const resumes = (peer: Peer) =>
  peer.calls.filter(({ method }) => method === 'session.resume').map(({ params }) => params)
const emitCursor = (peer: Peer) =>
  peer.event({ type: 'session.info', session_id: 'tile', replay_epoch: peer.epoch, seq: 1, payload: {} })

async function setup(route = owner, beforeGap: () => void = noop, afterGap: () => void = noop) {
  vi.stubGlobal('WebSocket', Peer)
  const getConnectionFor = vi.fn(async ({ connectionId, profile }: typeof owner) => ({
    connectionId,
    mode: 'remote',
    profile,
    authMode: 'token',
    token: 'fixture'
  }))
  vi.stubGlobal('hermesDesktop', {
    getConnectionFor,
    getGatewayWsUrlFor: async ({ connectionId, profile }: typeof owner) =>
      `ws://fixture.invalid/api/ws?ticket=fixture&connection=${connectionId}&profile=${profile}`
  })
  // An always-open ambient gateway that does not own this session. Do not activate the secondary.
  setGatewayState('open')
  const gapBindings: (string | undefined)[] = []
  const recordGap = () => {
    beforeGap()
    gapBindings.push($sessionTiles.get()[0]?.runtimeId)
  }
  $sessionTiles.set([{ storedSessionId: storedId, ownerRoute: route }])
  const tree = (mounted: boolean) => (
    <MemoryRouter>
      <QueryClientProvider client={queryClient}>
        <I18nProvider configClient={null}>
          <Wiring afterGap={afterGap} onGap={recordGap} />
          {mounted && <SessionTilePane storedSessionId={storedId} />}
        </I18nProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )
  const { rerender } = render(tree(true))
  await act(() => openRoute(route))
  await act(async () => {
    await expect.poll(() => $sessionTiles.get()[0]?.runtimeId).toBe('tile')
  })
  const first = Peer.peers[0]!
  await act(async () => {
    emitCursor(first)
  })
  expect(gatewayRouteState(route.connectionId, route.profile).gateway?.getSeqWatermarks()).toEqual({ tile: 1 })
  expect($gatewayState.get()).toBe('open')
  readTranscript.mockClear()
  return { first, gapBindings, getConnectionFor, park: () => rerender(tree(false)) }
}

async function replace(previous: Peer, route = owner, whenOpen?: (peer: Peer) => Promise<void>) {
  const index = Peer.peers.length
  previous.close()
  await openRoute(route)
  const next = Peer.peers[index]!
  await whenOpen?.(next)
  return next
}

async function sendGap(peer: Peer, snapshotRequired = true) {
  await expect.poll(() => peer.gap).toBeTypeOf('function')
  peer.gap!(snapshotRequired)
}

test.each(['tile first', 'gap first'])('retained secondary reconnect recovers the mounted tile (%s)', async order => {
  const gapFirst = order === 'gap first'
  const { first, gapBindings } = await setup(owner, () => {
    if (gapFirst) {
      expect(readTranscript).not.toHaveBeenCalled()
      // Release the ambient gate in the gap's dispatch turn, before React
      // can run the newly enabled mounted pane effect.
      setGatewayState('open')
    }
  })
  let peer!: Peer
  await act(async () => {
    if (gapFirst) {
      setGatewayState('closed')
    }
    peer = await replace(first, owner, gapFirst ? sendGap : undefined)
  })
  if (order === 'tile first') {
    // The mounted effect entered the real delegate and started the REST prefetch.
    expect(readTranscript).toHaveBeenCalledTimes(1)
    expect(resumes(peer)).toEqual([])
    await act(() => sendGap(peer))
  }
  expect(gapBindings).toEqual([undefined])
  await expect.poll(() => peer.snapshot).toBeTypeOf('function')
  expect(resumes(peer)).toEqual([
    expect.objectContaining({ session_id: storedId, profile: owner.profile, omit_messages: false })
  ])
  await act(async () => {
    peer.snapshot!()
  })
  expect($sessionTiles.get()[0]?.runtimeId).toBe('tile')
  expect(screen.getByText('Authoritative answer')).toBeTruthy()
  const card = $clarifyRequests.get().tile
  expect(card?.questions).toMatchObject([{ qid: 'q0', question: 'Recovered question?' }])
  expect($sessionStates.get().tile?.messages.flatMap(message => message.parts)).toContainEqual(
    expect.objectContaining({ type: 'tool-call', toolName: 'clarify', clarifyRequestId: card?.requestId })
  )
  expect(resumes(peer)).toHaveLength(1)
})

test.each(['open', 'closed'] as const)('a successful default replay rebinds once with ambient %s', async ambient => {
  const route = { ...owner, profile: 'default' }
  const { first, gapBindings } = await setup(route)
  let peer!: Peer
  await act(async () => {
    setGatewayState(ambient)
    peer = await replace(first, route, next => sendGap(next, false))
  })
  await expect.poll(() => peer.snapshot).toBeTypeOf('function')
  if (ambient === 'closed') {
    await act(async () => {
      setGatewayState('open')
    })
  }
  expect(resumes(peer)).toEqual([
    expect.objectContaining({ session_id: storedId, profile: 'default', omit_messages: true })
  ])
  await act(async () => {
    peer.snapshot!()
  })
  expect(gapBindings).toEqual([])
  expect($sessionTiles.get()[0]?.runtimeId).toBe('tile')
})

test.each([
  { connectionId: 'fixture', profile: 'sibling' },
  { connectionId: 'other', profile: 'work' }
])('a background gap cannot claim the mounted tile on another route ($connectionId / $profile)', async route => {
  const { first } = await setup()
  await act(async () => {
    await openRoute(route)
    await requestGatewayForAgent(route.connectionId, route.profile, 'session.resume', {
      session_id: 'tile',
      profile: route.profile
    })
    emitCursor(Peer.peers[1]!)
  })
  let peer!: Peer
  await act(async () => {
    peer = await replace(Peer.peers[1]!, route, sendGap)
  })
  await expect.poll(() => peer.snapshot).toBeTypeOf('function')
  expect(resumes(peer)).toEqual([
    expect.objectContaining({ profile: route.profile, omit_messages: true, defer_history: true })
  ])
  expect(resumes(first)).toHaveLength(1)
  expect($sessionTiles.get()[0]?.runtimeId).toBe('tile')
})

test('a parked tile does not claim its background replay gap', async () => {
  const { first, park } = await setup()
  park()
  let peer!: Peer
  await act(async () => {
    peer = await replace(first, owner, sendGap)
  })
  await expect.poll(() => peer.snapshot).toBeTypeOf('function')
  expect(resumes(peer)).toEqual([expect.objectContaining({ omit_messages: true, defer_history: true })])
  expect($sessionTiles.get()[0]?.runtimeId).toBeUndefined()
})

test('a mounted secondary remembers its gap while the unrelated ambient gateway stays closed', async () => {
  const { first, gapBindings } = await setup()
  let peer!: Peer
  await act(async () => {
    setGatewayState('closed')
    peer = await replace(first, owner, sendGap)
  })
  expect(gapBindings).toEqual([undefined])
  expect($gatewayState.get()).toBe('closed')
  expect(readTranscript).not.toHaveBeenCalled()
  expect(resumes(peer)).toEqual([])

  await act(async () => {
    setGatewayState('open')
  })
  await expect.poll(() => peer.snapshot).toBeTypeOf('function')
  expect(resumes(peer)).toEqual([
    expect.objectContaining({ session_id: storedId, profile: owner.profile, omit_messages: false })
  ])
  await act(async () => {
    peer.snapshot!()
  })
  expect(screen.getByText('Authoritative answer')).toBeTruthy()
  expect($clarifyRequests.get().tile?.questions[0]?.qid).toBe('q0')
})

test('a transient redial rejection does not erase a pending full rebind', async () => {
  const { first, getConnectionFor } = await setup()
  let discarded!: Peer
  await act(async () => {
    discarded = await replace(first, owner, sendGap)
  })
  await expect.poll(() => discarded.snapshot).toBeTypeOf('function')
  expect(resumes(discarded)).toEqual([expect.objectContaining({ omit_messages: false })])
  readTranscript.mockClear()

  const { promise: connecting, reject } = Promise.withResolvers<never>()
  const started = Promise.withResolvers<void>()
  getConnectionFor.mockImplementationOnce(() => {
    started.resolve()
    return connecting
  })
  const failure = new Error('Temporary fixture dial failure')
  let interrupted!: Promise<unknown>
  await act(async () => {
    discarded.close()
    interrupted = openRoute().catch((error: unknown) => error)
    await started.promise
  })
  expect(readTranscript).toHaveBeenCalledTimes(1)
  await act(async () => {
    reject(failure)
    expect(await interrupted).toBe(failure)
  })
  expect($gatewayState.get()).toBe('open')
  expect($sessionTiles.get()[0]).not.toHaveProperty('error')

  await act(openRoute)
  const peer = Peer.peers[2]!
  await expect.poll(() => peer.snapshot).toBeTypeOf('function')
  expect(resumes(peer)).toEqual([expect.objectContaining({ session_id: storedId, omit_messages: false })])
  await act(async () => {
    peer.snapshot!()
  })
  expect(screen.getByText('Authoritative answer')).toBeTruthy()
})

test.each(['same socket', 'replaced socket'])('parking an unsent gap claimant on the %s', async socket => {
  // Let the listener claim with the ambient gate open, but close that gate
  // before the real mounted pane gets to launch its effect.
  const { first, park, gapBindings } = await setup(
    owner,
    () => setGatewayState('open'),
    () => setGatewayState('closed')
  )
  let peer!: Peer
  await act(async () => {
    setGatewayState('closed')
    peer = await replace(first, owner, sendGap)
  })
  expect(gapBindings).toEqual([undefined])
  expect(resumes(peer)).toEqual([])
  expect(readTranscript).not.toHaveBeenCalled()

  if (socket === 'replaced socket') {
    let replacement!: Peer
    await act(async () => {
      replacement = await replace(peer)
    })
    park()
    await act(asyncNoop)
    expect(resumes(peer)).toEqual([])
    expect(resumes(replacement)).toEqual([])
    return
  }

  park()
  await expect.poll(() => peer.snapshot).toBeTypeOf('function')
  expect(resumes(peer)).toEqual([
    expect.objectContaining({ session_id: 'tile', profile: owner.profile, defer_history: true, omit_messages: true })
  ])
  await act(async () => {
    peer.snapshot!()
  })
  expect($sessionTiles.get()[0]?.runtimeId).toBeUndefined()
  expect($clarifyRequests.get().tile?.questions[0]?.qid).toBe('q0')
})

test('a reclaim after the rebind settles does not reuse its snapshot', async () => {
  const { first } = await setup()
  let peer!: Peer
  await act(async () => {
    peer = await replace(first, owner, sendGap)
  })
  await expect.poll(() => peer.snapshot).toBeTypeOf('function')
  await act(async () => {
    peer.snapshot!()
  })
  expect($sessionTiles.get()[0]?.runtimeId).toBe('tile')

  await act(async () => {
    peer.event({
      type: 'session.reclaimed',
      session_id: 'tile',
      replay_epoch: peer.epoch,
      seq: 1,
      payload: { session_id: 'tile', stored_session_id: storedId }
    })
  })
  await expect
    .poll(() => resumes(peer))
    .toEqual([
      expect.objectContaining({ session_id: storedId, omit_messages: false }),
      expect.objectContaining({ session_id: storedId, omit_messages: true })
    ])
  expect($sessionTiles.get()[0]?.runtimeId).toBeUndefined()
})

test.each(['replay', 'snapshot'])('a second drop while %s is held cannot reuse the discarded socket', async held => {
  const { first } = await setup()
  let discarded!: Peer
  await act(async () => {
    discarded = await replace(first, owner)
  })
  await expect.poll(() => discarded.gap).toBeTypeOf('function')
  if (held === 'snapshot') {
    await act(() => sendGap(discarded))
    await expect.poll(() => discarded.snapshot).toBeTypeOf('function')
    expect(resumes(discarded)).toEqual([expect.objectContaining({ omit_messages: false })])
  }

  let peer!: Peer
  await act(async () => {
    peer = await replace(discarded, owner, held === 'replay' ? sendGap : undefined)
    discarded.gap!()
    discarded.snapshot?.('Stale answer')
  })
  expect($sessionTiles.get()[0]?.runtimeId).toBeUndefined()
  expect($clarifyRequests.get().tile).toBeUndefined()
  await expect.poll(() => peer.snapshot).toBeTypeOf('function')
  expect(resumes(peer)).toEqual([expect.objectContaining({ omit_messages: false })])
  await act(async () => {
    peer.snapshot!()
  })
  expect(screen.getByText('Authoritative answer')).toBeTruthy()
  expect(screen.queryByText('Stale answer')).toBeNull()
})
