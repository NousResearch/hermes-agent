import { registryBackendScopeKey } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { createClientSessionState } from '@/lib/chat-runtime'

import { $activeGatewayProfile } from './profile'
import {
  $activeSessionId,
  $awaitingResponse,
  $busy,
  $selectedStoredSessionId,
  $turnStartedAt,
  $unreadFinishedSessionIds
} from './session'
import { stampSecondaryProfileOwner } from './session-event-provenance'
import {
  $attentionSessionIds,
  $sessionStates,
  $stalledSessionIds,
  $workingSessionIds,
  clearAllSessionStates,
  confirmReconnectSettlesExcept,
  dropSessionState,
  liveSessionScopes,
  publishSessionState,
  reconcileBusyStatesOnReconnect,
  recordSessionEventScope,
  SESSION_WATCHDOG_TIMEOUT_MS,
  type SessionTileDelegate,
  setSessionTileDelegate
} from './session-states'
import { $unreadFinishedMarkers } from './session-unread'

function state(over: Partial<ClientSessionState> = {}): ClientSessionState {
  return { ...createClientSessionState(null), storedSessionId: 's1', ...over }
}

// Stand-in for the wiring layer's `retireBusyClaim`: cache keyed by runtime
// id, miss (or idle) → false and no write, hit → write + mirror publish. No
// unset API exists, so `noDelegate` (empty cache) plays "no wiring mounted".
function tileDelegate(cache: Map<string, ClientSessionState>): SessionTileDelegate {
  return {
    retireBusyClaim: runtimeId => {
      const cached = cache.get(runtimeId)

      if (!cached || (!cached.busy && !cached.awaitingResponse)) {
        return false
      }

      const next = { ...cached, awaitingResponse: false, busy: false }

      cache.set(runtimeId, next)
      publishSessionState(runtimeId, next)

      return true
    }
  } as SessionTileDelegate
}

const noDelegate = tileDelegate(new Map())

// The stale-flag half of #53902/#73082: a backend respawn re-mints runtime
// ids, so a pre-reconnect busy state never receives its terminal busy:false
// and the session's running arc stays armed forever. The reconnect paths call
// reconcileBusyStatesOnReconnect to retire those claims.
describe('reconcileBusyStatesOnReconnect', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(0)
    clearAllSessionStates()
    $unreadFinishedSessionIds.set([])
    $selectedStoredSessionId.set(null)
    $activeSessionId.set(null)
    $busy.set(false)
    $turnStartedAt.set(null)
    $awaitingResponse.set(false)
    setSessionTileDelegate(noDelegate)
  })

  afterEach(() => {
    vi.runOnlyPendingTimers()
    vi.useRealTimers()
    clearAllSessionStates()
    $unreadFinishedSessionIds.set([])
    $selectedStoredSessionId.set(null)
    $activeSessionId.set(null)
    $busy.set(false)
    $turnStartedAt.set(null)
    $awaitingResponse.set(false)
    setSessionTileDelegate(noDelegate)
  })

  it('clears a stale busy session on primary reconnect', () => {
    publishSessionState('rt1', state({ busy: true, storedSessionId: 's1' }))
    expect($workingSessionIds.get()).toContain('s1')

    reconcileBusyStatesOnReconnect()

    expect($workingSessionIds.get()).not.toContain('s1')
  })

  it('retires the clock and live claim when the backend cannot finish a pending bubble', () => {
    $activeSessionId.set('rt1')
    publishSessionState('rt1', state({ busy: true, turnStartedAt: 1_000, turnLive: true }))
    $turnStartedAt.set(1_000)

    reconcileBusyStatesOnReconnect()

    expect($sessionStates.get()['rt1']).toMatchObject({ busy: false, turnStartedAt: null, turnLive: false })
    expect($turnStartedAt.get()).toBeNull()
  })

  it('disarms the stall watchdog with the busy claim', () => {
    publishSessionState('rt1', state({ busy: true, storedSessionId: 's1' }))

    reconcileBusyStatesOnReconnect()

    // Without reconcile the watchdog would fire and paint s1 stalled.
    vi.advanceTimersByTime(SESSION_WATCHDOG_TIMEOUT_MS + 1000)
    expect($stalledSessionIds.get()).not.toContain('s1')
  })

  it('preserves needsInput — a blocking prompt is not a stale flag', () => {
    publishSessionState('rt1', state({ busy: true, needsInput: true, storedSessionId: 's1' }))
    expect($attentionSessionIds.get()).toContain('s1')

    reconcileBusyStatesOnReconnect()

    expect($workingSessionIds.get()).not.toContain('s1')
    expect($attentionSessionIds.get()).toContain('s1')
  })

  it('primary reconnect leaves a registry-scoped turn clock alone', () => {
    $activeSessionId.set('rtA')
    publishSessionState('rtA', state({ busy: true, storedSessionId: 'sA', turnStartedAt: 1_000, turnLive: true }))
    recordSessionEventScope({ connectionId: 'connA', profile: 'default', session_id: 'rtA' })
    $turnStartedAt.set(1_000)

    reconcileBusyStatesOnReconnect()

    expect($sessionStates.get()['rtA']).toMatchObject({ busy: true, turnStartedAt: 1_000, turnLive: true })
    expect($turnStartedAt.get()).toBe(1_000)
  })

  it('scoped reconnect retires its own focused turn clock', () => {
    const scope = registryBackendScopeKey('connA', 'default')
    $activeSessionId.set('rtA')
    publishSessionState('rtA', state({ busy: true, storedSessionId: 'sA', turnStartedAt: 1_000, turnLive: true }))
    recordSessionEventScope({ connectionId: 'connA', profile: 'default', session_id: 'rtA' })
    $turnStartedAt.set(1_000)

    reconcileBusyStatesOnReconnect(scope)

    expect($sessionStates.get()['rtA']).toMatchObject({ busy: false, turnStartedAt: null, turnLive: false })
    expect($turnStartedAt.get()).toBeNull()
  })

  it('primary reconcile leaves registry-scoped sessions alone', () => {
    const scope = registryBackendScopeKey('connA', 'default')
    publishSessionState('rtA', state({ busy: true, storedSessionId: 'sA' }))
    recordSessionEventScope({ connectionId: 'connA', profile: 'default', session_id: 'rtA' })
    publishSessionState('rtLocal', state({ busy: true, storedSessionId: 'sLocal' }))

    reconcileBusyStatesOnReconnect()

    expect($workingSessionIds.get()).toContain('sA')
    expect($workingSessionIds.get()).not.toContain('sLocal')

    // And the scoped variant clears ONLY its own connection's sessions.
    reconcileBusyStatesOnReconnect(scope)
    expect($workingSessionIds.get()).not.toContain('sA')
  })

  it('scoped reconcile does not touch other connections or the primary', () => {
    publishSessionState('rtA', state({ busy: true, storedSessionId: 'sA' }))
    recordSessionEventScope({ connectionId: 'connA', profile: 'default', session_id: 'rtA' })
    publishSessionState('rtB', state({ busy: true, storedSessionId: 'sB' }))
    recordSessionEventScope({ connectionId: 'connB', profile: 'default', session_id: 'rtB' })
    publishSessionState('rtLocal', state({ busy: true, storedSessionId: 'sLocal' }))

    reconcileBusyStatesOnReconnect(registryBackendScopeKey('connA', 'default'))

    expect($workingSessionIds.get()).not.toContain('sA')
    expect($workingSessionIds.get()).toContain('sB')
    expect($workingSessionIds.get()).toContain('sLocal')
  })

  it('primary reconcile leaves local-secondary scoped sessions alone, and scoped reconcile clears them (#121865)', () => {
    publishSessionState('rtJody', state({ busy: true, storedSessionId: 'sJody' }))
    const event = stampSecondaryProfileOwner({ session_id: 'rtJody' } as never, 'jody')
    recordSessionEventScope(event)
    publishSessionState('rtLocalPrimary', state({ busy: true, storedSessionId: 'sLocalPrimary' }))

    reconcileBusyStatesOnReconnect()

    expect($workingSessionIds.get()).toContain('sJody')
    expect($workingSessionIds.get()).not.toContain('sLocalPrimary')

    reconcileBusyStatesOnReconnect('jody')
    expect($workingSessionIds.get()).not.toContain('sJody')
  })

  it('liveSessionScopes includes local secondary profiles for busy sessions (#121865)', () => {
    publishSessionState('rtJody', state({ busy: true, storedSessionId: 'sJody' }))
    const event = stampSecondaryProfileOwner({ session_id: 'rtJody' } as never, 'jody')
    recordSessionEventScope(event)

    expect(liveSessionScopes().has('jody')).toBe(true)
  })

  // #93059: the store is a mirror of the wiring cache; downgrading only the
  // mirror leaves the cache busy, and warm resume ORs it over `running: false`.
  it('routes the downgrade through the session-state write path (#93059)', () => {
    const cache = new Map<string, ClientSessionState>()
    const stale = state({ awaitingResponse: true, busy: true, storedSessionId: 's1' })

    cache.set('rt1', stale)
    publishSessionState('rt1', stale)
    setSessionTileDelegate(tileDelegate(cache))
    expect($workingSessionIds.get()).toContain('s1')

    reconcileBusyStatesOnReconnect()

    expect(cache.get('rt1')?.busy).toBe(false)
    expect(cache.get('rt1')?.awaitingResponse).toBe(false)
    expect($workingSessionIds.get()).not.toContain('s1')
  })

  // Cache miss (background-profile rows, cold window): the mirror is still
  // retired and nothing is minted in the cache.
  it('falls back to the mirror when the write path has no state for the runtime', () => {
    const cache = new Map<string, ClientSessionState>()

    publishSessionState('rt1', state({ busy: true, storedSessionId: 's1' }))
    setSessionTileDelegate(tileDelegate(cache))

    reconcileBusyStatesOnReconnect()

    expect(cache.has('rt1')).toBe(false)
    expect($workingSessionIds.get()).not.toContain('s1')
  })

  // With no live slice, PRIMARY_SESSION_VIEW and busyRef fall back to the
  // draft latches — a stuck one silently no-ops Send until restart (#93059).
  it('retires the focused composer latches on primary reconnect (#93059)', () => {
    $busy.set(true)
    $awaitingResponse.set(true)

    reconcileBusyStatesOnReconnect()

    expect($busy.get()).toBe(false)
    expect($awaitingResponse.get()).toBe(false)
  })

  it('a scoped reconcile leaves the focused composer alone', () => {
    // A background socket returning says nothing about the primary composer.
    $busy.set(true)
    $awaitingResponse.set(true)

    reconcileBusyStatesOnReconnect(registryBackendScopeKey('connA', 'default'))

    expect($busy.get()).toBe(true)
    expect($awaitingResponse.get()).toBe(true)
  })

  it('a live turn re-asserting busy after reconcile re-arms the arc', () => {
    const s = state({ busy: true, storedSessionId: 's1' })
    publishSessionState('rt1', s)
    reconcileBusyStatesOnReconnect()
    expect($workingSessionIds.get()).not.toContain('s1')

    // The still-alive backend's next event republishes busy under a live id.
    publishSessionState('rt2', state({ busy: true, storedSessionId: 's1' }))

    expect($workingSessionIds.get()).toContain('s1')
  })

  // #113029: the reconcile downgrade is blind (live turns included), so it must
  // not light the completed-unread dot — that is the green flash mid-turn. An
  // authoritative busy→idle afterwards still does.
  it('does not mark a live turn completed-unread on a routine reconnect', () => {
    publishSessionState('rt1', state({ busy: true, sawAssistantPayload: true, storedSessionId: 's1', turnLive: true }))

    reconcileBusyStatesOnReconnect()
    expect($unreadFinishedSessionIds.get()).not.toContain('s1')

    // The turn is alive: its next stream event re-asserts busy, then finishes.
    publishSessionState('rt1', { ...$sessionStates.get().rt1, busy: true })
    expect($workingSessionIds.get()).toContain('s1')
    expect($unreadFinishedSessionIds.get()).not.toContain('s1')

    publishSessionState('rt1', { ...$sessionStates.get().rt1, busy: false })
    expect($unreadFinishedSessionIds.get()).toContain('s1')
  })

  // A parked completion keeps its socket-proven profile even when the cold
  // runtime is evicted (dropSessionState forgets its owner) before the
  // post-reconnect snapshot confirms it: no loaded row, non-active profile.
  it('a parked completion lands in its owner profile after the runtime is evicted', () => {
    $activeGatewayProfile.set('alpha')
    $unreadFinishedMarkers.set({})
    publishSessionState('rtB', state({ busy: true, sawAssistantPayload: true, storedSessionId: 'sB' }))
    recordSessionEventScope({ connectionId: 'connA', profile: 'beta', session_id: 'rtB' })

    reconcileBusyStatesOnReconnect({ connectionId: 'connA', primary: true })
    expect($unreadFinishedSessionIds.get()).not.toContain('sB')

    dropSessionState('rtB')
    confirmReconnectSettlesExcept(new Set())

    expect($unreadFinishedMarkers.get()).toEqual({ beta: ['sB'] })
  })

  // The only confirm producer for a parked completion is the ACTIVE profile's
  // session.active_list poll, which never lists a background socket's
  // runtimes. Parking a scoped downgrade would therefore lose the dot for a
  // turn that ended while that socket was down; it lights at once instead.
  it('a scoped reconcile lights the unread dot immediately — no poll can confirm it', () => {
    publishSessionState('rtA', state({ busy: true, sawAssistantPayload: true, storedSessionId: 'sA' }))
    recordSessionEventScope({ connectionId: 'connA', profile: 'default', session_id: 'rtA' })

    reconcileBusyStatesOnReconnect(registryBackendScopeKey('connA', 'default'))

    expect($workingSessionIds.get()).not.toContain('sA')
    expect($unreadFinishedSessionIds.get()).toEqual(['sA'])
  })

  // #159809: a registry-identified primary (local OR remote LAN/SSH host) tags
  // every inbound event with its connectionId, so sessionScopeByRuntimeId holds
  // `conn:<id>::<profile>`. Primary reconnect must retire those runtimes while
  // still sparing other connections and any live secondary socket.
  it('primary reconnect with a registry connectionId retires its own scoped runtimes without touching other connections (#159809)', () => {
    const cache = new Map<string, ClientSessionState>()
    const primaryBusy = state({
      awaitingResponse: true,
      busy: true,
      storedSessionId: 'sHomelab',
      turnLive: true,
      turnStartedAt: 1_000
    })
    const otherBusy = state({
      awaitingResponse: true,
      busy: true,
      storedSessionId: 'sOther',
      turnLive: true,
      turnStartedAt: 2_000
    })

    cache.set('rtHomelab', primaryBusy)
    cache.set('rtOther', otherBusy)
    $activeSessionId.set('rtFocused')
    publishSessionState('rtHomelab', primaryBusy)
    recordSessionEventScope({ connectionId: 'homelab', profile: 'default', session_id: 'rtHomelab' })
    publishSessionState('rtOther', otherBusy)
    recordSessionEventScope({ connectionId: 'other-host', profile: 'default', session_id: 'rtOther' })
    setSessionTileDelegate(tileDelegate(cache))

    reconcileBusyStatesOnReconnect({ connectionId: 'homelab', primary: true })

    expect(cache.get('rtHomelab')?.busy).toBe(false)
    expect(cache.get('rtHomelab')?.awaitingResponse).toBe(false)
    expect($sessionStates.get()['rtHomelab']).toMatchObject({ busy: false, turnLive: false, turnStartedAt: null })
    expect($workingSessionIds.get()).not.toContain('sHomelab')
    // Other connection stays untouched.
    expect(cache.get('rtOther')?.busy).toBe(true)
    expect($workingSessionIds.get()).toContain('sOther')
  })

  // The focused chat's reconnect resume answers for its own turn: it re-attaches one still live
  // and clears one that ended while detached (reconnect-resume-barrier.test.tsx, #159809).
  // Retiring it here first orphaned a live turn's stream row beside its saved reply.
  it('primary reconnect leaves the focused tagged runtime to its own resume', () => {
    const cache = new Map<string, ClientSessionState>()
    const focusedLive = state({
      awaitingResponse: true,
      busy: true,
      storedSessionId: 'sFocused',
      streamId: 'stream-1',
      turnLive: true,
      turnStartedAt: 1_000
    })

    cache.set('rtFocused', focusedLive)
    $activeSessionId.set('rtFocused')
    $turnStartedAt.set(1_000)
    publishSessionState('rtFocused', focusedLive)
    recordSessionEventScope({ connectionId: 'homelab', profile: 'default', session_id: 'rtFocused' })
    setSessionTileDelegate(tileDelegate(cache))

    reconcileBusyStatesOnReconnect({ connectionId: 'homelab', primary: true })

    expect(cache.get('rtFocused')).toMatchObject({ busy: true, turnLive: true, streamId: 'stream-1' })
    expect($sessionStates.get()['rtFocused']).toMatchObject({ busy: true, turnLive: true, turnStartedAt: 1_000 })
    expect($turnStartedAt.get()).toBe(1_000)
  })

  it('primary reconnect spares a live secondary socket on the same connectionId (#159809)', () => {
    const primaryBusy = state({ busy: true, storedSessionId: 'sDefault', turnLive: true, turnStartedAt: 1_000 })
    const secondaryBusy = state({ busy: true, storedSessionId: 'sJody', turnLive: true, turnStartedAt: 2_000 })

    publishSessionState('rtDefault', primaryBusy)
    recordSessionEventScope({ connectionId: 'homelab', profile: 'default', session_id: 'rtDefault' })
    publishSessionState('rtJody', secondaryBusy)
    recordSessionEventScope({ connectionId: 'homelab', profile: 'jody', session_id: 'rtJody' })

    const liveSecondaryScope = registryBackendScopeKey('homelab', 'jody')

    reconcileBusyStatesOnReconnect({
      connectionId: 'homelab',
      liveSecondaryScopes: new Set([liveSecondaryScope]),
      primary: true
    })

    expect($sessionStates.get()['rtDefault']?.busy).toBe(false)
    expect($sessionStates.get()['rtJody']?.busy).toBe(true)
    expect($workingSessionIds.get()).toContain('sJody')
    expect($workingSessionIds.get()).not.toContain('sDefault')
  })
})
