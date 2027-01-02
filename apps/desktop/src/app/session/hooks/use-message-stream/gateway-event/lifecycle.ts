import {
  type GatewayEvent,
  type GatewayEventName,
  type ProjectsChangedPayload,
  registryBackendScopeKey,
  type SessionReclaimedPayload,
  type SessionsChangedPayload
} from '@hermes/shared'
import type { HermesSkin } from '@hermes/shared/skin'

import { invalidateContextBreakdown } from '@/app/shell/hooks/use-context-breakdown'
import type { ClientSessionState } from '@/app/types'
import { finalizeInterruptedMessages, sealOpenToolParts } from '@/lib/chat-messages'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { eventSourceMatchesOwner, gatewayEventSource } from '@/lib/replay-gap-owner'
import { clearClarifyRequest } from '@/store/clarify'
import { $focusedWindowProfile } from '@/store/focused-agent'
import { activeGatewayConnectionId } from '@/store/gateway'
import {
  noteChangeNoticeConnectionReady,
  noteGatewayReady,
  notifyCronChanged,
  notifyPairingChanged,
  notifyPetChanged,
  notifyPlatformsChanged,
  notifyPluginsChanged,
  notifyProjectsChanged,
  notifySessionsChanged,
  notifySetupReady,
  type PetChangeMeta,
  setChangeEventsAvailable
} from '@/store/live-sync'
import { syncBackgroundProfileAvatars } from '@/store/portal-agent-avatar-sync'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { clearAllPrompts, clearApprovalRequest } from '@/store/prompts'
import { handleProviderAuthChanged, hydrateProviderAuthHealth } from '@/store/provider-auth-health'
import { isReclaimRetained, markRuntimeGone, retainAfterReclaim } from '@/store/runtime-gone'
import { $activeSessionId, getSessionOwnerHint, knownSessionOwner, ownerLookupSessionRows, requestSessionResume } from '@/store/session'
import type { SessionOwnerScope } from '@/store/session-request-router'
import { $sessionStates, $sessionTiles, dropSessionState, publishSessionState, sessionTileDelegate, unbindTileRuntime } from '@/store/session-states'
// Leaf import (not the `@/themes` barrel) to avoid pulling the ThemeProvider
// module graph into the gateway event hot path.
import { ingestBackendSkin, retainBackendProfileSkins } from '@/themes/backend-sync'

import type { GatewayEventContext } from './types'

function fromActiveConnection(event: GatewayEvent): boolean {
  return (
    registryBackendScopeKey(event.connectionId ?? null, null) ===
    registryBackendScopeKey(activeGatewayConnectionId(), null)
  )
}

function onGatewayReady(
  ready: GatewayEvent<'gateway.ready'>['payload'],
  event: GatewayEvent,
  activeSource: boolean,
  connectionId: null | string
): void {
  const activeConn = fromActiveConnection(event)
  const activeProfile = $focusedWindowProfile.get()
  const launchProfile = ready?.skin_profile?.trim()
    ? normalizeProfileKey(ready.skin_profile)
    : event.profile?.trim()
      ? normalizeProfileKey(event.profile)
      : null
  const launchIsActive = launchProfile ? launchProfile === activeProfile : activeSource

  if (activeSource || connectionId) {
    const hydrateProfile = launchProfile && launchProfile !== 'default' ? launchProfile : undefined
    void hydrateProviderAuthHealth(hydrateProfile, connectionId)
  }

  // Seed the active skin into the desktop theme registry without applying,
  // so a fresh connect never overrides the user's persisted desktop theme.
  ingestBackendSkin(ready?.skin, {
    apply: false,
    profile: launchProfile,
    activeConnection: activeConn,
    background: activeConn && !launchIsActive,
    connectionId
  })

  // Host-scoped multiplexed connections also report served sibling profiles'
  // active non-default skins, kept per profile so switching to (or booting on)
  // a secondary profile has its custom theme registered immediately.
  if (activeConn && ready?.profile_skins && typeof ready.profile_skins === 'object') {
    const reported = new Set(launchProfile ? [launchProfile] : [])

    for (const [profile, profileSkin] of Object.entries(ready.profile_skins)) {
      const normalized = normalizeProfileKey(profile)
      reported.add(normalized)
      ingestBackendSkin(profileSkin, {
        apply: false,
        profile: normalized,
        background: normalized !== activeProfile,
        connectionId
      })
    }

    // The list is complete: a profile it leaves out went back to the stock skin.
    retainBackendProfileSkins(reported, connectionId)
  }

  // Backends with the change watcher broadcast pet/cron/sessions change
  // events; consumers demote their legacy polls to slow backstops.
  setChangeEventsAvailable(Boolean(ready?.change_events), connectionId)
  noteChangeNoticeConnectionReady(connectionId, ready?.replay_epoch)

  // useBackgroundSync only fetches avatars for the active gateway.
  if (!activeConn && connectionId && isBrowserHostedDesktop()) {
    void syncBackgroundProfileAvatars(connectionId, event.profile)
  }

  if (activeSource) {
    noteGatewayReady() // the onboarding due check counts its way-out budget from here
  }
}

function hasScopedNoticePayload(payload: unknown): boolean {
  if (!payload || typeof payload !== 'object') {
    return false
  }

  const record = payload as { changes?: unknown; profiles?: unknown }

  return (
    (Array.isArray(record.profiles) && record.profiles.length > 0) ||
    (Array.isArray(record.changes) && record.changes.length > 0)
  )
}

function routeScopedChangeNotice(
  kind: 'projects.changed' | 'sessions.changed',
  event: GatewayEvent,
  payload: unknown,
  activeSource: boolean
): void {
  const scoped = hasScopedNoticePayload(payload)
  const eventConn = event.connectionId?.trim() || null

  // Preserve legacy drop semantics for untagged non-active empty notices.
  if (!activeSource && !eventConn && !scoped) {
    return
  }

  const originConnectionId = eventConn ?? (activeSource ? activeGatewayConnectionId() : null)
  const origin = {
    connectionId: originConnectionId,
    replayEpoch: event.replayEpoch ?? event.replay_epoch
  }

  if (!scoped && !activeSource && eventConn) {
    // Secondary connection emitted a legacy empty `{}` notice: scope it to that
    // connection/profile so it never triggers refreshes on the active connection.
    const fallbackProfiles = event.profile?.trim() ? [event.profile.trim()] : null

    if (kind === 'projects.changed') {
      notifyProjectsChanged({ full_refresh: true, profiles: fallbackProfiles }, origin)
    } else {
      notifySessionsChanged({ full_refresh: true, profiles: fallbackProfiles }, origin)
    }

    return
  }

  if (kind === 'projects.changed') {
    notifyProjectsChanged(payload as ProjectsChangedPayload | undefined, origin)
  } else {
    notifySessionsChanged(payload as SessionsChangedPayload | undefined, origin)
  }
}

function onSkinChanged(event: GatewayEvent, payload: unknown, fromActiveSource: () => boolean): void {
  // A runtime skin switch (Hermes activating an authored skin, or `/skin`
  // on another surface). On multiplexed host-scoped sockets the wire payload
  // stamps its owning `profile`: a background profile's skin is kept for that
  // profile without repainting, or replacing the skins of, the active one.
  const skin = payload as HermesSkin | undefined
  const wireProfile = skin?.profile?.trim() ? normalizeProfileKey(skin.profile) : null
  const connectionId = event.connectionId?.trim() || activeGatewayConnectionId()

  if (wireProfile) {
    if (fromActiveConnection(event)) {
      const matchesActive = wireProfile === $focusedWindowProfile.get()
      ingestBackendSkin(skin, { apply: matchesActive, profile: wireProfile, background: !matchesActive, connectionId })
    } else if (event.connectionId?.trim()) {
      // Another gateway's switch: kept for that gateway, painted once it is the one on screen.
      ingestBackendSkin(skin, { apply: false, profile: wireProfile, activeConnection: false, connectionId })
    }
  } else if (fromActiveSource()) {
    // Older senders only identify the socket's profile, which may not be the focused agent.
    const profile = normalizeProfileKey(event.profile ?? $activeGatewayProfile.get())
    const background = profile !== $focusedWindowProfile.get()
    ingestBackendSkin(skin, { apply: !background, profile, background, connectionId })
  }
}

const DIRECT_LIFECYCLE_EVENTS: Partial<Record<GatewayEventName, (ctx: GatewayEventContext) => void>> = {
  // The app has one copy of a plugin's page for all agents, so any of them may say it changed.
  'plugins.changed': () => notifyPluginsChanged(),
  'provider.auth.changed': ({ event }) => handleProviderAuthChanged(event.payload, event.connectionId ?? null),
  'skin.changed': ({ event, fromActiveSource, payload }) => onSkinChanged(event, payload, fromActiveSource)
}

/** Change-watcher broadcasts (server._broadcast_watched_changes): the backend's on-disk signature
 *  moved. Most route to the live-sync ticks the former pollers now subscribe to. */
const CHANGE_NOTICES: Partial<Record<GatewayEventName, (ctx: GatewayEventContext) => void>> = {
  'cron.changed': () => notifyCronChanged(),
  'model_catalog.changed': ({ deps: { queryClient } }) => {
    // TanStack reuses a pending first read on invalidation when the query has no data yet.
    const filters = { queryKey: ['model-options'] }
    void queryClient.cancelQueries(filters).then(() => queryClient.invalidateQueries(filters))
  },
  'pairing.changed': () => notifyPairingChanged(),
  'pet.changed': ({ payload }) => notifyPetChanged(payload as PetChangeMeta | undefined),
  'platforms.changed': () => notifyPlatformsChanged()
}

/** The dead runtime's still-visible activity/tool claims, retired for the held slice. Null when nothing changed to publish. */
function settleDeadRuntimeState(current: ClientSessionState): ClientSessionState | null {
  const hasStreamBubble = current.messages.some(message => message.pending || message.id === current.streamId)
  const messages = sealOpenToolParts(
    hasStreamBubble ? finalizeInterruptedMessages(current.messages, current.streamId) : current.messages
  )
  const dirty =
    current.awaitingResponse ||
    current.busy ||
    current.needsInput ||
    Boolean(current.streamId) ||
    current.turnStartedAt !== null ||
    current.turnLive ||
    current.heartbeatSettledStreamId != null ||
    current.pendingBranchGroup !== null ||
    messages !== current.messages

  if (!dirty) {
    return null
  }

  return {
    ...current,
    messages,
    awaitingResponse: false,
    busy: false,
    heartbeatSettledStreamId: null,
    needsInput: false,
    pendingBranchGroup: null,
    streamId: null,
    turnStartedAt: null,
    turnLive: false
  }
}

function healReclaimedRuntime(runtimeId: string, knownStoredId?: string | null): void {
  // Healing synchronously unbinds tiles, so capture the reader first.
  const held = $sessionTiles.get().some(tile => tile.runtimeId === runtimeId)
  markRuntimeGone(runtimeId, knownStoredId)

  if (held || isReclaimRetained(runtimeId)) {
    return
  }

  // The active view renders directly from this runtime's slice, so dropping it
  // here makes an already-painted chat flash empty until the explicit durable
  // resume rebinds it. Seal its open tool rows and activity flags, and hold
  // the slice until the atom moves off it (see `retainAfterReclaim`).
  if ($activeSessionId.get() === runtimeId) {
    const current = $sessionStates.get()[runtimeId]

    if (current) {
      retainAfterReclaim(runtimeId)

      const settled = settleDeadRuntimeState(current)

      if (settled) {
        publishSessionState(runtimeId, settled)
      }

      return
    }
  }

  dropSessionState(runtimeId)
}

function onSessionReclaimed(ctx: GatewayEventContext): boolean {
  const { deps, event, payload } = ctx

  if (event.type !== 'session.reclaimed') {
    return false
  }

  // The backend reclaimed a live session we may still be holding (idle
  // TTL, LRU cap, or the WS-orphan reap). Without this the runtime id
  // stays cached until something fails against it, which reads as the
  // session vanishing rather than being reclaimed. Drop the cached state
  // now — the stored row is untouched, so the sidebar keeps the
  // conversation and reopening it resumes from the DB.
  const reclaimPayload = payload as SessionReclaimedPayload | undefined
  const reclaimedRuntimeId = String(reclaimPayload?.session_id ?? '')

  // The compression/reclaim lifecycle invalidates the keyed context
  // breakdown so the statusbar gauge refetches instead of serving the
  // pre-compression figure (#94001). The breakdown cache keys on the
  // STORED id; the reclaim payload carries it alongside the runtime id.
  // Coerce and trim once: the payload is untyped wire data, so a non-string or
  // padded value never reaches the healer or the resume path raw.
  const reclaimedStoredId = String(reclaimPayload?.stored_session_id ?? '').trim()

  if (reclaimedRuntimeId) {
    // Heal while the cached stored-id mapping is still intact, then drop if unheld.
    healReclaimedRuntime(reclaimedRuntimeId, reclaimedStoredId || null)
    invalidateContextBreakdown(reclaimedStoredId || reclaimedRuntimeId)
    // A prompt keyed to the dead runtime must not outlive it. The runtime id
    // rotates on every resume (cold/lazy/eager all mint a fresh sid), so the
    // new runtime's turn-end clears can never remove an entry keyed to THIS
    // one — a stale approval would re-mount the floating "needs approval"
    // bar whenever the reclaimed conversation is reopened (#86577).
    clearAllPrompts(reclaimedRuntimeId)
    clearClarifyRequest(undefined, reclaimedRuntimeId)
    // A tile bound to the reclaimed runtime would otherwise render an
    // empty transcript forever: its view reads $sessionStates[runtime]
    // and its resume effect is gated on !runtimeId, so a
    // bound tile never re-resumes (#82620). Unbind it so the effect
    // refires against the intact stored session — and purge the wiring
    // cache's entry, or resumeTile's warm path would hand the dead
    // runtime straight back instead of cold-resuming a live one.
    unbindTileRuntime(reclaimedRuntimeId)
    deps.sessionStateByRuntimeIdRef.current.delete(reclaimedRuntimeId)
  }

  // The row's ended_at moved, so refresh the lists that render it.
  notifySessionsChanged()

  return true
}

export function handleLifecycleEvent(ctx: GatewayEventContext): boolean {
  const { deps, event, payload, fromActiveSource } = ctx

  if (event.type === 'gateway.ready') {
    const active = fromActiveSource()
    const connId = event.connectionId?.trim() || (active ? activeGatewayConnectionId() : null)
    onGatewayReady((event as GatewayEvent<'gateway.ready'>).payload, event, active, connId)

    return true
  }

  const onDirect = DIRECT_LIFECYCLE_EVENTS[event.type]

  if (onDirect) {
    onDirect(ctx)

    return true
  }

  if (event.type === 'setup.ready') {
    // The boot bootstrap (hermes_cli/free_tier_bootstrap.py) resolved the
    // free-tier identity and the inference route, and broadcast once. The
    // payload is only a hint — the status snapshot re-reads `setup.status` /
    // `setup.runtime_check` / `free_tier.status` through its own scoped
    // requester so the chip, strip and onboarding react now rather than on
    // the next ambient tick. Only the active source's boot matters here.
    if (fromActiveSource()) {
      notifySetupReady()
    }

    return true
  }

  if (event.type === 'sessions.changed' || event.type === 'projects.changed') {
    routeScopedChangeNotice(event.type, event, payload, fromActiveSource())

    return true
  }

  const onChangeNotice = CHANGE_NOTICES[event.type]

  if (onChangeNotice) {
    // Only the active source+profile's changes apply — background profile
    // sockets (and other connections' gateways) watch their own homes.
    if (fromActiveSource()) {
      onChangeNotice(ctx)
    }

    return true
  }

  if (event.type === 'approval.cancelled') {
    // The backend dropped pending approvals for a session being interrupted or
    // torn down (#106678) — the deny-resolve is otherwise silent, so a parked
    // prompt card would keep offering Approve/Reject against an approval that
    // no longer exists (the backend answers resolved: 0 and the click looks
    // dead). Clear the parked prompts; the turn's BLOCKED tool result is the
    // in-transcript signal, same as the timeout path.
    const cancelled = (event as GatewayEvent<'approval.cancelled'>).payload
    const runtimeId = String(cancelled?.session_id ?? '')
    const requestIds = (cancelled?.request_ids ?? []).map(id => String(id)).filter(Boolean)

    if (runtimeId && requestIds.length > 0) {
      // A request-id mismatch is a no-op in clear(), so a cancelled id can
      // never wipe a newer prompt re-armed by a live turn on the same session.
      for (const requestId of requestIds) {
        clearApprovalRequest(runtimeId, requestId)
      }
    } else if (runtimeId) {
      // No correlation ids on the wire — drop the session's prompt wholesale.
      clearAllPrompts(runtimeId)
    }

    return true
  }

  if (onSessionReclaimed(ctx)) {
    return true
  }

  return handleReplayGapEvent(ctx)
}

/** session.replay_gap: the owner's replay window no longer covers this
 *  viewer, so re-snapshot the matching pane or tile authoritatively. */
function handleReplayGapEvent(ctx: GatewayEventContext): boolean {
  const { deps, event } = ctx

  if (event.type !== 'session.replay_gap') {
    return false
  }

  const runtimeId = event.session_id || ''

  const storedSessionId = runtimeId ? deps.sessionStateByRuntimeIdRef.current.get(runtimeId)?.storedSessionId : null

  const source = gatewayEventSource(event)

  const ownerForStoredSession = (id: string): SessionOwnerScope =>
    getSessionOwnerHint(id, source) ?? knownSessionOwner(ownerLookupSessionRows(), id)

  if (storedSessionId && runtimeId === deps.activeSessionIdRef.current) {
    const ownerRoute = ownerForStoredSession(storedSessionId)

    if (eventSourceMatchesOwner(source, ownerRoute)) {
      requestSessionResume(storedSessionId, ownerRoute && typeof ownerRoute === 'object' ? ownerRoute : undefined, {
        authoritativeSnapshot: true
      })

      return true
    }
  }

  const tile = $sessionTiles.get().find(candidate => {
    if (candidate.runtimeId !== runtimeId) {
      return false
    }

    return eventSourceMatchesOwner(source, candidate.ownerRoute ?? ownerForStoredSession(candidate.storedSessionId))
  })

  if (tile) {
    void sessionTileDelegate()
      ?.resumeTile(tile.storedSessionId, { authoritativeSnapshot: true })
      .catch(() => undefined)
  }

  return true
}
