import { LOCAL_CONNECTION_ID, registryBackendScopeKey } from '@hermes/shared'
import { atom, batch, computed } from 'nanostores'

import type { HermesConnection } from '@/global'
import { getProfiles, hermesApi, setApiRequestProfile, STARTUP_REQUEST_TIMEOUT_MS } from '@/hermes'
import { browserDraftOwnerFromHash } from '@/lib/browser-session-url'
import { hostHas } from '@/lib/host-capabilities'
import { agentDisplayName, DEFAULT_AGENT_NAME } from '@/lib/machine-label'
import { persistStore } from '@/lib/persist-store'
import { initialGatewayProfile } from '@/lib/platform'
import { sortByProfileOrder as sortProfilesByOrder } from '@/lib/profile-order'
import { invalidateProfileScopedQueries } from '@/lib/query-client'
import {
  arraysEqual,
  persistBoolean,
  persistStringArray,
  persistStringRecord,
  storedBoolean,
  storedStringArray,
  storedStringRecord
} from '@/lib/storage'
import { withTimeout } from '@/lib/with-timeout'
import { $connectionsRegistry, registryConnectionKind } from '@/store/connection-registry-state'
import { $defaultProfileRoute, beginProfilePick } from '@/store/default-profile'
import {
  $freshSessionServed,
  beginPendingDraftPick,
  clearPendingDraftPick,
  noteCommittedDraftOwner,
  requestPreservedDraftReconcile
} from '@/store/draft-url-sync'
import {
  $gateway,
  activeGatewayConnectionId,
  activeGatewayProfileKey,
  ensureGatewayForAgent,
  ensureGatewayForProfile,
  isActivePrimary,
  openGatewayForAgent,
  openGatewayForProfile
} from '@/store/gateway'
import { $gatewayActivationEpoch } from '@/store/gateway-activation-epoch'
import { notifyError } from '@/store/notifications'
import { notifyRemoteOverrideAuthFailure } from '@/store/profile-remote-override'
import { dismissProfileSwitchFailure, invalidateProfileSwitch, trackProfileSwitch } from '@/store/profile-switch-state'
import { exitProjectScope } from '@/store/project-scope'
import { refreshServedAgent } from '@/store/served-agent-refresh'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId,
  clearComposerSelectionOwner,
  setComposerSelectionOwner,
  setConnection
} from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { reloadOpenStarmapGraph, resetStarmapGraph } from '@/store/starmap'
import {
  isProfilePinnedWindow,
  relayedWindowOwnerRoute,
  secondaryWindowOwnerRoute,
  windowConnectionOverride
} from '@/store/windows'
import type { ProfileInfo, UnfinishedProfileDelete } from '@/types/hermes'

import { $sessionListSpansProfiles } from './shell-policy'

// Canonical key for a profile: trimmed, empty → "default". Used everywhere we
// compare a session's owning profile against the live gateway's profile.
export function normalizeProfileKey(name: string | null | undefined): string {
  const value = (name ?? '').trim()

  return value || 'default'
}

/** What the canonical `default` profile is called in the UI. The id itself
 *  stays `default` everywhere (RPC, storage, keys). */
export const DEFAULT_AGENT_DISPLAY_NAME = DEFAULT_AGENT_NAME

/** Presentation-only name for an agent/profile: the default profile reads as the machine's real
 *  name when it has one (e.g. "Spark"), else as `Hermes`. Every other name is returned untouched
 *  (including whitespace — callers that care trim first). Never use the result as an identity. */
export function defaultAgentDisplayName(name: string, machineName?: null | string): string {
  return agentDisplayName(name, machineName)
}

// New agent keeps ASCII ids, so a name like 小助手 becomes `u5c0f-u52a9-u624b` (slugifyProfileName).
const ESCAPED_ID = /(?:^|-)u[0-9a-f]{2,6}(?:-|$)/

/** The title standing in for an escaped id nobody can read, else ''. Any readable id shows as itself: a
 *  rename changes the id and leaves the title behind, so a title in front would hide the new name. */
export function escapedIdTitle(profile: Pick<ProfileInfo, 'bot_title' | 'name'>): string {
  return ESCAPED_ID.test(profile.name) ? (profile.bot_title ?? '').trim() : ''
}

// Presentation-only label: the display_name from profile.yaml when set (e.g. a
// renamed default profile), else the typed name behind an escaped id (#174558),
// else the canonical name — with the untouched
// default profile reading as the machine's real name, or "Hermes" on a
// generic one (`"This device"`, an address). *machineName* is the label of the
// gateway serving that profile. Never used for comparison or routing — canonical
// `name` remains the identity everywhere.
export function profileLabel(
  profile: Pick<ProfileInfo, 'bot_title' | 'display_name' | 'name'>,
  machineName?: null | string
): string {
  return (
    (profile.display_name ?? '').trim() || escapedIdTitle(profile) || defaultAgentDisplayName(profile.name, machineName)
  )
}

// The profile the running local backend is actually scoped to (mirrors
// /api/profiles/active `current`). "default" is the root ~/.hermes. This is the
// display source of truth for the statusbar pill; the desktop's *stored*
// preference (which may be unset) lives in the Electron main process.
export const $activeProfile = atom<string>('default')

// Cached profile list for the picker. Refreshed lazily; the dropdown also
// re-fetches on open so a profile created elsewhere shows up.
const NO_PROFILES: ProfileInfo[] = []
export const $profiles = atom<ProfileInfo[]>(NO_PROFILES)

// The active backend's unfinished profile deletes, which $profiles never lists (see UnfinishedDeletesNotice).
const NO_UNFINISHED_DELETES: UnfinishedProfileDelete[] = []
export const $unfinishedProfileDeletes = atom<UnfinishedProfileDelete[]>(NO_UNFINISHED_DELETES)

// Successful lists belong to their source, not whichever gateway is active
// when a rail renders. A re-home repaints from this cache until the incoming
// source serves its own list, so a failed incoming read can neither borrow the
// outgoing source's profiles nor blank a source we already know.
export const $profilesByConnection = atom<ReadonlyMap<string, ProfileInfo[]>>(new Map())
// The same per-source cache for unfinished deletes, so a source's notices come back with its list.
export const $unfinishedDeletesByConnection = atom<ReadonlyMap<string, UnfinishedProfileDelete[]>>(new Map())

// Registry descriptors carry their connection id (a slug, so it never contains
// ':'); legacy primaries are keyed by endpoint. Null is a reconnect blip (see
// setConnection), not a source. Every local backend is this computer, and so
// is a plugin-run profile's backend (this host answers its profile list): one
// source, so switching between them never blanks the rail.
function profileListSource(connection: HermesConnection | null): null | string {
  if (!connection) {
    return null
  }

  if (connection.connectionId) {
    return connection.connectionId
  }

  if (connection.launcher || (connection.mode ?? 'local') === 'local') {
    return LOCAL_CONNECTION_ID
  }

  return `${connection.mode}:${connection.baseUrl}`
}

export function setActiveProfile(name: string): void {
  $activeProfile.set(name || 'default')
}

// ── Stale-fetch invalidation across backend switches ───────────────────────
// $profiles mirrors the ACTIVE backend's /api/profiles. A connection/mode
// apply (the soft re-home) or a profile/agent activation changes which backend
// that is while a fetch may still be in flight — and a late response from the
// PREVIOUS backend must not clobber the list the new backend just served.
// That was #85731's disappearing rail: applying a different remote/Cloud
// connection let the old (often dying, profile-less) backend's response land
// last, collapsing $profiles and hiding the rail. Bumping the epoch strands
// every in-flight fetch: the response still resolves for its caller, but it
// no longer writes the shared cache ("guard against the past").
let profileListEpoch = 0
let lastProfilesFetchedAt = -Infinity
let lastProfilesFetchedEpoch = -1

export function invalidateProfileListFetches(): void {
  profileListEpoch += 1
  lastProfilesFetchedAt = -Infinity
  lastProfilesFetchedEpoch = -1
  // Detach the single-flight slot too: a caller arriving AFTER a backend
  // switch must start a fresh fetch against the new backend, not ride the
  // previous backend's in-flight retry chain.
  refreshInFlight = null
}

// Single-flight guard: on gateway open both useBackgroundSync and the
// activeGatewayProfile-change effect call refreshActiveProfile() at once, and
// the Manage Profiles panel can join mid-flight. Dedupe so concurrent callers
// share one retry chain instead of stampeding /api/profiles (#70679).
let refreshInFlight: Promise<ProfileInfo[]> | null = null

// A poll that returns the same list must not repaint the rail. `$profiles` feeds
// PortalSidebar (1,700+ fibers), SplashTriggers, ChatIdentityChip, ChatHeader and
// PortalComposer: publishing a fresh array for identical rows froze the app for
// 82–140ms on a no-change /api/profiles response. Compare every field the UI reads
// and keep the previous array identity when nothing moved.
function sameProfileList(prev: ProfileInfo[], next: ProfileInfo[]): boolean {
  return (
    prev.length === next.length &&
    prev.every((profile, index) => {
      const incoming = next[index]

      return (
        incoming !== undefined &&
        profile.bot_title === incoming.bot_title &&
        profile.display_name === incoming.display_name &&
        profile.display_name_from_machine === incoming.display_name_from_machine &&
        profile.has_env === incoming.has_env &&
        profile.is_default === incoming.is_default &&
        profile.model === incoming.model &&
        profile.name === incoming.name &&
        profile.path === incoming.path &&
        profile.provider === incoming.provider &&
        profile.skill_count === incoming.skill_count
      )
    })
  )
}

function sameUnfinishedDeletes(prev: UnfinishedProfileDelete[], next: UnfinishedProfileDelete[]): boolean {
  return (
    prev.length === next.length &&
    prev.every((entry, index) => {
      const incoming = next[index]

      return (
        incoming !== undefined &&
        entry.message === incoming.message &&
        entry.name === incoming.name &&
        entry.path === incoming.path
      )
    })
  )
}

export interface RefreshProfilesOptions {
  /** Reuse the cached `$profiles` list when it was fetched in the current epoch
   *  within this many milliseconds. Omit (or pass `0`) for an authoritative read. */
  maxAgeMs?: number
}

export function refreshProfiles(options?: RefreshProfilesOptions): Promise<ProfileInfo[]> {
  if (refreshInFlight) {
    return refreshInFlight
  }

  const maxAgeMs = options?.maxAgeMs ?? 0

  if (
    maxAgeMs > 0 &&
    lastProfilesFetchedEpoch === profileListEpoch &&
    Date.now() - lastProfilesFetchedAt < maxAgeMs
  ) {
    return Promise.resolve($profiles.get())
  }

  const flight = (async () => {
    const epoch = profileListEpoch
    const connection = $connection.get()
    const source = profileListSource(connection)
    // Read the list over the connection it is filed under. Unscoped, the read
    // rides the ambient REST route, which is still the window's primary while
    // the window sits on another connection: the primary's profile names land
    // under the connection being switched to (its sidebar rows, and a dial per
    // name). A legacy route without a registry id keeps the ambient read.
    const scope = connection?.connectionId ? { connectionId: connection.connectionId } : undefined
    const MAX_RETRIES = 2

    for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
      try {
        const response = await getProfiles(scope)
        const profiles = Array.isArray(response?.profiles) ? response.profiles : []
        const unfinished = response?.unfinished_deletes?.length ? response.unfinished_deletes : NO_UNFINISHED_DELETES

        if (epoch === profileListEpoch && Array.isArray(response?.profiles)) {
          lastProfilesFetchedAt = Date.now()
          lastProfilesFetchedEpoch = epoch
          batch(() => {
            if (source !== null) {
              const byConnection = $profilesByConnection.get()

              if (!sameProfileList(byConnection.get(source) ?? NO_PROFILES, profiles)) {
                $profilesByConnection.set(new Map(byConnection).set(source, profiles))
              }

              const deletesByConnection = $unfinishedDeletesByConnection.get()

              if (!sameUnfinishedDeletes(deletesByConnection.get(source) ?? NO_UNFINISHED_DELETES, unfinished)) {
                $unfinishedDeletesByConnection.set(new Map(deletesByConnection).set(source, unfinished))
              }
            }

            if (!sameProfileList($profiles.get(), profiles)) {
              $profiles.set(profiles)
            }

            if (!sameUnfinishedDeletes($unfinishedProfileDeletes.get(), unfinished)) {
              $unfinishedProfileDeletes.set(unfinished)
            }
          })
        }

        return profiles
      } catch (error) {
        if (attempt === MAX_RETRIES || epoch !== profileListEpoch) {
          // Surface the failure so it's visible in the console — the prior
          // silent catch in refreshActiveProfile() hid global-remote timing
          // races (#70679). A stranded epoch stops retrying against the past.
          console.error(`[profiles] refreshProfiles failed after ${attempt + 1} attempt(s):`, error)

          throw error
        }

        // Back off before retrying: 500ms, then 1000ms. Gives the remote proxy
        // a window to finish routing after WebSocket-ready but pre-HTTP-proxy
        // states (global remote mode, #70679).
        await new Promise(resolve => setTimeout(resolve, 500 * (attempt + 1)))

        // A switch during backoff must not send this old flight to the new
        // ambient REST route, even if its eventual cache write is guarded.
        if (epoch !== profileListEpoch) {
          throw error
        }
      }
    }

    // Unreachable — satisfies TypeScript.
    return []
  })().finally(() => {
    if (refreshInFlight === flight) {
      refreshInFlight = null
    }
  })

  refreshInFlight = flight

  return flight
}

// Source changes can keep the same profile name (default → default), including
// direct agent activations that never run the connection-switch wipe. The
// first published descriptor adopts whatever list is already loaded; a null
// descriptor is a reconnect blip and keeps the current owner (setConnection), so
// `$profiles` always describes this source, whatever `$connection` says.
export const $profilesSource = atom<null | string>(null)

$connection.subscribe(connection => {
  const source = profileListSource(connection)

  if (source === null || source === $profilesSource.get()) {
    return
  }

  if ($profilesSource.get() === null) {
    $profilesSource.set(source)

    return
  }

  invalidateProfileListFetches()
  batch(() => {
    $profilesSource.set(source)
    $profiles.set($profilesByConnection.get().get(source) ?? NO_PROFILES)
    $unfinishedProfileDeletes.set($unfinishedDeletesByConnection.get().get(source) ?? NO_UNFINISHED_DELETES)
  })
})

// ── Rail order ─────────────────────────────────────────────────────────────
// User-defined order for the named (non-default) profile squares in the rail.
// Names absent from the list fall back to alphabetical, appended at the tail —
// so a freshly created profile lands at the end until the user drags it.
const PROFILE_ORDER_STORAGE_KEY = 'hermes.desktop.profileOrder'

export const $profileOrder = atom<string[]>(storedStringArray(PROFILE_ORDER_STORAGE_KEY))

persistStore($profileOrder, (value, options) => persistStringArray(PROFILE_ORDER_STORAGE_KEY, [...value], options), [])

export function setProfileOrder(names: string[]): void {
  if (!arraysEqual($profileOrder.get(), names)) {
    $profileOrder.set(names)
  }
}

// Sort items by the stored order; unordered names alphabetise at the tail.
export function sortByProfileOrder<T extends { name: string }>(items: T[], order: string[]): T[] {
  return sortProfilesByOrder(items, order, item => item.name)
}

// ── Rail colors ────────────────────────────────────────────────────────────
// Optional per-profile color override (long-press a rail square to pick). Absent
// names fall back to the deterministic hue from profileColor(); a local-only
// cosmetic preference, so single-profile users never touch it.
const PROFILE_COLORS_STORAGE_KEY = 'hermes.desktop.profileColors'

export const $profileColors = atom<Record<string, string>>(storedStringRecord(PROFILE_COLORS_STORAGE_KEY))

persistStore($profileColors, (value, options) => persistStringRecord(PROFILE_COLORS_STORAGE_KEY, value, options), {})

// Set (or, with null, clear) a profile's color override.
export function setProfileColor(name: string, color: null | string): void {
  const key = normalizeProfileKey(name)
  const next = { ...$profileColors.get() }

  if (color) {
    next[key] = color
  } else {
    delete next[key]
  }

  $profileColors.set(next)
}

// Carry the rail preferences keyed by profile name across a rename. The stored
// order is what ⌘N resolves against, so a name that stops matching drops the
// profile into the alphabetical tail and silently reassigns every slot below it
// (#130397) — rewrite the entry in place so the position, and the shortcut, hold.
// A new name that already holds a slot absorbs the old one instead of duplicating it.
export function renameProfileInRailPrefs(from: string, to: string): void {
  if (from === to) {
    return
  }

  const order = $profileOrder.get()
  const at = order.indexOf(from)

  if (at >= 0) {
    setProfileOrder(
      order.includes(to) ? order.filter(name => name !== from) : [...order.slice(0, at), to, ...order.slice(at + 1)]
    )
  }

  const colors = $profileColors.get()
  const color = colors[normalizeProfileKey(from)]

  if (color !== undefined) {
    const next = { ...colors }

    delete next[normalizeProfileKey(from)]

    // The surviving name is the surviving identity, so a colour it already carries wins.
    if (next[normalizeProfileKey(to)] === undefined) {
      next[normalizeProfileKey(to)] = color
    }

    $profileColors.set(next)
  }
}

interface ActiveProfileResponse {
  active: string
  current: string
}

// Pull the running backend's current profile + the available profile list.
// Best-effort: failures (backend not up yet) leave the prior values intact.
export async function refreshActiveProfile(): Promise<void> {
  const epoch = profileListEpoch

  try {
    const res = await hermesApi<ActiveProfileResponse>({
      path: '/api/profiles/active',
      timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
    })

    // Same stale-response guard as refreshProfiles: a backend switch mid-fetch
    // means this answer describes the PREVIOUS backend.
    if (epoch === profileListEpoch) {
      setActiveProfile(res.current || 'default')
    }
  } catch {
    // Backend may not be ready; keep the last known value.
  }

  try {
    await refreshProfiles()
  } catch {
    // Leave the cached list in place.
  }
}

// Persist the choice and relaunch the backend under the new HERMES_HOME. The
// main process reloads the window, so this normally never returns to the caller
// (the renderer is torn down). We optimistically reflect the selection first so
// the pill updates instantly if the reload is delayed.
export async function switchProfile(name: string): Promise<void> {
  if (!name || name === $activeProfile.get()) {
    return
  }

  setActiveProfile(name)
  await window.hermesDesktop.profile.set(name)
}

// ── Swap-minimal gateway routing ──────────────────────────────────────────
// One live gateway at a time. When the user opens/sends a session whose profile
// differs from the gateway's current profile, we lazily reconnect the single
// gateway to that profile's backend (spawned on demand by the Electron pool).
// A single-profile user never triggers a swap, so their path is unchanged.

// The profile the live gateway WebSocket is currently connected to. Starts on
// the registry's own initial route (initialGatewayProfile: a browser host's
// serving profile, else default) and follows the primary (window) backend's
// profile once boot adopts it. The gateway registry
// mirrors its own route into this atom via the onActiveRouteChanged callback
// (wired in use-gateway-boot's configureGatewayRegistry), so registry-internal
// eviction fallbacks (connection removal, profile delete) can never
// leave this naming a profile the active socket no longer serves (#89206).
export const $activeGatewayProfile = atom<string>(initialGatewayProfile())

// Profile for the NEXT new chat (chosen via the new-chat picker). null = primary
// / default, so single-profile users are unaffected.
export const $newChatProfile = atom<string | null>(null)
/** The draft's exact owner — the same shape every session-scoped surface
 *  routes by (store/session-request-router SessionOwnerRoute). */
export type AgentProfileRoute = SessionOwnerRoute

// A draft remembers the source it was created for. The active gateway may
// change before the first Send; the draft's owner must not change with it.
export const $newChatRoute = atom<AgentProfileRoute | null>(null)

// The registry source captured TOGETHER with a $newChatProfile intent
// (selectProfile / newSessionInProfile / a connection switch / `/profile`).
// A profile is not a machine-global name: "omar" picked while the remote
// registry source `homelab` is active means homelab::omar — the exact registry
// entry whose WebSocket will mint the runtime. Without this the profile-rail
// path (which deliberately clears $newChatRoute) reduced the owner to the bare
// string "omar", and every follow-up RPC dialed requestGatewayForProfile
// ("omar") — a DIFFERENT socket than the one that created the session —
// and 4001'd "session not found" (#94071). null = the intent dials the legacy
// profile-only path (a v1 primary with no registry identity, or a named
// profile pick on the explicit `local` source — see profilePickConnectionId).
export const $newChatConnectionId = atom<null | string>(null)

// A saved null default explicitly chooses the legacy profile door even while
// a remote source is still active. Ordinary profile picks retain their existing
// source policy; only this pinned intent suppresses the ambient fallback.
let legacyNewChatProfile: null | string = null

// Bumped by every new-chat owner intent (each one captures its source). Async
// work that re-homes the draft late compares it to tell a newer intent from
// its own, even when the newer intent repeats the same route values.
const $newChatIntentRevision = atom(0)

export function currentNewChatIntent(): number {
  return $newChatIntentRevision.get()
}

export function subscribeNewChatIntent(listener: (revision: number) => void): () => void {
  return $newChatIntentRevision.listen(listener)
}

/** Revoke delayed draft work without changing the draft's captured destination. */
export function invalidateNewChatIntent(): void {
  $newChatIntentRevision.set($newChatIntentRevision.get() + 1)
  invalidateProfileSwitch()
}

/** Capture the registry source a new-chat profile intent lands on — by
 *  default the active one; callers that dial a different door (a profile
 *  pick, see profilePickConnectionId) pass the source that door uses. */
export function captureNewChatSource(connectionId: null | string = activeGatewayConnectionId()): void {
  invalidateNewChatIntent()
  legacyNewChatProfile = null
  $newChatConnectionId.set(connectionId)
}

export function pinLegacyNewChatProfile(profile: string): void {
  const target = normalizeProfileKey(profile)
  $newChatProfile.set(target)
  $newChatRoute.set(null)
  captureNewChatSource(null)
  legacyNewChatProfile = target
}

export function isLegacyNewChatProfile(profile: string): boolean {
  return (
    legacyNewChatProfile === normalizeProfileKey(profile) &&
    $newChatProfile.get() === legacyNewChatProfile &&
    $newChatRoute.get() === null &&
    $newChatConnectionId.get() === null
  )
}

/**
 * The registry source a PROFILE PICK dials, mirroring runRailSwitch:
 * a live remote registry source keeps its connection id. Named picks on the
 * explicit `local` source (and the window primary) take the legacy
 * profile-only path (null) so the main process can resolve a per-profile
 * remote override before falling back to a local backend (#94166).
 *
 * Default on that same `local` source is different: it is also the window
 * primary's profile key. The legacy door would activate the remote primary on
 * a VPS-primary desktop, and Bots would show the VPS as Current Gateway.
 * Keep Default on `local` so This-device home stays on This device.
 */
function profilePickConnectionId(profile?: string): null | string {
  // An unsettled window is attached to the registry primary before its active
  // route publishes. Falling through to the legacy profile door there creates
  // the chat on THIS machine's pool (see unsettledPrimaryConnectionId).
  const connectionId = activeGatewayConnectionId() ?? unsettledPrimaryConnectionId()

  if (connectionId && connectionId !== LOCAL_CONNECTION_ID) {
    return connectionId
  }

  if (connectionId === LOCAL_CONNECTION_ID) {
    const key = normalizeProfileKey(profile ?? $newChatProfile.get())

    return key === 'default' ? LOCAL_CONNECTION_ID : null
  }

  return null
}

// The owner a gateway switch in flight is moving to; null while none is.
let switchingTo: null | { connectionId: null | string; profile: string } = null

/** The profile a new chat nobody picked an owner for belongs to: the one the window is moving to
 *  while a switch is in flight, else the active one. A clicked chat is painted before its gateway
 *  switch lands, so the active profile can still be the previous chat's (#170832). */
export function ambientNewChatProfile(): string {
  return normalizeProfileKey(switchingTo?.profile ?? $activeGatewayProfile.get())
}

/**
 * The registry source the window is attached to while its ACTIVE route has not
 * settled yet (boot, an apply/primary swap, an SSH reconnect that reseeded the
 * primary route). `activeGatewayConnectionId()` answers null in that window, and
 * a null owner is the LEGACY profile door: the chat — and every prompt typed in
 * it — is then created on this machine's own pool even though the window belongs
 * to another machine (HADESK-1362). The registry primary is exactly the source
 * the window is dialing, so pin that instead. Null keeps the legacy door for a
 * This-device primary (nothing to pin) and while the registry is still loading
 * (the boot restore publishes the route itself).
 */
function unsettledPrimaryRoute(): AgentProfileRoute | null {
  // Only the window's OWN primary route may be pinned. A legacy local socket
  // for another profile (e.g. 'work') is not the route to the registry's
  // remote primary 'homelab'; pinning it there would move that profile's chat.
  if (!isActivePrimary()) {
    return null
  }

  // Node-side callers have no `window.location`; treat them as an ordinary
  // native window rather than dereferencing it.
  const search = typeof window === 'undefined' ? '' : (window.location?.search ?? '')

  // The Webapp's serving origin is the tab's backend; only a relayed window
  // names another machine. An un-relayed tab must keep its own source.
  if (hostHas('servingOriginConnection') && !relayedWindowOwnerRoute(search)) {
    return null
  }

  // Explicit launch overrides own the route: a secondary pop-out, a peer's
  // connectionId, or a profile-pinned window must not inherit the primary.
  if (secondaryWindowOwnerRoute(search) || windowConnectionOverride() || isProfilePinnedWindow(search)) {
    return null
  }

  // restartOnConnection reloaded onto a target the window itself resolves; the
  // saved startup preference has no say (and the registry primary is not the
  // best guess either).
  if (new URLSearchParams(search).get('restarted') === '1') {
    return null
  }

  // An established backend with no registry id is a RESOLVED legacy route, not
  // an unsettled startup: startup restore deliberately keeps it when an
  // explicit default has no connectionId, or an existing remote backend has no
  // registry match. A transient socket drop does not turn it into the registry
  // primary; reconnecting returns to the same backend and must not strand a
  // pending rail pick or draft on another machine.
  const active = $connection.get()

  if (active && !active.connectionId) {
    return null
  }

  // The saved default is the window's own launch target until its first
  // connection publishes. Use BOTH halves of that pair, and never reinterpret a
  // legacy/local default as the registry's remote primary.
  if (!active) {
    const saved = $defaultProfileRoute.get()

    if (saved) {
      const connectionId = String(saved.connectionId ?? '').trim()

      return connectionId && connectionId !== LOCAL_CONNECTION_ID
        ? { connectionId, profile: normalizeProfileKey(saved.profile) }
        : null
    }
  }

  const primary = String($connectionsRegistry.get()?.primary ?? '').trim()

  return primary && primary !== LOCAL_CONNECTION_ID
    ? { connectionId: primary, profile: ambientNewChatProfile() }
    : null
}

function unsettledPrimaryConnectionId(): null | string {
  return unsettledPrimaryRoute()?.connectionId ?? null
}

/**
 * The EXACT owner route the next new chat is created on, or null for the
 * legacy ambient path. An explicit agent route ($newChatRoute) wins; else,
 * whenever a registry source is live, the (connection, profile) pair is
 * derived from the source captured with the profile intent — falling back to
 * the source a profile pick would dial (an uncaptured intent), or, with no
 * profile intent at all, to the source the window is on or moving to — so session.create,
 * the owner hint, the optimistic row and every later session-scoped RPC name
 * the same registry entry. A legacy profile-only activation yields null.
 */
export function resolveNewChatOwnerRoute(forProfile?: string): AgentProfileRoute | null {
  const explicit = $newChatRoute.get()

  if (explicit && (!forProfile || normalizeProfileKey(explicit.profile) === normalizeProfileKey(forProfile))) {
    return explicit
  }

  const intentProfile = forProfile ? normalizeProfileKey(forProfile) : $newChatProfile.get()

  if (intentProfile && isLegacyNewChatProfile(intentProfile)) {
    return null
  }

  const ambientConnectionId = activeGatewayConnectionId()
  // The unsettled window's saved default names BOTH halves of its startup
  // route; pairing its connection with the ambient profile would create the
  // chat on office::default instead of office::work.
  const unsettled =
    !intentProfile && !switchingTo && ambientConnectionId === null ? unsettledPrimaryRoute() : null
  const connectionId = (
    (intentProfile
      ? ($newChatConnectionId.get() ?? profilePickConnectionId(intentProfile))
      : switchingTo
        ? switchingTo.connectionId
        : (ambientConnectionId ?? unsettled?.connectionId)) ?? ''
  ).trim()

  if (!connectionId) {
    return null
  }

  return {
    connectionId,
    profile: normalizeProfileKey(intentProfile || unsettled?.profile || ambientNewChatProfile())
  }
}

/**
 * The owner route for a surface anchored to a profile the ACTIVE source is
 * rendering (a project tree's "+", #124265). Unlike resolveNewChatOwnerRoute
 * this never consults the new-chat pin's captured source, which a stale pick
 * on another connection would otherwise pair with this profile (right profile,
 * wrong host). null keeps the legacy profile-only path.
 */
export function resolveActiveSourceOwnerRoute(profile: string): AgentProfileRoute | null {
  const key = normalizeProfileKey(profile)
  const connectionId = (profilePickConnectionId(key) ?? '').trim()

  return connectionId ? { connectionId, profile: key } : null
}

// Bumped whenever the open session should be dropped for a fresh new-session
// draft: a profile switch/create (below), or deleting the project that owns the
// currently-open session (store/projects). The chat controller subscribes and
// resets to the intro draft, so we never strand the user in an orphaned view.
export const $freshSessionRequest = atom(0)
export interface FreshSessionRequestOptions {
  /** The user's own New chat, not a reset after a switch or a delete. */
  byHand?: boolean
  preserveRoute?: boolean
  /** False keeps the unsent message of the new chat on screen. */
  rotateFreshDraftKey?: boolean
}

export const $freshSessionRequestOptions = atom<FreshSessionRequestOptions>({})

export function requestFreshSession(options: FreshSessionRequestOptions = {}): void {
  invalidateNewChatIntent()
  $freshSessionRequestOptions.set(options)
  $freshSessionRequest.set($freshSessionRequest.get() + 1)
}

export function markFreshSessionServed(request: number): void {
  $freshSessionServed.set(Math.max($freshSessionServed.get(), request))
}

/** Resolves once the chat controller has served fresh-draft `request` (the
 *  latest by default), so a notice shown after it is not wiped by the reset. */
export function freshSessionServed(request = $freshSessionRequest.get()): Promise<void> {
  if ($freshSessionServed.get() >= request) {
    return Promise.resolve()
  }

  return new Promise(resolve => {
    const stop = $freshSessionServed.listen(served => {
      if (served >= request) {
        stop()
        resolve()
      }
    })
  })
}

// Opening a stored conversation also leaves the failed draft's retry behind.
// Selection can be an automatic launch resume, not a new draft intent.
$selectedStoredSessionId.listen(storedId => {
  if (storedId) {
    invalidateProfileSwitch()
  }
})

// Route profile-scoped REST settings (config/env/skills/tools/model/…) to the
// profile the live gateway is currently on, and drop cached settings from the
// previous profile so pages refetch against the right backend. Fires once
// immediately (no real change → no invalidation), so single-profile users just
// get "default" (→ the primary backend) with no extra fetches.
let _lastRoutedProfile: string | null = null

$activeGatewayProfile.subscribe(value => {
  const key = normalizeProfileKey(value)
  setApiRequestProfile(key)

  if (_lastRoutedProfile !== null && _lastRoutedProfile !== key) {
    // Profile-scoped settings + the unified session list are now stale.
    // Narrowed so account/marketplace/onboarding caches don't refetch on
    // every profile switch.
    invalidateProfileScopedQueries()
    resetStarmapGraph()
    // setApiRequestProfile above already routes requests to the new profile.
    reloadOpenStarmapGraph()
    // /api/profiles now routes to a different backend: strand any in-flight
    // profile-list fetch so the previous backend's late answer can't clobber
    // the rail (the #85731 class — same guard as the connection-apply wipe).
    invalidateProfileListFetches()
  }

  _lastRoutedProfile = key
})

// Target profile while a gateway swap is mid-flight (spawning/reconnecting that
// profile's backend), else null. Behavioural (transcript suppression, the
// gone-session verdict, tile retire calm) and the chat's switch indicator.
// Single-profile users never swap.
export const $gatewaySwapTarget = atom<string | null>(null)

// A new swap supersedes an earlier rail failure: its strip names a switch the
// user has since moved on from. Recovery back to the preserved draft owner opts
// out so the failed pick's Retry affordance remains intact.
let suppressFailureDismissOnSwap = false

$gatewaySwapTarget.listen(target => {
  if (target && !suppressFailureDismissOnSwap) {
    dismissProfileSwitchFailure()
  }
})

// Profile whose wake resolved PAINT-FIRST while the active-profile gate was
// still unsatisfied (#89843): on a shared-remote connection every profile is
// legitimately served through the primary socket, so $activeGatewayProfile
// never moves to the bot's profile and the old gate burned the whole 20s
// hydration budget with the transcript already painted. The stored history is
// shown immediately instead; this atom drives the subtle "Syncing…" affordance
// until the gate catches up (or the next wake supersedes it). Null when no
// paint-first wake is outstanding.
export const $hydrationSyncProfile = atom<string | null>(null)

// ── Hover-intent backend pre-warm ───────────────────────────────────────────
// The pointer entering a profile square in the rail signals the switch a few
// hundred ms before the click lands, so we run the click's route resolution
// then (openGatewayForProfile — without activating). For a local profile that
// is main's shared-primary lookup: it can start or join the host's `gateway ensure`,
// but opens no per-profile backend or secondary socket. A pooled route (isolated
// app, per-profile remote override) or a registry source also gets its socket
// dialed. Main coalesces concurrent dials per scope (BackendDialClaims), so the
// real switch joins in-flight work instead of duplicating it, and a pre-warm
// for an already-open profile is a no-op. Throttled per profile so drive-by
// hovers can't spam dial attempts; failures stay silent here and surface on the
// real switch, which owns retry/error UX.
const PREWARM_MIN_INTERVAL_MS = 60_000

const prewarmedAt = new Map<string, number>()

export function prewarmProfileBackend(name: string, connectionId: null | string = null): void {
  const key = normalizeProfileKey(name)
  const connection = (connectionId ?? '').trim() || null
  const scope = registryBackendScopeKey(connection, key)

  if (
    key === normalizeProfileKey($activeGatewayProfile.get()) &&
    (!connection || connection === activeGatewayConnectionId())
  ) {
    return
  }

  // SSH sources are connect-on-demand (#89756): dialing one bootstraps the
  // tunnel and spawns `hermes -p <profile> serve --isolated` on the remote
  // box, so a hover sweep across the roster spawned one isolated backend per
  // bot and knocked the primary chat over. Only an explicit open may dial SSH.
  if (connection && registryConnectionKind(connection) === 'ssh') {
    return
  }

  const now = Date.now()

  if (now - (prewarmedAt.get(scope) ?? 0) < PREWARM_MIN_INTERVAL_MS) {
    return
  }

  prewarmedAt.set(scope, now)
  // A registry connection prewarms its own gateway; only a local profile dials the primary.
  const dial = connection ? openGatewayForAgent(connection, key) : openGatewayForProfile(key)
  dial.catch(() => undefined)
}

let gatewaySwitch: Promise<void> | null = null

// Bumped by every explicit profile selection (ensureGatewayProfile with a
// target). Boot and connection applies snapshot it before their slow
// descriptor/dial awaits; a selection made in between is newer intent than
// the boot's primary adoption, which must then leave the active route alone
// (T19, #134889: the first secondary click right after boot otherwise flipped
// back to default and the sidebar loaded default's sessions).
let profileSelectionRevision = 0

export function currentProfileSelectionRevision(): number {
  return profileSelectionRevision
}

/**
 * Whether the window shows `profile`, asked once every pick that is still
 * connecting has landed or failed. A job that changes what the window shows
 * for a profile after it waited on something (the redial once the profile's
 * backend has moved, the reconnect once its backend is back) asks this right
 * before each change: a stale async result never overwrites newer intent.
 * Asked in the middle of a pick, the job's own activation would be the newer
 * of the two and the pick would lose to it. A pick that failed leaves the
 * window on the profile, and the job still acts for it.
 */
export async function foregroundShows(profile: string): Promise<boolean> {
  while (gatewaySwitch) {
    await gatewaySwitch.catch(() => undefined)
  }

  return normalizeProfileKey($activeGatewayProfile.get()) === normalizeProfileKey(profile)
}

// Descriptor lookups are IPC round-trips into Electron main. A wedged main
// (the #93454 class: a ticket mint that never answers) must not latch the
// gatewaySwitch mutex — and, through it, every later profile/source switch
// and the switch barrier — so they are bounded and fail open like any other
// lookup failure.
const DESCRIPTOR_LOOKUP_TIMEOUT_MS = 20_000

// The target profile's connection descriptor (mode / baseUrl / …), resolved
// CONCURRENTLY with the socket work so the switch can publish the profile
// pointer and $connection in one frame. Without this, $connection seeds from
// the PRIMARY backend at boot and only refreshes on sleep/wake — activating a
// *background* profile left it describing the primary, with the wrong `mode`
// for everything that branches on local-vs-remote (#46651: path-based
// `image.attach` against a remote gateway, /api/fs/* and /api/media on the
// wrong machine).
//
// Best-effort BY DESIGN (fail open): a failed lookup resolves null, the prior
// descriptor stays, and boot/reconnect resyncs it later. The earlier
// atomic-publish series (#89483) failed the whole switch closed here instead,
// and its decline path turned routine registry churn into dead profile
// clicks (#89622) — reverted in #89785. Do not reintroduce fail-closed
// switching at this seam.
async function resolveConnectionForProfile(profile: string): Promise<HermesConnection | null> {
  const getConnection = window.hermesDesktop?.getConnection

  if (!getConnection) {
    return null
  }

  try {
    return await withTimeout(
      getConnection(profile),
      DESCRIPTOR_LOOKUP_TIMEOUT_MS,
      `Timed out resolving the connection descriptor for profile "${profile}"`
    )
  } catch (err) {
    console.warn('[profile] descriptor lookup for "%s" failed; keeping the previous connection', profile, err)

    return null
  }
}

/** Whether the socket in front already serves this profile. The renderer-side $activeGatewayProfile mirror alone is
 *  not proof of the socket (#89206): see the fast path in `ensureGatewayProfile`. */
function profileRouteAgrees(target: string, forceLegacyRoute = false): boolean {
  // A saved legacy default names a door, not just a profile. A registry
  // source can serve the SAME name without being that legacy backend.
  if (forceLegacyRoute && activeGatewayConnectionId() !== null) {
    return false
  }

  if (normalizeProfileKey($activeGatewayProfile.get()) !== target || $gateway.get()?.connectionState !== 'open') {
    return false
  }

  if (normalizeProfileKey(activeGatewayProfileKey()) === target) {
    return true
  }

  const descriptor = $connection.get()

  return Boolean(descriptor && descriptor.sharedPrimary === true && normalizeProfileKey(descriptor.profile) === target)
}

/** Whether `ensureGatewayAgent(connectionId, profile)` would have nothing to do right now. */
export function gatewayAgentReady(connectionId: null | string | undefined, profile: string): boolean {
  const target = normalizeProfileKey(profile)
  const connection = (connectionId ?? '').trim()

  if (gatewaySwitch) {
    return false
  }

  return connection
    ? $gatewayActivationEpoch.get() === frontActivationEpoch && agentIsInFront(connection, target)
    : profileRouteAgrees(target)
}

// Make `profile`'s backend the active gateway, lazily opening its socket if it
// isn't live yet. Unlike the old single-socket swap, background profiles keep
// their sockets — so their sessions keep streaming concurrently. A null/empty
// target means "no explicit profile" → keep the current gateway (a plain new
// chat stays put; single-profile users never leave the primary).
export async function ensureGatewayProfile(
  profile: string | null | undefined,
  { forceLegacyRoute = false }: { forceLegacyRoute?: boolean } = {}
): Promise<void> {
  if (profile == null || !String(profile).trim()) {
    // "No explicit profile" = use the current gateway. But if an explicit swap
    // (e.g. the user just picked a profile in the switcher) is still in flight,
    // let it settle first so a new chat doesn't race session.create against a
    // half-open socket and land on the wrong backend.
    if (gatewaySwitch) {
      await gatewaySwitch.catch(() => undefined)
    }

    return
  }

  const target = normalizeProfileKey(profile)
  profileSelectionRevision += 1

  // Fast path: only when the REGISTRY's active route — the authority that
  // selects the socket in applyActive — already serves the target. The
  // renderer-side $activeGatewayProfile mirror is not proof of the socket:
  // applyActive can decline an epoch-losing publication while call sites
  // publish the atom anyway, leaving "atom says X, socket serves Y" (the
  // #89206 split-brain — observed live as atom 'default' over a setup-profile
  // socket during the guided-onboarding handoff). Verify the leg we're about
  // to rely on; on disagreement fall through to the full ensure path, which
  // re-activates the socket and leaves the atom and route agreeing. The one
  // sanctioned divergence is the shared-primary (global-remote) route: the
  // registry route stays on the primary while the atom carries the request
  // scope — recognized via the active descriptor so global-remote keeps its
  // fast path instead of re-running the swap on every create.
  const routeAgrees = () => profileRouteAgrees(target, forceLegacyRoute)

  if (!gatewaySwitch && routeAgrees()) {
    return
  }

  // Serialize concurrent activations so rapid session switches cannot race the
  // active pointer. Re-acquire after every wake: multiple waiters can observe
  // the same settled switch, and the first one starts the next switch before
  // the others resume.
  while (gatewaySwitch) {
    await gatewaySwitch.catch(() => undefined)
  }

  if (routeAgrees()) {
    return
  }

  switchingTo = { connectionId: null, profile: target }
  $gatewaySwapTarget.set(target)
  gatewaySwitch = (async () => {
    // A Webapp tab routes on its cached served set, which predates a profile
    // created a moment ago: bring it up to date before either lookup below, so
    // the descriptor and the shared-primary route both see the new profile on
    // the tab's socket. No-op elsewhere, and for a profile the set already has.
    await refreshServedAgent(null, target)

    // ensureGatewayForProfile opens (or reuses) the target's socket and points
    // the active gateway at it — without closing the profile you came from.
    // The descriptor resolves concurrently so nothing awaits between the
    // activation and the publication below: the old post-activation
    // syncConnectionToActiveProfile await left a window where $gateway
    // already targeted the new backend while $connection still described the
    // previous one, and remote-aware paths announced the wrong mode (#46651).
    const [connection] = await Promise.all([resolveConnectionForProfile(target), ensureGatewayForProfile(target)])

    // ONE publication frame. batch() defers Nanostores' notifications to the
    // end of the callback, so the profile pointer and the connection
    // descriptor become visible together; a null descriptor (no bridge, or a
    // failed best-effort lookup) keeps the previous one — fail open.
    //
    // Publish in agreement with the registry's actual outcome: if this
    // activation lost an epoch race (a concurrent eviction/reap re-routed the
    // active socket while we awaited), applyActive declined and the route
    // serves someone else — publishing `target` anyway is what minted the
    // atom-vs-socket split-brain the fast path above now guards against.
    // Shared-primary (global-remote) still publishes `target`: its socket
    // serves every profile and the atom carries the request scope.
    // Everything else publishes the route the registry actually landed on,
    // so the atom and the socket agree and the next ensure retries the swap
    // instead of fast-pathing on a stale claim. Still fail-open (no throw):
    // switching must never turn registry churn into dead profile clicks
    // (#89622).
    const routeKey = normalizeProfileKey(activeGatewayProfileKey())
    const sharedPrimary = connection?.sharedPrimary === true
    const landed = sharedPrimary || routeKey === target

    if (!landed) {
      console.warn(`[profile] gateway activation for "${target}" did not land; active route is "${routeKey}"`)
    }

    batch(() => {
      if (connection && landed) {
        setConnection(connection)
      } else {
        clearComposerSelectionOwner()
      }

      $activeGatewayProfile.set(landed ? target : routeKey)
    })
  })()

  // A failed switch must NOT fall back to the primary socket silently: that
  // would route the user's messages to the wrong profile's backend and cause
  // cross-profile session writes (#81094). The rejection propagates to
  // await-callers (session actions, slash commands) which surface it in their
  // own flows; fire-and-forget callers surface it via their own .catch below.
  try {
    await gatewaySwitch
  } finally {
    gatewaySwitch = null
    switchingTo = null
    $gatewaySwapTarget.set(null)
  }
}

// Registry-aware sibling of syncConnectionToActiveProfile: a connection-scoped
// agent's descriptor comes from getConnectionFor (its SOURCE connection), not
// getConnection (the local pool). Same best-effort, fail-open contract as
// resolveConnectionForProfile: a failed lookup resolves null and keeps the
// previous descriptor.
async function resolveConnectionForAgent(connectionId: string, profile: string): Promise<HermesConnection | null> {
  const getConnectionFor = window.hermesDesktop?.getConnectionFor

  if (!getConnectionFor) {
    return null
  }

  try {
    return await withTimeout(
      getConnectionFor({ connectionId, profile }),
      DESCRIPTOR_LOOKUP_TIMEOUT_MS,
      `Timed out resolving the connection descriptor for agent "${connectionId}:${profile}"`
    )
  } catch (err) {
    console.warn(
      '[profile] descriptor lookup for agent "%s:%s" failed; keeping the previous connection',
      connectionId,
      profile,
      err
    )

    return null
  }
}

// Phase one of the two-phase source switch (store/connections
// selectConnection): dial the (connectionId, profile) socket WITHOUT activating
// it. The active route, $activeGatewayProfile and $connection are untouched, so
// the previous backend stays fully bound and painted while the target
// spawns/connects — a dead target fails HERE and the current source loses
// nothing. The follow-up ensureGatewayAgent then finds the socket open and
// activates it synchronously, which lets the caller sever the previous
// backend's session bindings and publish the new source in the same tick
// (#93937). An already-open target is a no-op.
export async function openGatewayAgent(connectionId: string, profile: string): Promise<void> {
  const connection = connectionId.trim()

  if (!connection) {
    return
  }

  await openGatewayForAgent(connection, normalizeProfileKey(profile), {
    activationLease: true,
    spawnPriority: 'foreground'
  })
}

// Activate a connection-scoped agent's gateway — the (connectionId, profile)
// analogue of ensureGatewayProfile, and the door the SDK's ensureAgent goes
// through. Two invariants the raw store call (ensureGatewayForAgent) does not
// provide on its own:
//  - Every activation moves $activeGatewayProfile and resyncs $connection,
//    exactly like the profile path — otherwise activating an ALREADY-OPEN
//    registry agent left both describing the previous backend, routing
//    /api/fs, /api/media and image.attach to the wrong machine (the same
//    class as #46651) and pointing newSessionInProfile at the stale profile.
//  - Activations share the gatewaySwitch mutex with profile switches, so a
//    rapid agent↔profile (or agent↔agent) interleave can't finish out of
//    order and leave the EARLIER setActive() as the last write.
// Only a null connectionId falls through to the legacy profile path. Explicit
// `local` is a registry identity and must use the genuinely-local route.
//
// `beforeActivate` is the commit hook of the two-phase source switch
// (store/connections selectConnection). It runs INSIDE the serialized
// section, synchronously right before the socket is activated — i.e. after
// every earlier switch has published and before this one does — so the caller
// can sever the previous backend's session bindings at exactly that point
// (#93937). Returning false declines: nothing is activated or published, the
// mutex is released. That is how a switch superseded while queued behind
// another one steps aside without a destructive wipe. Not consulted on the
// null-connectionId profile fallthrough.
export interface EnsureGatewayAgentOptions {
  beforeActivate?: () => boolean
  /** Keep an existing rail-switch failure Retry strip intact while restoring the prior owner. */
  preserveFailureRetry?: boolean
  /** Interactive rail picks surface a failed dial without changing other callers. */
  rejectIfNotActivated?: boolean
  /** Revokes this caller's right to activate or publish after async work. */
  signal?: AbortSignal
}

function releaseWhenAborted(promise: Promise<void>, signal?: AbortSignal): Promise<void> {
  if (!signal) {
    return promise
  }

  if (signal.aborted) {
    return Promise.resolve()
  }

  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }

    const settle = (callback: () => void) => {
      signal.removeEventListener('abort', onAbort)
      callback()
    }

    signal.addEventListener('abort', onAbort, { once: true })
    promise.then(
      () => settle(resolve),
      error => settle(() => reject(error))
    )
  })
}

/** The gateway activation that put the published agent in front. Every activation moves the epoch
 *  on as it starts and it never goes back, so any other one (a Retry still dialing, a removed
 *  connection's fallback) leaves this behind and the next selection takes the full path, which
 *  supersedes it. */
let frontActivationEpoch: null | number = null

/** Whether the open foreground socket, the profile pointer and the published descriptor all name
 *  this agent. Any one of them alone can lag the others (see `ensureGatewayProfile`). */
function agentIsInFront(connectionId: string, target: string): boolean {
  const descriptor = $connection.get()

  if (
    !descriptor ||
    $gateway.get()?.connectionState !== 'open' ||
    activeGatewayConnectionId() !== connectionId ||
    (descriptor.connectionId || (descriptor.mode === 'local' ? 'local' : '')) !== connectionId ||
    normalizeProfileKey($activeGatewayProfile.get()) !== target
  ) {
    return false
  }

  return (
    normalizeProfileKey(activeGatewayProfileKey()) === target ||
    (descriptor.sharedPrimary === true && normalizeProfileKey(descriptor.profile) === target)
  )
}

export async function ensureGatewayAgent(
  connectionId: null | string,
  profile: string,
  { beforeActivate, preserveFailureRetry, rejectIfNotActivated, signal }: EnsureGatewayAgentOptions = {}
): Promise<void> {
  const target = normalizeProfileKey(profile)
  const connection = (connectionId ?? '').trim() || null

  if (!connection) {
    return ensureGatewayProfile(target)
  }

  if (signal?.aborted) {
    return
  }

  profileSelectionRevision += 1

  // Another chat of the agent already in front: nothing to activate. Re-running the switch asked
  // main for the same descriptor and republished $connection, which redrew every mounted chat.
  // A caller with a commit hook still gets its serialized section.
  if (!beforeActivate && gatewayAgentReady(connection, target)) {
    if (!preserveFailureRetry) {
      dismissProfileSwitchFailure()
    }

    setComposerSelectionOwner(connection, target)

    return
  }

  // Serialize against any in-flight profile/agent switch (shared mutex). A
  // loop, not a single await: several waiters wake from the same settled
  // switch, and the first to re-acquire starts a new one the rest must also
  // wait out — otherwise two overlapping activations run interleaved.
  while (gatewaySwitch) {
    await gatewaySwitch.catch(() => undefined)
  }

  if (signal?.aborted) {
    return
  }

  suppressFailureDismissOnSwap = preserveFailureRetry === true
  switchingTo = { connectionId: connection, profile: target }

  try {
    $gatewaySwapTarget.set(target)
  } finally {
    suppressFailureDismissOnSwap = false
  }

  const activationWork = (async () => {
    if (signal?.aborted) {
      return
    }

    // Picked as an agent: an agent created a moment ago is not refused on the set from before.
    await refreshServedAgent(connection, target)

    if (signal?.aborted) {
      return
    }

    if (beforeActivate && !beforeActivate()) {
      return
    }

    // Descriptor resolves concurrently with the dial, same as the profile
    // path, so no await sits between the activation and the publication.
    const activation = signal
      ? ensureGatewayForAgent(connection, target, { signal })
      : ensureGatewayForAgent(connection, target)

    // Both of its routes move the epoch before their first await, so this is this activation's own.
    const activationEpoch = $gatewayActivationEpoch.get()

    const [descriptor, activated] = await Promise.all([resolveConnectionForAgent(connection, target), activation])

    if (signal?.aborted) {
      return
    }

    if (!activated) {
      // Keep every atom on the previous backend. Interactive picks need a
      // rejection for Retry; other callers retain their existing contract.
      console.warn(`[profile] agent gateway activation for "${connection}:${target}" did not land`)

      if (rejectIfNotActivated && activated === false) {
        throw new Error(`Could not activate profile "${target}" on connection "${connection}"`)
      }

      return
    }

    // ONE publication frame, profile pointer + descriptor together. A null
    // descriptor keeps the previous one — fail open, resynced by
    // boot/reconnect later.
    batch(() => {
      if (descriptor) {
        setConnection(descriptor)
      }

      // The activated registry coordinate is authoritative even when the
      // best-effort descriptor lookup failed. Publish it before the profile
      // atom wakes forced model reseeds or a picker can persist a selection.
      setComposerSelectionOwner(connection, target)
      $activeGatewayProfile.set(target)
      frontActivationEpoch = activationEpoch
    })
  })()

  // Cancellation releases the mutex immediately; activationWork remains
  // observed and is ownership-guarded at both gateway and publication seams.
  gatewaySwitch = releaseWhenAborted(activationWork, signal)

  try {
    await gatewaySwitch
  } finally {
    gatewaySwitch = null
    switchingTo = null
    $gatewaySwapTarget.set(null)
  }
}

// ── Sidebar profile scope (the "workspace switcher" model) ─────────────────
// Mirrors how Slack/VS Code/Linear do multi-context: you're "in" one profile at
// a time and the sidebar shows only that profile's sessions (clean rows, no
// per-row tags). The lone exception is an explicit "All profiles" mode that
// fans every profile's sessions into one grouped, browsable list.

export const ALL_PROFILES = '__all__'

/** Normalize a sidebar scope to the profile key used by session and cron queries. */
export const sidebarProfileForScope = (profileScope: string): string =>
  profileScope === ALL_PROFILES ? 'all' : normalizeProfileKey(profileScope)

/** Key a platform total by its Desktop profile route so counts cannot leak across profiles. */
export const messagingTotalsKey = (messagingProfile: string, sourceId: string): string =>
  `${messagingProfile}:${sourceId}`

const SHOW_ALL_PROFILES_STORAGE_KEY = 'hermes.desktop.showAllProfiles'

// Opt-in unified view. When false, scope follows the live gateway profile, so
// single-profile users (who never see the switcher) are completely unaffected.
export const $showAllProfiles = atom<boolean>(storedBoolean(SHOW_ALL_PROFILES_STORAGE_KEY, false))

persistStore($showAllProfiles, (value, options) => persistBoolean(SHOW_ALL_PROFILES_STORAGE_KEY, value, options), false)

// The profile context the sidebar is currently showing: a concrete profile key,
// or ALL_PROFILES for the unified grouped view. Concrete scope is tied to the
// gateway so opening/selecting a profile (which swaps the gateway) moves the
// whole sidebar with it — a real context switch, not a separate filter to keep
// in sync.
export const $profileScope = computed([$showAllProfiles, $activeGatewayProfile], (showAll, gateway) =>
  showAll ? ALL_PROFILES : normalizeProfileKey(gateway)
)

// Browsing every agent must not change the owner of project or settings operations.
export const $sessionListProfileScope = computed([$profileScope, $sessionListSpansProfiles], (scope, spans) =>
  spans ? ALL_PROFILES : scope
)

// Switch the active context to `name`: leave "All profiles" mode, point new
// chats at it, and swap the single live gateway onto its backend (which moves
// $activeGatewayProfile → name, so $profileScope follows).
export function selectProfile(name: string): void {
  const target = normalizeProfileKey(name)
  // Switching profiles (or coming back from the all-profiles browse view) starts
  // fresh; re-tapping the profile you're already in leaves your session be.
  const switching = $showAllProfiles.get() || target !== normalizeProfileKey($activeGatewayProfile.get())
  $showAllProfiles.set(false)
  // Until this switch lands the window has not moved, so New session keeps the
  // default meanwhile (and after a failure) instead of the profile it may never reach.
  const commitPick = beginProfilePick()
  $newChatProfile.set(target)
  $newChatRoute.set(null)
  // Clearing the agent route must NOT discard the registry identity: the pick
  // is made on the source the user is looking at (runRailSwitch
  // dials exactly that pair), so the draft's exact owner is that pair — or the
  // legacy profile-only path when that is the door the pick takes.
  captureNewChatSource(profilePickConnectionId(target))

  if (switching) {
    leaveForeignProjectScope(target)
    requestFreshSession()
  }

  // A profile with a remote override can fail to activate because the remote
  // host rejected its saved token (rotated/revoked). That must surface as a
  // "re-enter token" affordance, never a silently dead profile (#91349).
  // #81094: any other failed switch must be visible too — the profile pill
  // stays on the previous profile and the user learns why the backend is
  // unreachable.
  //
  // The profile rail is a live workspace switch, so it must not call
  // profile.set() and reload the window. Once activation succeeds, remember
  // the selection for the next launch through the persistence-only bridge
  // call instead (#79886). Decided now: the source is the one picked from.
  const shouldRememberStartupProfile = remembersProfilePick(target)

  runRailSwitch(target, `Failed to switch to profile "${target}"`, async () => {
    // The switch landed: the window now works in `target`.
    commitPick()

    if (await shouldRememberStartupProfile) {
      await window.hermesDesktop?.profile?.remember(target)
    }
  })
}

function createPickActivationGuard(intent: number): {
  beforeActivate: () => boolean
  dispose: () => void
  signal: AbortSignal
} {
  const controller = new AbortController()
  const abort = () => {
    clearPendingDraftPick(intent)
    controller.abort()
  }
  const stopIntent = $newChatIntentRevision.listen(revision => {
    if (revision !== intent) {
      abort()
    }
  })
  const stopSelected = $selectedStoredSessionId.listen(sessionId => {
    if (sessionId) {
      abort()
    }
  })
  const stopActive = $activeSessionId.listen(sessionId => {
    if (sessionId) {
      abort()
    }
  })

  return {
    beforeActivate: () => !controller.signal.aborted && currentNewChatIntent() === intent,
    dispose: () => {
      stopIntent()
      stopSelected()
      stopActive()
    },
    signal: controller.signal
  }
}

// Activate a rail pick and surface the outcome: the pending pick drives the
// rail square's spinner, a rejection leaves a retryable failure in the chat's
// switch indicator beside the toast. Retry re-runs only the activation — the
// fresh draft and pins from the original pick still stand.
function runRailSwitch(
  target: string,
  failedTitle: string,
  onActivated?: () => Promise<void>,
  onFailed?: () => void,
  onAttempt?: () => void,
  pickIntent?: number,
  forceLegacyRouteOnRetry = false
): void {
  const connectionId = profilePickConnectionId(target)

  const attempt = (isRetry = false): void => {
    onAttempt?.()
    const guard = pickIntent === undefined ? null : createPickActivationGuard(pickIntent)
    const activation = connectionId
      ? ensureGatewayAgent(connectionId, target, {
          ...(guard ? { beforeActivate: guard.beforeActivate, signal: guard.signal } : {}),
          rejectIfNotActivated: true
        })
      : ensureGatewayProfile(target, isRetry && forceLegacyRouteOnRetry ? { forceLegacyRoute: true } : undefined)

    void trackProfileSwitch(target, activation, () => attempt(true))
      .then(() => {
        if (guard && (guard.signal.aborted || currentNewChatIntent() !== pickIntent)) {
          if (pickIntent !== undefined) {
            clearPendingDraftPick(pickIntent)
          }

          return
        }

        return onActivated?.()
      })
      .catch((error: unknown) => {
        if (pickIntent !== undefined) {
          clearPendingDraftPick(pickIntent)
        }

        if (guard && (guard.signal.aborted || currentNewChatIntent() !== pickIntent)) {
          return
        }

        onFailed?.()

        if (!notifyRemoteOverrideAuthFailure(target, error)) {
          notifyError(error, failedTitle)
        }
      })
      .finally(() => {
        guard?.dispose()
      })
  }

  attempt()
}

// Whether a pick becomes the profile this window starts in next time.
// Electron: only a primary-backend pick of a local profile. Registry-source
// picks name ANOTHER source's profiles, and a per-profile ssh/remote/cloud
// override must never replace the local Desktop startup profile.
// Webapp: every pick. A browser tab has one source, the serving origin — its
// descriptor always reads `remote`, and a default-route boot names it `local`
// — and its startup profile is the tab's own `?profile=`, which `remember`
// rewrites in place. The per-origin default and other tabs are untouched.
function remembersProfilePick(target: string): Promise<boolean> {
  if (hostHas('tabStartupProfile')) {
    return Promise.resolve(true)
  }

  // Decide on the source the pick actually dials, not on the window's current
  // activation: during startup an un-settled remote registry primary (or the
  // saved default's source) makes a rail pick a REMOTE pick even though no
  // active connection exists yet. Remembering it would overwrite this Desktop's
  // local startup profile with another machine's.
  const connectionId = profilePickConnectionId(target)

  return connectionId == null || connectionId === LOCAL_CONNECTION_ID
    ? isLocalDesktopProfile(target)
    : Promise.resolve(false)
}

// Resolve persistence from the saved per-profile Desktop route, rather than the
// live backend descriptor. A descriptor lookup is intentionally best-effort:
// failure must not discard a successful local selection's startup preference.
// Conversely, `ssh`, `remote`, and `cloud` here are per-profile overrides and
// must never replace the local Desktop startup profile.
async function isLocalDesktopProfile(target: string): Promise<boolean> {
  const getConnectionConfig = window.hermesDesktop?.getConnectionConfig

  if (!getConnectionConfig) {
    return true
  }

  try {
    return (await getConnectionConfig(target)).mode === 'local'
  } catch {
    // Preserve the pre-fix local-primary behavior when Electron's config bridge
    // is temporarily unavailable. The next successful config read will still
    // exclude any remote override.
    return true
  }
}

// The hover twin of runRailSwitch: warm the pair the click will dial.
// The bare name resolves on the legacy door, so hovering a remote source's
// `default` warmed This device's instead.
export function prewarmProfilePick(name: string): void {
  prewarmProfileBackend(name, profilePickConnectionId(normalizeProfileKey(name)))
}

// A project id names a row in ONE backend's projects.db. A draft headed for
// another profile (or source) must not resolve its cwd from the scope entered on
// the current one: the fresh draft runs before the gateway swap refreshes the
// project tree, so it would start in the previous profile's project (#54990).
function leaveForeignProjectScope(profile: string, connectionId: null | string = activeGatewayConnectionId()): void {
  if (profile !== normalizeProfileKey($activeGatewayProfile.get()) || connectionId !== activeGatewayConnectionId()) {
    exitProjectScope()
  }
}

// Pin the next new chat to `name` (legacy profile-only door) so session.create
// reads the profile the user clicked "+" under, not whatever
// $activeGatewayProfile holds once an in-flight profile swap settles (#79005).
export function pinNewChatProfile(name: string): string {
  const target = normalizeProfileKey(name)
  $newChatProfile.set(target)
  $newChatRoute.set(null)
  captureNewChatSource(profilePickConnectionId(target))

  return target
}

// Start a fresh session in `name` WITHOUT collapsing the "All profiles" browse
// view. Unlike selectProfile, it leaves $showAllProfiles untouched, so the
// unified sidebar stays put — used by the per-profile "+" in the all-profiles
// session list, where switching scope would throw away the browse state the user
// is in. Points new chats at the profile and opens its backend so the next
// message lands in the right place.
function restorePreservedDraftOwner(owner: AgentProfileRoute): void {
  const profile = normalizeProfileKey(owner.profile)
  $newChatProfile.set(profile)
  $newChatRoute.set({ connectionId: owner.connectionId, profile })
  $newChatConnectionId.set(owner.connectionId)
}

export function newSessionInProfile(name: string, { byHand = true }: { byHand?: boolean } = {}): void {
  // The pick counts once the profile opened (a Retry that lands included).
  const commitPick = beginProfilePick()
  const preservedDraftOwner = browserDraftOwnerFromHash()
  const target = pinNewChatProfile(name)
  leaveForeignProjectScope(target)
  requestFreshSession({ byHand, ...(preservedDraftOwner && { preserveRoute: true }) })
  const intent = currentNewChatIntent()
  const request = $freshSessionRequest.get()
  const pickConnectionId = profilePickConnectionId(target)
  const connectionId = pickConnectionId ?? LOCAL_CONNECTION_ID
  // #81094: surface the failed dial instead of failing silently.
  runRailSwitch(
    target,
    `Failed to open profile "${target}"`,
    async () => {
      if (preservedDraftOwner && currentNewChatIntent() === intent) {
        $newChatProfile.set(target)
        $newChatRoute.set(null)
        $newChatConnectionId.set(pickConnectionId)
      }

      commitPick()
      noteCommittedDraftOwner({ connectionId, profile: target }, intent, request)
    },
    () => {
      if (preservedDraftOwner && currentNewChatIntent() === intent) {
        restorePreservedDraftOwner(preservedDraftOwner)
        requestPreservedDraftReconcile()
      }
    },
    () => {
      if (preservedDraftOwner && currentNewChatIntent() === intent) {
        beginPendingDraftPick(intent)
      }
    },
    intent,
    Boolean(preservedDraftOwner)
  )
}

/** Pin the next new chat to an exact registry agent; session.create reads this route. */
export function pinNewChatRoute(route: AgentProfileRoute): AgentProfileRoute {
  const captured = {
    ...route,
    connectionId: route.connectionId.trim(),
    profile: normalizeProfileKey(route.profile),
    ...(route.targetProfile ? { targetProfile: normalizeProfileKey(route.targetProfile) } : {})
  }

  if (!captured.connectionId) {
    throw new Error('Agent profile route is missing connectionId')
  }

  $newChatProfile.set(captured.profile)
  $newChatRoute.set(captured)
  captureNewChatSource(captured.connectionId)

  return captured
}

/** Start a draft owned by a specific registry agent. Foreground activation is
 * only a presentation step; the route stays attached to the draft for the
 * eventual session.create request. */
export function newSessionInAgent(route: AgentProfileRoute, { byHand = true }: { byHand?: boolean } = {}): void {
  // The pick counts once the agent's backend opened.
  const commitPick = beginProfilePick()
  const preservedDraftOwner = browserDraftOwnerFromHash()
  const captured = pinNewChatRoute(route)
  leaveForeignProjectScope(captured.profile, captured.connectionId)
  requestFreshSession({ byHand, ...(preservedDraftOwner && { preserveRoute: true }) })
  const intent = currentNewChatIntent()
  const request = $freshSessionRequest.get()

  if (preservedDraftOwner) {
    beginPendingDraftPick(intent)
  }

  const guard = createPickActivationGuard(intent)
  // #81094: surface the failed dial instead of failing silently.
  void ensureGatewayAgent(captured.connectionId, captured.profile, {
    beforeActivate: guard.beforeActivate,
    rejectIfNotActivated: true,
    signal: guard.signal
  })
    .then(() => {
      if (guard.signal.aborted || currentNewChatIntent() !== intent) {
        clearPendingDraftPick(intent)

        return
      }

      commitPick()
      noteCommittedDraftOwner(captured, intent, request)
    })
    .catch((error: unknown) => {
      clearPendingDraftPick(intent)

      if (guard.signal.aborted || currentNewChatIntent() !== intent) {
        return
      }

      if (preservedDraftOwner) {
        restorePreservedDraftOwner(preservedDraftOwner)
        requestPreservedDraftReconcile()
      }

      notifyError(error, `Failed to open profile "${captured.profile}"`)
    })
    .finally(() => {
      guard.dispose()
    })
}

export function setShowAllProfiles(value: boolean): void {
  $showAllProfiles.set(value)
}

export function toggleShowAllProfiles(): void {
  $showAllProfiles.set(!$showAllProfiles.get())
}

// ── Hotkey-driven profile switching ────────────────────────────────────────
// Positional + relative navigation for the rail, used by the keybind runtime.
// The ordered list is [default, ...named-in-rail-order]; switching is a no-op
// when the slot is empty so unused ⌘N keys stay harmless.

function orderedProfileKeys(): string[] {
  const profiles = $profiles.get()

  const named = sortByProfileOrder(
    profiles.filter(profile => !profile.is_default),
    $profileOrder.get()
  ).map(profile => normalizeProfileKey(profile.name))

  const hasDefault = profiles.some(profile => profile.is_default)

  return hasDefault ? ['default', ...named] : named
}

// Switch to the default (root ~/.hermes) profile — bound to ⌘1.
export function switchToDefaultProfile(): void {
  const def = $profiles.get().find(profile => profile.is_default)

  selectProfile(def ? def.name : 'default')
}

// Switch to the Nth named (non-default) profile in rail order (1-based).
export function switchProfileToSlot(slot: number): void {
  const named = sortByProfileOrder(
    $profiles.get().filter(profile => !profile.is_default),
    $profileOrder.get()
  )

  const target = named[slot - 1]

  if (target) {
    selectProfile(target.name)
  }
}

// Step to the next/previous profile in the rail, wrapping around.
export function cycleProfile(direction: 1 | -1): void {
  const keys = orderedProfileKeys()

  if (keys.length < 2) {
    return
  }

  const current = $showAllProfiles.get() ? -1 : keys.indexOf(normalizeProfileKey($activeGatewayProfile.get()))
  const start = current < 0 ? (direction === 1 ? -1 : 0) : current
  const next = (start + direction + keys.length) % keys.length

  selectProfile(keys[next])
}

// Bumped to ask the rail to open its "create profile" dialog (the dialog state
// is local to the rail component; this lets a global hotkey trigger it).
export const $profileCreateRequest = atom(0)

export function requestProfileCreate(): void {
  $profileCreateRequest.set($profileCreateRequest.get() + 1)
}
