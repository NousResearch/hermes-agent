import { atom, computed } from 'nanostores'

import { getConnectionServedProfiles, getProfiles } from '@/api/profiles'
import type { DesktopConnectionsRegistry } from '@/global'
import { browserDraftOwnerFromHash } from '@/lib/browser-session-url'
import { traceIdentityChange } from '@/lib/identity-trace'
import { invalidateProfileScopedQueries } from '@/lib/query-client'
import { persistStringRecord, storedStringRecord } from '@/lib/storage'
import {
  BACKEND_BOOT_WAIT_TIMEOUT_MS,
  isTimeoutError,
  SOURCE_SWITCH_DIAL_TIMEOUT_MS,
  withTimeout
} from '@/lib/with-timeout'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $defaultProfileRoute, refreshDefaultProfile } from '@/store/default-profile'
import {
  type ConnectionSwitchStage,
  noteConnectionSwitch,
  noteConnectionSwitchFailure
} from '@/store/desktop-connection-metrics'
import { $fleetRoster, refreshFleetRoster } from '@/store/fleet-roster'
import { supersedeGatewaySwitch } from '@/store/gateway-switch'
import { keptNewChatOwner, launchKeepsNewChat, newChatWasShown } from '@/store/left-on-new-chat'
import {
  $activeGatewayProfile,
  $freshSessionRequest,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  $showAllProfiles,
  captureNewChatSource,
  currentNewChatIntent,
  ensureGatewayAgent,
  type FreshSessionRequestOptions,
  isLegacyNewChatProfile,
  normalizeProfileKey,
  openGatewayAgent,
  pinLegacyNewChatProfile,
  refreshActiveProfile,
  requestFreshSession
} from '@/store/profile'
import { exitProjectScope } from '@/store/project-scope'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId,
  setActiveSessionId,
  setSelectedStoredSessionId
} from '@/store/session'
import { currentUserSessionOpen, LAUNCH_USER_SESSION_OPEN } from '@/store/session-open-intent'
import { reloadOpenStarmapGraph, resetStarmapGraph } from '@/store/starmap'
import { isPeerInstanceWindow, isRestartedWindow, windowProfileOverride } from '@/store/windows'

import { launchTargetUnreachable, servedProfileSet, startupProfileForConnection } from './startup-profile-restore'

const LAST_PROFILE_STORAGE_KEY = 'hermes.desktop.lastProfileByConnection'

// Every await of a gateway pick is bounded. A wedged spawn, ticket mint,
// handshake or IPC (the #93454 class) must surface as a failed click — not a
// spinner that also swallows every later click on the same gateway. A cold
// dial is the main process's whole remote bring-up chain; see
// SOURCE_SWITCH_DIAL_TIMEOUT_MS in lib/with-timeout.ts for its composition.
const SWITCH_REMEMBER_TIMEOUT_MS = 5_000
// Matches the primary spawn budget: a healthy cold boot publishes well within
// this; anything longer means the primary is not coming and the registry
// restore should stop waiting for it. Shared constant so the boot-class
// budgets can't drift apart (see with-timeout.ts).
const BOOT_DESCRIPTOR_WAIT_TIMEOUT_MS = BACKEND_BOOT_WAIT_TIMEOUT_MS
const REGISTRY_READ_TIMEOUT_MS = 5_000

export { $connectionsRegistry } from '@/store/connection-registry-state'

// Use only the resolved descriptor identity Electron publishes. `primary`
// means the registry default, not necessarily the source this window is using;
// guessing it here would paint the wrong source as active for an unmatched v1
// route or while a legacy main is still resolving the descriptor.
export const $activeConnectionId = computed($connection, connection => connection?.connectionId ?? null)

// The published connection is what plugins stamp rows with; trace it beside
// the active socket ([gateway-route] active) so a disagreement is visible.
$activeConnectionId.listen(id => traceIdentityChange('gateway-route', 'published', `connection=${id ?? '-'}`))

export const $hasMultipleConnections = computed(
  $connectionsRegistry,
  registry => (registry?.connections.length ?? 0) > 1
)

const $lastProfileByConnection = atom<Record<string, string>>(storedStringRecord(LAST_PROFILE_STORAGE_KEY))
// Preserve the per-source preference across the initial Electron descriptor:
// its legacy global profile can briefly be paired with the wrong connection.
const startupLastProfileByConnection = { ...$lastProfileByConnection.get() }
let pendingTarget: null | string = null
// Cancels the pick in flight: aborts its activation and points a draft it
// already re-homed back at the gateway still in front.
let abandonInFlight: (() => void) | null = null
let restoreAttempted = false
let switchRevision = 0

export const $pendingConnectionId = atom<null | string>(null)

$lastProfileByConnection.subscribe(value => persistStringRecord(LAST_PROFILE_STORAGE_KEY, value))
// Main boots the primary before this window exists, so it owns a copy. A
// window imports its earlier record once at boot (initializeConnectionsRegistry),
// then reports only the entries it changes: windows never see each other's
// picks, so a whole-map push from an older window would erase newer ones.
$lastProfileByConnection.listen((value, previous) => {
  for (const [connectionId, profile] of Object.entries(value)) {
    if (previous[connectionId] !== profile) {
      void window.hermesDesktop?.profile?.rememberConnection?.(connectionId, profile)?.catch(() => undefined)
    }
  }
})

const $activeConnectionProfile = computed(
  [$activeConnectionId, $activeGatewayProfile, $connection],
  (connectionId, profile, connection) => ({
    connectionId,
    descriptorProfile: normalizeProfileKey(connection?.profile),
    profile: normalizeProfileKey(profile),
    registryScoped: connection?.registryScoped === true
  })
)

// The CONNECTION twin of profile.ts's $activeGatewayProfile subscription.
// A gateway pick runs no switch reset (only a connection apply does), so this is
// what moves gateway-scoped caches to the picked backend. It fires on the
// actual connection-id change, which applyActive publishes only after the
// request scope (setApiRequestConnection) moved, so the refetches land on the
// backend the tags now name. `listen` (not `subscribe`) skips the mount-time
// fire, and the computed dedupes equal ids, so this only runs on a real switch.
$activeConnectionId.listen(() => {
  invalidateProfileScopedQueries()
  // The star map is a scan of one backend's skills and memory; same-named
  // profiles on two gateways are different graphs.
  resetStarmapGraph()
  reloadOpenStarmapGraph()
})

// Remember one profile per source, so switching machines is a re-home rather
// than a reset to `default`. The map is local UI preference only; Electron
// remains the authority for the connection registry and all secrets.
$activeConnectionProfile.subscribe(({ connectionId, descriptorProfile, profile, registryScoped }) => {
  // A migrated v1 per-profile remote may expose a client-side alias such as
  // "work" while the registered source's actual profile is "default". Only
  // remember a source/profile pair after Electron confirms that exact v2
  // descriptor. This also rejects the brief startup window where the profile
  // atom still carries the previous app run's alias.
  //
  // A local-pool profile pick (selectProfile on This device → the legacy
  // `hermes:connection` IPC) resolves a descriptor WITHOUT the registry-scoped
  // stamp, so requiring the stamp alone would never remember it: the local
  // entry kept whatever stale value a later switch-back recomputed, re-homing
  // the user onto `default` and tripping the post-activation check with a
  // false "did not become active" toast (#104785, regression of #93718).
  // Such a descriptor still names the machine-local registry entry (main
  // resolves a local backend onto the kind:'local' connection id), so treat
  // that id as memory-eligible. Migrated v1 remotes resolve onto remote ids
  // and stay excluded, and the descriptor/profile agreement check below still
  // rejects aliases and the startup window either way.
  const localConnectionId =
    $connectionsRegistry.get()?.connections.find(connection => connection.kind === 'local')?.id ?? null

  const memoryEligible = registryScoped || connectionId === localConnectionId

  if (
    !connectionId ||
    !memoryEligible ||
    descriptorProfile !== profile ||
    $lastProfileByConnection.get()[connectionId] === profile
  ) {
    return
  }

  $lastProfileByConnection.set({ ...$lastProfileByConnection.get(), [connectionId]: profile })
})

/** The fresh-draft request count at window start, the new-chat twin of
 *  LAUNCH_USER_SESSION_OPEN: `$freshSessionRequest` is `atom(0)` and only user
 *  input bumps it, so a window starts at 0. A launch restore compares against
 *  this, not the value it reads once boot reaches the registry: a New chat
 *  started (and sent) in that gap would otherwise become the baseline, and the
 *  restore would replace that live chat with a blank draft on the launch
 *  source. A constant, not a load-time read, so modules that mock
 *  `@/store/profile` without that atom still import this one. */
let launchFreshSessionRequest = 0

/** @internal Reset module-owned preferences and switch coordination for tests. */
export function _resetConnectionsForTests(): void {
  launchFreshSessionRequest = $freshSessionRequest.get()
  $lastProfileByConnection.set({})
  pendingTarget = null
  restoreAttempted = false
  switchRevision = 0
  tentativeRehome = null
  $pendingConnectionId.set(null)
}

// A gateway pick is a new-chat intent on THAT gateway: keep the registry
// identity with the profile so the next create names local::x / <source>::x
// exactly, never a bare profile string. An older explicit agent route must not
// override the selected source. The silent boot restore is not a user choice,
// so it keeps a route the user pinned (gateway-group +) while it was in flight.
function rehomeNewChatDraft(
  profile: string,
  keepExplicitRoute = false,
  connectionId?: string,
  request: FreshSessionRequestOptions = {}
): void {
  $newChatProfile.set(profile)

  if (!keepExplicitRoute) {
    $newChatRoute.set(null)
  }

  captureNewChatSource(connectionId)
  requestFreshSession(request)
}

/** A launch restore that lands on a new chat the window was left on takes its unsent message along:
 *  only the user's own pick starts another draft. */
const rehomeRequest = ({ preserveRoute = false, restore }: SelectConnectionOptions): FreshSessionRequestOptions =>
  restore && newChatWasShown() ? { preserveRoute, rotateFreshDraftKey: false } : { preserveRoute }

/** An unsent new chat that names its agent holds the window there: that agent opens instead
 *  (`useKeptNewChat`), and the launch restore steps aside. */
function keptDraftHoldsWindow(connectionId: string, { goneProfile, restore }: SelectConnectionOptions): boolean {
  const owner = restore && launchKeepsNewChat() ? keptNewChatOwner() : null

  return owner !== null && !(goneProfile && owner.connectionId === connectionId && owner.profile === goneProfile)
}

// Returns what puts the current draft back (an explicit agent route and a
// legacy profile pin included), for a pick whose activation then fails.
function snapshotNewChatDraft(): () => void {
  const profile = $newChatProfile.get()
  const route = $newChatRoute.get()
  const source = $newChatConnectionId.get()
  const legacy = profile !== null && isLegacyNewChatProfile(profile) ? profile : null

  return () => {
    if (legacy !== null) {
      pinLegacyNewChatProfile(legacy)

      return
    }

    $newChatProfile.set(profile)
    $newChatRoute.set(route)
    captureNewChatSource(source)
  }
}

// A pick's tentative draft re-home: the new-chat intent it produced, whether
// the pick's target is active, how to give back the draft from before the
// click, and the intent that give-back produced once it ran.
interface DraftRehome {
  intent: number
  landed: () => boolean
  restore: () => void
  revision: number
  undoneAs: null | number
  request: FreshSessionRequestOptions
}

// The re-home of the latest pick that reached its turn and whose pick has not
// finished (landed or not).
// Activations are serialized, so a pick queued behind it takes its turn right
// after that activation settles, possibly before that pick's caller resumes.
let tentativeRehome: DraftRehome | null = null

// The tentative re-home the draft shows when a pick starts, if any: the pick
// ahead of it whose pick has not finished (landed or not).
function rehomeAhead(draftIntent: number): DraftRehome | null {
  return tentativeRehome?.intent === draftIntent ? tentativeRehome : null
}

// True while no new-chat intent newer than the pick's own start has taken the
// draft over. The pick ahead failing and giving its draft back is not one.
function noNewerDraftIntent(draftIntent: number, ahead: DraftRehome | null): boolean {
  const intent = currentNewChatIntent()

  return intent === draftIntent || (ahead !== null && intent === ahead.undoneAs)
}

function releaseTentativeRehome(revision: number): void {
  if (tentativeRehome?.revision === revision) {
    tentativeRehome = null
  }
}

// What a failed pick gives back. While the draft is still the tentative
// re-home of a pick ahead that did not land, that pick's give-back has not run
// yet, so it is the draft from before that click, not the tentative one.
function draftBeforePick(ahead: DraftRehome | null): () => void {
  if (ahead !== null && ahead.intent === currentNewChatIntent() && !ahead.landed()) {
    return ahead.restore
  }

  return snapshotNewChatDraft()
}

// Gives the draft back, but only while no newer new-chat intent has taken it
// over since the re-home.
function undoDraftRehome(rehome: DraftRehome): void {
  if (currentNewChatIntent() !== rehome.intent) {
    return
  }

  rehome.restore()
  requestFreshSession(rehome.request)
  rehome.undoneAs = currentNewChatIntent()
}

export function setConnectionsRegistry(registry: DesktopConnectionsRegistry): void {
  $connectionsRegistry.set(registry)
}

/** Refresh the renderer cache from Electron's local registry. No backend is contacted. */
export async function refreshConnectionsRegistry(): Promise<DesktopConnectionsRegistry | null> {
  const bridge = window.hermesDesktop?.connections

  if (!bridge) {
    return null
  }

  const registry = await withTimeout(
    bridge.list(),
    REGISTRY_READ_TIMEOUT_MS,
    'Timed out reading the connection registry'
  )

  setConnectionsRegistry(registry)

  return registry
}

async function rememberConnection(connectionId: string): Promise<void> {
  const setLastUsed = window.hermesDesktop?.connections?.setLastUsed

  if (!setLastUsed) {
    return
  }

  try {
    const result = await withTimeout(
      setLastUsed(connectionId),
      SWITCH_REMEMBER_TIMEOUT_MS,
      'Timed out remembering the last-used connection'
    )

    setConnectionsRegistry(result.registry)
  } catch {
    // The source is already usable. A read-only/full userData directory (or
    // a stalled IPC) must not turn a successful backend switch into a false
    // connection failure.
  }
}

/**
 * The sidebar registry initializes in parallel with the primary gateway boot.
 * Wait for main's resolved descriptor before deciding whether the preferred
 * source needs a secondary dial. Otherwise a remote primary can be opened a
 * second time through the registry while the identical primary SSH backend is
 * still publishing its connection identity.
 *
 * Bounded: a primary that never publishes (spawn failure, dead SSH target)
 * must not strand the registry restore forever — after the deadline the
 * restore proceeds exactly as it did before this wait existed. The listener
 * is always torn down so a late descriptor can't leak a dangling resolver.
 */
function waitForInitialConnection(): Promise<void> {
  if ($connection.get()) {
    return Promise.resolve()
  }

  let unlisten: (() => void) | undefined

  const published = new Promise<void>(resolve => {
    unlisten = $connection.listen(connection => {
      if (!connection) {
        return
      }

      unlisten?.()
      resolve()
    })
  })

  return withTimeout(
    published,
    BOOT_DESCRIPTOR_WAIT_TIMEOUT_MS,
    'Timed out waiting for the primary connection descriptor'
  ).catch(error => {
    unlisten?.()

    if (!isTimeoutError(error)) {
      throw error
    }
  })
}

function noteRestoreUnreachable(connectionId: string): void {
  const kind = $connectionsRegistry.get()?.connections.find(entry => entry.id === connectionId)?.kind

  if (kind) {
    noteConnectionSwitch(kind, true, 'failed_dial')
  }
}

/** The silent launch restore lands only while its target can still be reached.
 *  The window shows the source main opened first while the restore dials, and a
 *  down target's dial waits out its readiness budget: once the roster reports
 *  the target down, the window has fallen back, and the target recovering later
 *  must not re-home it (the user may be working there by then). The kept socket
 *  (store/gateway-persistence) still reconnects the target, so its sessions fill
 *  in without moving the window. A profile repair on the gateway already in
 *  front is not a fallback: the window is there, and a cached down row from an
 *  earlier failed read must not leave it on a profile the gateway lacks. */
async function restoreConnection(connectionId: string, selection: SelectConnectionOptions = {}): Promise<void> {
  const options = { ...selection, restore: true }

  if (keptDraftHoldsWindow(connectionId, options)) {
    return
  }

  const crossGateway = $activeConnectionId.get() !== connectionId
  const restore = selectConnection(connectionId, options)
  // selectConnection claims its revision before its first await.
  const revision = switchRevision
  const ownsPick = () => revision === switchRevision && pendingTarget?.startsWith(`${connectionId}::`) === true

  if (!crossGateway || !ownsPick()) {
    return restore
  }

  const off = $fleetRoster.subscribe(roster => {
    if (ownsPick() && launchTargetUnreachable(roster, connectionId)) {
      // The restore's own catch never runs for this pick (abandoning supersedes it): count it here.
      noteRestoreUnreachable(connectionId)
      abandonPick()
    }
  })

  void refreshFleetRoster()

  try {
    await restore
  } finally {
    off()
  }
}

/** Electron's legacy `profile` preference is global, while the restored primary
 *  connection can be remote. Validate that inherited name against the selected
 *  source before treating it as the new session's owner. Callers handle an
 *  explicit default route first; it must never be second-guessed here. */
async function reconcileStartupProfile(
  connectionId: string,
  kind: string | undefined,
  freshSessionRequest: number,
  userOpenSince: number
): Promise<void> {
  if (kind === 'local' || $activeSessionId.get() || $selectedStoredSessionId.get()) {
    return
  }

  const profile = normalizeProfileKey($activeGatewayProfile.get())
  const revision = switchRevision

  // A failed roster read is not evidence the profile is absent. Do not
  // mask a subsequent switch failure as a roster failure, though. The status
  // read names which installed profiles this gateway serves; failed = unknown.
  const [roster, status] = await Promise.all([
    Promise.resolve()
      .then(() => getProfiles({ connectionId }))
      .catch(() => null),
    Promise.resolve()
      .then(() => getConnectionServedProfiles(connectionId))
      .catch(() => null)
  ])

  const unchanged =
    revision === switchRevision &&
    pendingTarget === null &&
    $freshSessionRequest.get() === freshSessionRequest &&
    $activeConnectionId.get() === connectionId &&
    normalizeProfileKey($activeGatewayProfile.get()) === profile &&
    !$activeSessionId.get() &&
    !$selectedStoredSessionId.get()

  if (!roster || !unchanged) {
    return
  }

  const served = servedProfileSet(status)

  const target = startupProfileForConnection(
    profile,
    startupLastProfileByConnection[connectionId],
    roster.profiles,
    served
  )

  if (target) {
    await restoreConnection(connectionId, {
      goneProfile: profile,
      profile: target,
      userOpenSince,
      yieldToOpenedSession: true
    })
  } else if (
    roster.profiles.some(candidate => candidate.name === profile) &&
    (served === null || served.has(profile))
  ) {
    $lastProfileByConnection.set({ ...$lastProfileByConnection.get(), [connectionId]: profile })
  }
}

/** Boot lands on the preferred source: re-validate the live one's profile, or
 *  restore onto it. */
async function restorePreferredConnection(
  preferredId: string,
  kind: string | undefined,
  freshSessionRequest: number,
  userOpenSince: number
): Promise<void> {
  if ($activeConnectionId.get() !== preferredId) {
    await restoreConnection(preferredId, { userOpenSince })

    return
  }

  const revision = switchRevision
  await reconcileStartupProfile(preferredId, kind, freshSessionRequest, userOpenSince)

  // The roster read is a window: a pick that landed meanwhile saved its own
  // source, and the reconcile's own switch already saved this one.
  if (revision === switchRevision && pendingTarget === null && $activeConnectionId.get() === preferredId) {
    await rememberConnection(preferredId)
  }
}

function userActedDuringBoot(freshSessionRequest: number, userOpenSince: number): boolean {
  return (
    switchRevision > 0 ||
    pendingTarget !== null ||
    $freshSessionRequest.get() !== freshSessionRequest ||
    currentUserSessionOpen() !== userOpenSince
  )
}

/**
 * Load the registry once for Sessions and restore the explicit default route,
 * otherwise the last successfully used source. Later registry refreshes stay
 * side-effect free, so editing Settings in another window never changes the
 * active workspace.
 */
function hasExplicitStartupTarget(): boolean {
  return Boolean(
    isPeerInstanceWindow() || isRestartedWindow() || windowProfileOverride() || browserDraftOwnerFromHash()
  )
}

export async function initializeConnectionsRegistry(): Promise<DesktopConnectionsRegistry | null> {
  // Both counted from window start, not from here: a chat can be opened or
  // started before boot reaches the registry.
  const freshSessionRequest = launchFreshSessionRequest
  const userOpenSince = LAUNCH_USER_SESSION_OPEN
  void window.hermesDesktop?.profile?.importConnections?.($lastProfileByConnection.get())?.catch(() => undefined)

  const [registry, defaultLoaded] = await Promise.all([
    refreshConnectionsRegistry(),
    refreshDefaultProfile().then(
      () => true,
      () => false
    )
  ])

  // Main may already have opened the explicit default. A failed preference
  // read is not evidence of an absent preference; keep that live route.
  if (!registry || !defaultLoaded || restoreAttempted || hasExplicitStartupTarget()) {
    return registry
  }

  restoreAttempted = true
  await waitForInitialConnection()

  // The user got there first: a source they picked while boot was settling
  // (statusbar switcher, fleet profile rail), or a chat they opened, is not
  // drift to "restore" over.
  // The launch preference only decides where a window lands when nobody has
  // said otherwise yet.
  if (userActedDuringBoot(freshSessionRequest, userOpenSince)) {
    return registry
  }

  // An explicit default is stronger than the registry's last-used preference,
  // including the last profile remembered on the SAME source. A legacy null
  // route is already resolved by main's ensureBackend(profile), including any
  // per-profile remote override; the registry must not reinterpret it as local.
  const defaultRoute = $defaultProfileRoute.get()

  if (defaultRoute) {
    if ($activeSessionId.get() || $selectedStoredSessionId.get()) {
      return registry
    }

    const connectionId = defaultRoute.connectionId

    if (connectionId === null) {
      return registry
    }

    if (registry.connections.some(connection => connection.id === connectionId)) {
      await restoreConnection(connectionId, { profile: defaultRoute.profile, userOpenSince })
    }

    return $connectionsRegistry.get() ?? registry
  }

  const lastUsed = registry.connections.some(connection => connection.id === registry.lastUsed)
    ? registry.lastUsed
    : registry.primary

  const preferredId = registry.launchMode === 'last-used' ? lastUsed : registry.primary
  const preferred = registry.connections.find(connection => connection.id === preferredId)
  const live = $connection.get()

  // An unqualified local descriptor is the post-update empty-backend boot, not
  // a v1 remote the registry cannot name. launchMode=primary must still select
  // the registered SSH/remote primary instead of staying on that local spawn.
  const replaceUnqualifiedLocal =
    live?.mode === 'local' &&
    $activeConnectionId.get() === null &&
    registry.launchMode !== 'last-used' &&
    Boolean(preferred && preferred.kind !== 'local')

  if (live && $activeConnectionId.get() === null && !replaceUnqualifiedLocal) {
    return registry
  }

  if (!preferredId) {
    return registry
  }

  await restorePreferredConnection(preferredId, preferred?.kind, freshSessionRequest, userOpenSince)

  return $connectionsRegistry.get() ?? registry
}

/**
 * Re-scope Sessions to one registered gateway, landing on the profile the
 * caller names or the one last used there.
 *
 * Every registered gateway is already connected (store/gateway-persistence),
 * so this is the same live activation a profile pick or a cross-gateway resume
 * makes: no session wipe, no barrier, no confirm. A gateway that is down fails
 * at the open, before anything in front is touched. Sessions on the gateway left
 * behind keep streaming on their own sockets, and the lists re-read for the
 * new scope because the active connection id moved. Session RPCs route by
 * their owner (connection, profile), never by the gateway in front, so nothing
 * bound to the previous gateway has to be severed first.
 *
 * Overlap: a newer click supersedes an older one at any point. A superseded
 * activation still queued behind another declines (beforeActivate), so the
 * user never flips through it; one that times out loses its right to publish.
 */
export interface SelectConnectionOptions {
  /** The startup profile re-home only: the profile the gateway turned out not to have. */
  goneProfile?: string
  /** Land on this profile of the target source instead of the one last used
   *  there. The fleet profile rail passes the exact square the user clicked. */
  profile?: null | string
  /** Reset the chat behind a settings page without navigating away from it. */
  preserveRoute?: boolean
  /** This call restores the source the window launched on; it is not a switch
   *  the user asked for, so the persisted "All profiles" browse mode must be
   *  left alone. The boot path passes it explicitly: the old inference
   *  (`$activeConnectionId` still null) only held while nothing had published a
   *  source yet, so a second restore pass — the normal case, because main opens
   *  the local backend before the registry settles — read as user-initiated. */
  restore?: boolean
  /** The launch restores: the user-open revision (store/session-open-intent)
   *  at window start. A chat the person opened since then wins over the
   *  restore, however early it was opened; a chat selected automatically (the
   *  cold-start route resume) does not bump it, so the restore still lands. */
  userOpenSince?: number
  /** The startup profile re-home only: it gives way to a conversation opened
   *  while it dials. Other silent restores keep main's behaviour (the restore
   *  wins), since a session selected during them may itself be automatic. */
  yieldToOpenedSession?: boolean
}

/** A launch restore never closes a conversation the person opened, and the
 *  startup re-home never closes one opened while it dialed. */
function restoreYields(connectionId: string, options: SelectConnectionOptions, openedSession: string): boolean {
  // Typed while it dialed.
  if (keptDraftHoldsWindow(connectionId, options)) {
    return true
  }

  if (options.userOpenSince !== undefined && currentUserSessionOpen() !== options.userOpenSince) {
    return true
  }

  return options.yieldToOpenedSession === true && openSessionKey() !== openedSession
}

/** The pick in flight loses ownership: its late steps see a newer revision. */
function abandonPick(): void {
  abandonInFlight?.()
  abandonInFlight = null
  switchRevision += 1
  pendingTarget = null
  $pendingConnectionId.set(null)
}

function openSessionKey(): string {
  return `${$activeSessionId.get() ?? ''}\u0000${$selectedStoredSessionId.get() ?? ''}`
}

/** The silent boot restore, by its caller's word, or (first pass, before any
 *  source is published) by the old null-id inference. */
function isBootRestore(options: SelectConnectionOptions): boolean {
  return options.restore === true || (pendingTarget === null && $activeConnectionId.get() === null)
}

/** The requested pair is already live, so nothing was switched: `selectConnection`
 *  only reaches this with `switching` true because "All profiles" is on. A user
 *  pick collapses the browse view; a boot restore leaves it alone, since
 *  collapsing it here dropped the user back to a single profile at every launch. */
async function settleLivePair(
  connectionId: string,
  targetProfile: string,
  restoreOnBoot: boolean,
  options: SelectConnectionOptions
): Promise<void> {
  if (!restoreOnBoot) {
    $showAllProfiles.set(false)
  }

  rehomeNewChatDraft(targetProfile, false, undefined, rehomeRequest(options))
  await rememberConnection(connectionId)
}

// A kept socket can outlive cookie/native OAuth REST auth. Prove the cheapest
// protected read before the draft is replaced; the exact failure reaches the
// caller (network failures are not sign-in errors).
async function proveRestSignIn(
  target: { authMode?: string; id: string; kind: string },
  profile: string,
  timeoutMessage: string
): Promise<void> {
  if (target.authMode === 'oauth' && (target.kind === 'remote' || target.kind === 'cloud')) {
    await withTimeout(getProfiles({ connectionId: target.id, profile }), SOURCE_SWITCH_DIAL_TIMEOUT_MS, timeoutMessage)
  }
}

export async function selectConnection(connectionId: string, options: SelectConnectionOptions = {}): Promise<void> {
  const registry = $connectionsRegistry.get()
  const targetConnection = registry?.connections.find(connection => connection.id === connectionId)

  if (!registry || !targetConnection) {
    return
  }

  // A user-initiated source switch collapses "All profiles" browse mode: the
  // picker is a concrete-source action. The silent boot-time restore (below,
  // from initializeConnectionsRegistry) is not — it must leave the persisted
  // browse-mode preference alone so it survives restart (#93197). The caller
  // that knows it is restoring says so; the null-id inference stays as the
  // fallback for the first pass, when no source has been published yet.
  const restoreOnBoot = isBootRestore(options)

  const currentConnectionId = $activeConnectionId.get()
  const currentProfile = normalizeProfileKey($activeGatewayProfile.get())
  const explicitProfile = String(options.profile ?? '').trim()

  const targetProfile = normalizeProfileKey(
    explicitProfile || ($lastProfileByConnection.get()[connectionId] ?? 'default')
  )

  const targetKey = `${connectionId}::${targetProfile}`

  // The primary local descriptor (startHermes) historically publishes without
  // a profile of its own; a profile-less descriptor on the source we are
  // landing must not strand the switch — the activation already published the
  // route we asked for, so trust it for the same source instead of comparing
  // against a "default" it never meant.
  const targetIsActive = () => {
    const active = $connection.get()

    if (active?.connectionId !== connectionId) {
      return false
    }

    const activeProfile = active.profile === undefined ? null : normalizeProfileKey(active.profile)

    return activeProfile === null || activeProfile === targetProfile
  }

  if (pendingTarget === targetKey) {
    return
  }

  const switching =
    pendingTarget !== null ||
    $showAllProfiles.get() ||
    currentConnectionId !== connectionId ||
    currentProfile !== targetProfile

  if (!switching) {
    await rememberConnection(connectionId)

    return
  }

  if (pendingTarget === null && currentConnectionId === connectionId && currentProfile === targetProfile) {
    await settleLivePair(connectionId, targetProfile, restoreOnBoot, options)

    return
  }

  const revision = ++switchRevision
  // A draft the user starts while this pick is in flight (a gateway group's
  // "+", a profile pick) is newer than it; the late re-home must not take it over.
  const draftIntent = currentNewChatIntent()
  const ahead = rehomeAhead(draftIntent)
  const openedSession = openSessionKey()
  const activation = new AbortController()
  let undoRehome = (): void => undefined
  pendingTarget = targetKey

  abandonInFlight = () => {
    activation.abort()

    if (!targetIsActive()) {
      undoRehome()
    }
  }

  $pendingConnectionId.set(connectionId)

  // Runs inside the activation's serialized section, synchronously right
  // before the target is published, so the center is already a fresh draft on
  // the target when route effects first see it (#93937). A superseded pick
  // declines here: no draft, no activation, so the user never flips through it.
  const beforeActivate = () => {
    if (revision !== switchRevision) {
      return false
    }

    if (restoreYields(connectionId, options, openedSession)) {
      abandonPick()

      return false
    }

    supersedeGatewaySwitch()

    if (!restoreOnBoot) {
      $showAllProfiles.set(false)
    }

    // Projects belong to one profile on one backend; leave before the fresh
    // draft copies the project's folder into its cwd.
    if (currentConnectionId !== connectionId || currentProfile !== targetProfile) {
      exitProjectScope()
    }

    if (noNewerDraftIntent(draftIntent, ahead)) {
      // The open runtime belongs to the gateway being left; unbind it now, not
      // when the fresh draft renders, so nothing pairs it with the target.
      setActiveSessionId(null)
      setSelectedStoredSessionId(null)
      const restore = draftBeforePick(ahead)
      const request = rehomeRequest(options)
      // A route pinned for a kept draft that no longer holds the window names an agent that is gone.
      const keepRoute = restoreOnBoot && !(options.restore && launchKeepsNewChat())
      rehomeNewChatDraft(targetProfile, keepRoute, connectionId, request)

      const rehome: DraftRehome = {
        intent: currentNewChatIntent(),
        landed: targetIsActive,
        restore,
        revision,
        undoneAs: null,
        request
      }

      tentativeRehome = rehome
      undoRehome = () => undoDraftRehome(rehome)
    }

    return true
  }

  // Which stage a failure belongs to, for the connect-outcome count (no label or error text leaves).
  let failedStage: ConnectionSwitchStage = 'failed_dial'

  try {
    const timeoutMessage = `Timed out connecting to "${targetConnection.label}".`
    // Open the target WITHOUT activating it, so a dead gateway fails here and
    // the one in front loses nothing — not even the draft. Every registered
    // gateway is normally connected already, so this resolves at once.
    await withTimeout(openGatewayAgent(connectionId, targetProfile), SOURCE_SWITCH_DIAL_TIMEOUT_MS, timeoutMessage)

    if (revision !== switchRevision) {
      return
    }

    failedStage = 'failed_sign_in'
    await proveRestSignIn(targetConnection, targetProfile, timeoutMessage)

    if (revision !== switchRevision) {
      return
    }

    failedStage = 'failed_activate'

    try {
      await withTimeout(
        ensureGatewayAgent(connectionId, targetProfile, { beforeActivate, signal: activation.signal }),
        SOURCE_SWITCH_DIAL_TIMEOUT_MS,
        timeoutMessage,
        error => activation.abort(error)
      )
    } catch (error) {
      // A timeout after the target already became active has landed.
      if (!isTimeoutError(error) || !targetIsActive()) {
        throw error
      }
    }

    if (!targetIsActive()) {
      throw new Error(`Connection "${targetConnection.label}" did not become active.`)
    }

    if (revision !== switchRevision) {
      return
    }

    noteConnectionSwitch(targetConnection.kind, restoreOnBoot, 'ok')
    await rememberConnection(connectionId)

    if (revision === switchRevision) {
      await refreshActiveProfile()
    }
  } catch (error) {
    // The target never became active: give back the draft as it was before
    // the click, even when a newer pick superseded this one (its re-home is
    // still the draft until that pick takes its turn). A draft the user
    // started since the re-home is newer than this pick and is left alone.
    undoRehome()

    // A newer pick owns the outcome; this one's failure is moot.
    if (revision !== switchRevision) {
      return
    }

    noteConnectionSwitchFailure(targetConnection.kind, restoreOnBoot, failedStage, error, activation.signal.aborted)
    throw error
  } finally {
    releaseTentativeRehome(revision)

    if (revision === switchRevision) {
      pendingTarget = null
      abandonInFlight = null
      $pendingConnectionId.set(null)
    }
  }
}
