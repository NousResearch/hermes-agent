/**
 * Scoped, fail-closed 0-RTT returning launch for a remote primary gateway.
 *
 * A returning user whose gateway lives on another machine can see the window,
 * saved chat list, last chat preview, and editable composer immediately — while
 * the real connection dials behind a calm "Connecting" indicator — ONLY when:
 *   1. This is the main window (`isMainWindow()`) without `--fresh-install`.
 *   2. Main-process preload provided a secret-free `remoteLaunch` target with a
 *      non-empty `identityFingerprint` (meaning credentials/session are stored
 *      and the route is neither missing, signed out, nor removed).
 *   3. A prior launch completed a live connection against that EXACT
 *      `(machineKey, identityFingerprint, profile)` tuple.
 *   4. A non-empty sidebar snapshot exists for that exact scope.
 *
 * Account/token changes on the same machine wipe all cached remote launch state
 * (sidebar snapshots, transcript tails, verified map, cached resume prefs).
 * Switching machines (local <-> remote or remote A <-> remote B) wipes
 * transcript tails so bare `connectionId: ''` keys cannot collide. Any sign-out,
 * connection removal, boot failure, or first retry attempt drops provisional
 * snapshot rows and preview messages immediately so a dead, removed, or
 * auth-rejected machine never shows a list that looks live.
 */

import { atom } from 'nanostores'

import type { HermesConnection } from '@/global'
import { type ConnectionScopeDescriptor, rescopeConnectionScopedStores } from '@/lib/connection-scoped'
import { readJson, readKey, writeJson, writeKey } from '@/lib/storage'

import { $activeGatewayProfile, normalizeProfileKey } from './profile'
import {
  $activeSessionId,
  $connection,
  $gatewayState,
  $sessions,
  setMessages,
  setSelectedStoredSessionId,
  setSessions
} from './session'
import {
  clearAllSidebarSnapshots,
  currentSidebarSnapshotScope,
  dropSidebarSnapshotsMatching,
  hydrateSidebarSnapshot,
  isSidebarSnapshotRow,
  resetSidebarSnapshotLiveState,
  seedSidebarSnapshotMachine,
  sidebarSnapshotMachineKey
} from './sidebar-snapshot'
import { clearTranscriptTails, dropTranscriptTailsForConnection } from './transcript-tail-cache'
import { isMainWindow, launchesOnThisMachine } from './windows'

export type RemoteLaunchTarget = NonNullable<NonNullable<Window['hermesDesktop']>['remoteLaunch']>

const VERIFIED_KEY = 'hermes-desktop-remote-verified-v1'
const LAST_LAUNCH_OWNER_KEY = 'hermes-desktop-last-launch-owner-v1'
const RESUME_PREF_PREFIX = 'hermes-desktop-resume-last-session-v1:'
const MAX_VERIFIED_MACHINES = 16

interface VerifiedRemoteEntry {
  v: 1
  identity: string
  profiles: string[]
  verifiedAt: number
}

type VerifiedRemoteMap = Record<string, VerifiedRemoteEntry>

/** True while the current launch is displaying scoped saved remote state prior to live connect. */
export const $remoteLaunchActive = atom(false)

let bootInstalled = false
let verifiedRecorded = false
let cleanupListeners: Array<() => void> = []
const invalidatedConnections = new Set<string>()
const invalidatedBaseUrls = new Set<string>()
const normalizeBaseUrl = (url: string): string => url.trim().replace(/\/+$/, '')

function registryIdFromMachineKey(machineKey: string): string | null {
  if (!machineKey.startsWith('registry:')) {
    return null
  }
  const end = machineKey.indexOf(':', 'registry:'.length)
  try {
    return end > 'registry:'.length ? decodeURIComponent(machineKey.slice('registry:'.length, end)) : null
  } catch {
    return null
  }
}

function ownerMachineKey(owner: string | null): string {
  if (!owner?.startsWith('remote:')) { return '' }
  const parts = owner.slice('remote:'.length).split(':')
  return parts.length >= 3 ? parts.slice(0, -2).join(':') : owner.slice('remote:'.length)
}

export function remoteLaunchTarget(): RemoteLaunchTarget | null {
  if (typeof window === 'undefined' || !isMainWindow() || window.hermesDesktop?.assumeFreshInstall) {
    return null
  }

  const target = window.hermesDesktop?.remoteLaunch

  if (!target || typeof target.identityFingerprint !== 'string' || !target.identityFingerprint || !target.profile) {
    return null
  }

  return target
}

export function isReturningRemoteLaunch(): boolean {
  return $remoteLaunchActive.get()
}

export function remoteLaunchConnectionDescriptor(target: RemoteLaunchTarget): ConnectionScopeDescriptor {
  return {
    baseUrl: target.baseUrl,
    connectionId: target.connectionId,
    mode: 'remote',
    profile: normalizeProfileKey(target.profile),
    remoteHost: target.remoteHost,
    remoteKind: target.remoteKind,
    ...(target.sshPort ? { ssh: { port: target.sshPort } } : {})
  }
}

export function remoteLaunchMachineKey(target: RemoteLaunchTarget): string {
  return sidebarSnapshotMachineKey(remoteLaunchConnectionDescriptor(target) as HermesConnection)
}

function readVerifiedMap(): VerifiedRemoteMap {
  const raw = readJson<unknown>(VERIFIED_KEY)

  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return {}
  }

  const out: VerifiedRemoteMap = {}

  for (const [key, value] of Object.entries(raw as Record<string, unknown>)) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      continue
    }

    const entry = value as Partial<VerifiedRemoteEntry>

    if (
      entry.v === 1 &&
      typeof entry.identity === 'string' &&
      entry.identity &&
      Array.isArray(entry.profiles) &&
      entry.profiles.every(p => typeof p === 'string')
    ) {
      out[key] = {
        identity: entry.identity,
        profiles: [...entry.profiles],
        v: 1,
        verifiedAt: typeof entry.verifiedAt === 'number' ? entry.verifiedAt : 0
      }
    }
  }

  return out
}

function writeVerifiedMap(map: VerifiedRemoteMap): void {
  const entries = Object.entries(map)

  if (entries.length === 0) {
    writeKey(VERIFIED_KEY, null)

    return
  }

  entries.sort((a, b) => b[1].verifiedAt - a[1].verifiedAt)
  writeJson(VERIFIED_KEY, Object.fromEntries(entries.slice(0, MAX_VERIFIED_MACHINES)))
}

function clearRemoteResumePrefs(matches: (key: string) => boolean = key => key.includes('.remote.')): void {
  try {
    const doomed: string[] = []
    for (let i = 0; i < window.localStorage.length; i += 1) {
      const key = window.localStorage.key(i)
      if (key?.startsWith(RESUME_PREF_PREFIX) && matches(key)) { doomed.push(key) }
    }
    doomed.forEach(key => writeKey(key, null))
  } catch { /* Storage unavailable. */ }
}

export function clearRemoteLaunchState(): void {
  $remoteLaunchActive.set(false)
  writeKey(VERIFIED_KEY, null)
  writeKey(LAST_LAUNCH_OWNER_KEY, null)
}

/** Remove all saved remote-launch data on sign-out or account/identity change. */
export function clearSavedLaunchCaches(): void {
  clearAllSidebarSnapshots()
  clearTranscriptTails()
  clearRemoteLaunchState()
  clearRemoteResumePrefs()

  if ($sessions.get().some(isSidebarSnapshotRow)) {
    setSessions(prev => prev.filter(row => !isSidebarSnapshotRow(row)))
  }

  if (!$activeSessionId.get()) {
    setSelectedStoredSessionId(null)
    setMessages([])
  }
}

function clearRemoteLaunchScope(
  matchesMachine: (machine: string) => boolean,
  options: { extraConnectionId?: string | null; extraResumeMatch?: (key: string) => boolean; dropBareTails?: boolean } = {}
): void {
  const map = readVerifiedMap()
  const removed: string[] = []
  for (const key of Object.keys(map)) {
    if (matchesMachine(key)) {
      delete map[key]
      removed.push(key)
    }
  }
  if (removed.length > 0) {
    writeVerifiedMap(map)
  }
  dropSidebarSnapshotsMatching(matchesMachine)
  const connIds = new Set<string>(options.extraConnectionId ? [options.extraConnectionId] : [])
  let dropBare = Boolean(options.dropBareTails)
  const suffixes = new Set<string>()
  for (const key of removed) {
    const id = registryIdFromMachineKey(key)
    if (id) {
      connIds.add(id)
      suffixes.add(`.remote.${key.slice(`registry:${encodeURIComponent(id)}:`.length)}`)
    } else if (key.startsWith('remote:')) {
      dropBare = true
      suffixes.add(`.remote.${key.slice('remote:'.length)}`)
    }
  }
  connIds.forEach(dropTranscriptTailsForConnection)
  if (dropBare) {
    dropTranscriptTailsForConnection('')
  }
  clearRemoteResumePrefs(key => Boolean(options.extraResumeMatch?.(key)) || Array.from(suffixes).some(s => key.endsWith(s)))
  const prevMachine = ownerMachineKey(readKey(LAST_LAUNCH_OWNER_KEY))
  if (prevMachine && matchesMachine(prevMachine)) {
    writeKey(LAST_LAUNCH_OWNER_KEY, null)
  }
}

/** Drop saved launch caches belonging to a removed or updated registry connection. */
export function clearRemoteLaunchForConnection(connectionId: string): void {
  const id = connectionId.trim()
  if (!id) {
    return
  }
  invalidatedConnections.add(id)
  const prefix = `registry:${encodeURIComponent(id)}:`
  const sshPrefix = `.remote.${encodeURIComponent(`ssh:${id}:`)}`
  clearRemoteLaunchScope(key => key.startsWith(prefix), { extraConnectionId: id, extraResumeMatch: key => key.includes(sshPrefix) })
  if (remoteLaunchTarget()?.connectionId === id) {
    abortRemoteLaunchOnFailure({ clearVerified: true })
  }
}

function machineMatchesBaseUrl(key: string, norm: string): boolean {
  let encoded = ''
  if (key.startsWith('remote:')) {
    encoded = key.slice('remote:'.length)
  } else {
    const id = registryIdFromMachineKey(key)
    if (!id) { return false }
    encoded = key.slice(`registry:${encodeURIComponent(id)}:`.length)
  }
  try {
    return normalizeBaseUrl(decodeURIComponent(encoded)) === norm
  } catch {
    return false
  }
}

/** Drop saved launch caches belonging to a single normalized remote base URL (sign-out / re-auth). */
export function clearRemoteLaunchForBaseUrl(baseUrl: string): void {
  const norm = normalizeBaseUrl(baseUrl)
  if (!norm) {
    return
  }
  invalidatedBaseUrls.add(norm)
  const enc = encodeURIComponent(norm)
  const target = remoteLaunchTarget()
  const targetMatches = Boolean(target && normalizeBaseUrl(target.baseUrl) === norm)
  const rawTargetId = targetMatches ? target?.connectionId?.trim() || null : null
  const targetConnId = rawTargetId && rawTargetId !== 'local' ? rawTargetId : null
  const matches = (key: string) => machineMatchesBaseUrl(key, norm)
  const matchedConnIds = Object.keys(readVerifiedMap())
    .filter(matches)
    .map(registryIdFromMachineKey)
    .filter((id): id is string => Boolean(id && id !== 'local'))

  // Clear selectively only when the signed-out URL maps to a known non-local connection id.
  // Otherwise (e.g. webapp using connectionId 'local' with no remoteLaunch target, or an
  // unverified gateway), clear everything so saved snapshots and transcript tails cannot linger.
  if (!targetConnId && matchedConnIds.length === 0) {
    clearSavedLaunchCaches()
  } else {
    clearRemoteLaunchScope(matches, {
      dropBareTails: false,
      extraConnectionId: targetConnId,
      extraResumeMatch: key => key.endsWith(`.remote.${enc}`) || key.endsWith(`.remote.${encodeURIComponent(`${norm}/`)}`)
    })
  }
  if (targetMatches) {
    abortRemoteLaunchOnFailure({ clearVerified: true })
  }
}

/** Record that a live remote connection completed cleanly for the current launch target. */
export function recordRemoteLaunchVerified(
  connection: HermesConnection | null | undefined,
  profile: string | null | undefined
): void {
  if (!connection || connection.mode !== 'remote') {
    return
  }

  const target = remoteLaunchTarget()

  if (!target) {
    return
  }

  // The preload fingerprint is frozen at window load; refuse to re-verify after an update or logout.
  if (
    (target.connectionId && invalidatedConnections.has(target.connectionId)) ||
    (target.baseUrl && invalidatedBaseUrls.has(normalizeBaseUrl(target.baseUrl)))
  ) {
    return
  }

  const machineKey = remoteLaunchMachineKey(target)
  const targetProfile = normalizeProfileKey(target.profile)
  const connectedProfile = normalizeProfileKey(profile)

  if (sidebarSnapshotMachineKey(connection) !== machineKey || connectedProfile !== targetProfile) {
    return
  }

  const map = readVerifiedMap()
  const existing = map[machineKey]
  const profiles =
    existing && existing.identity === target.identityFingerprint
      ? [...new Set([...existing.profiles, connectedProfile])]
      : [connectedProfile]

  map[machineKey] = {
    identity: target.identityFingerprint,
    profiles,
    v: 1,
    verifiedAt: Date.now()
  }
  writeVerifiedMap(map)
  writeKey(LAST_LAUNCH_OWNER_KEY, `remote:${machineKey}:${target.identityFingerprint}`)
}

/** Exit provisional remote shell-first mode on boot failure, retry, reauth, or Cloud park. */
export function abortRemoteLaunchOnFailure(options: { clearVerified?: boolean } = {}): void {
  const wasActive = $remoteLaunchActive.get()

  if (wasActive) {
    $remoteLaunchActive.set(false)
  }

  if (options.clearVerified) {
    const target = remoteLaunchTarget()

    if (target) {
      const machineKey = remoteLaunchMachineKey(target)
      const map = readVerifiedMap()

      if (machineKey in map) {
        delete map[machineKey]
        writeVerifiedMap(map)
      }
    }
  }

  if (wasActive) {
    if ($sessions.get().some(isSidebarSnapshotRow)) {
      setSessions(prev => prev.filter(row => !isSidebarSnapshotRow(row)))
      resetSidebarSnapshotLiveState()
    }

    if (!$activeSessionId.get()) {
      setSelectedStoredSessionId(null)
      setMessages([])
    }
  }
}

function reconcileLaunchOwner(target: RemoteLaunchTarget | null): void {
  if (typeof window === 'undefined' || !window.hermesDesktop) {
    return
  }

  const previous = readKey(LAST_LAUNCH_OWNER_KEY)
  const isLocal = launchesOnThisMachine()
  const machineKey = target ? remoteLaunchMachineKey(target) : null
  const current = isLocal ? 'local' : target && machineKey ? `remote:${machineKey}:${target.identityFingerprint}` : null

  if (previous && current !== previous) {
    const sameRemoteMachineDifferentIdentity =
      Boolean(machineKey) && previous.startsWith(`remote:${machineKey}:`) && current !== previous

    if (sameRemoteMachineDifferentIdentity && machineKey) {
      // Account or token changed on this remote machine: drop only its cached launch state.
      clearRemoteLaunchScope(key => key === machineKey, {
        dropBareTails: !registryIdFromMachineKey(machineKey),
        extraConnectionId: registryIdFromMachineKey(machineKey)
      })
    } else {
      // Machine changed (local <-> remote, remote A <-> remote B, or targetless launch):
      // drop the previous registry connection's tails (or bare tails when unscoped).
      const prevConnId = registryIdFromMachineKey(ownerMachineKey(previous))
      if (prevConnId) {
        dropTranscriptTailsForConnection(prevConnId)
      } else {
        clearTranscriptTails()
      }
    }
  }

  if (current) {
    writeKey(LAST_LAUNCH_OWNER_KEY, current)
  } else if (previous) {
    writeKey(LAST_LAUNCH_OWNER_KEY, null)
  }
}

export interface RemoteLaunchBootStore {
  get(): { error: unknown; phase: string; progress: number; running: boolean }
  listen(listener: () => void): () => void
}

function installLifecycleObservers(bootStore: RemoteLaunchBootStore): void {
  const onState = () => {
    if (verifiedRecorded) {
      return
    }

    const boot = bootStore.get()
    const gw = $gatewayState.get()

    if (gw === 'open' && !boot.error) {
      if ($remoteLaunchActive.get()) {
        $remoteLaunchActive.set(false)
      }

      if (!boot.running && boot.progress >= 100) {
        verifiedRecorded = true
        recordRemoteLaunchVerified($connection.get(), $activeGatewayProfile.get())
      }

      return
    }

    if (boot.error) {
      abortRemoteLaunchOnFailure({ clearVerified: true })

      return
    }

    if (boot.phase === 'renderer.boot.retry') {
      abortRemoteLaunchOnFailure({ clearVerified: false })

      return
    }

    // Boot finished without an open socket (e.g. Cloud primary parked on refused login / asleep).
    if (!boot.running && boot.progress >= 100) {
      abortRemoteLaunchOnFailure({ clearVerified: true })
    }
  }

  cleanupListeners.push(bootStore.listen(onState))
  cleanupListeners.push($gatewayState.listen(onState))

  const offLogout = window.hermesDesktop?.onRemoteLogout?.((_id, baseUrl) => {
    if (baseUrl) {
      clearRemoteLaunchForBaseUrl(baseUrl)
    } else {
      clearSavedLaunchCaches()
    }
  })

  if (offLogout) {
    cleanupListeners.push(offLogout)
  }

  const offConnections = window.hermesDesktop?.connections?.onChanged?.(payload => {
    if (payload && typeof payload.connectionId === 'string' && payload.reason !== 'saved') {
      clearRemoteLaunchForConnection(payload.connectionId)
    }
  })

  if (offConnections) {
    cleanupListeners.push(offConnections)
  }
}

/**
 * Run once before `installSidebarSnapshotBoot()` and `reopenLastChatBeforeRender()`.
 * Returns `true` when this launch hydrated scoped saved state for a verified returning remote primary.
 */
export function installRemoteLaunchBoot(bootStore: RemoteLaunchBootStore): boolean {
  if (bootInstalled) {
    return $remoteLaunchActive.get()
  }

  bootInstalled = true

  if (typeof window === 'undefined' || !isMainWindow()) {
    return false
  }

  const target = remoteLaunchTarget()
  reconcileLaunchOwner(target)
  installLifecycleObservers(bootStore)

  if (!target) {
    return false
  }

  const profile = normalizeProfileKey(target.profile)
  const machineKey = remoteLaunchMachineKey(target)
  const verifiedMap = readVerifiedMap()
  const entry = verifiedMap[machineKey]

  if (entry && entry.identity !== target.identityFingerprint) {
    // Returning to a machine with a different account/token (including after visiting another
    // machine or local) must drop its cached launch state so old titles never flash on connect.
    clearRemoteLaunchScope(key => key === machineKey, {
      dropBareTails: !registryIdFromMachineKey(machineKey),
      extraConnectionId: registryIdFromMachineKey(machineKey)
    })

    return false
  }

  if (!entry || !entry.profiles.includes(profile)) {
    return false
  }

  const previousProfile = $activeGatewayProfile.get()
  rescopeConnectionScopedStores(remoteLaunchConnectionDescriptor(target))
  $activeGatewayProfile.set(profile)
  seedSidebarSnapshotMachine(machineKey)

  const scope = currentSidebarSnapshotScope()

  if (!scope || hydrateSidebarSnapshot(scope) === 0) {
    $activeGatewayProfile.set(previousProfile)

    return false
  }

  $remoteLaunchActive.set(true)

  return true
}

/** Test-only: reset module bookkeeping and unsubscribe lifecycle listeners. */
export function _resetRemoteLaunchForTests(): void {
  for (const stop of cleanupListeners) {
    stop()
  }

  cleanupListeners = []
  invalidatedConnections.clear()
  invalidatedBaseUrls.clear()
  bootInstalled = false
  verifiedRecorded = false
  $remoteLaunchActive.set(false)
}
