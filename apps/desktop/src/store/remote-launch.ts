import { atom } from 'nanostores'

import { routeSessionId } from '@/app/routes'
import type { HermesConnection } from '@/global'
import type { SessionInfo } from '@/hermes'
import { type ChatMessage, QUESTION_CARD_TOOLS, stripPendingClarifyProjectionForCache } from '@/lib/chat-messages'
import { isBrowserHostedDesktop } from '@/lib/platform'

import type { RemoteLaunchTarget } from '../../electron/feature-flags'

import { $activeGatewayProfile, normalizeProfileKey } from './profile'
import { savedResumeLastSession } from './resume-last-session'
import {
  $connection,
  $gatewayState,
  $messages,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  $sessions,
  getSessionOwnerHints,
  sessionMatchesStoredId,
  setMessages,
  setSelectedStoredSessionId,
  setSessions
} from './session'
import type { SessionOwnerRoute } from './session-request-router'
import { isSidebarSnapshotRow, markSidebarSnapshotRow } from './sidebar-snapshot'
import { isMainWindow, relayedWindowOwnerRoute, windowProfileOverride } from './windows'

export type { RemoteLaunchTarget }

export interface RemoteLaunchPicture {
  version: 1
  identity: string
  connectionId: null | string
  baseUrl: string
  remoteKind: 'cloud' | 'ssh' | 'url'
  remoteHost: string
  sshPort: number
  remoteProfile: string
  profile: string
  sessions: SessionInfo[]
  lastSessionId: null | string
  lastMessages: ChatMessage[]
}

const PICTURE_KEY = 'hermes-desktop-remote-launch-picture-v1'
const MAX_SESSIONS = 60
const MAX_MESSAGES = 20
const MAX_PICTURE_BYTES = 256 * 1024
const SAVE_DEBOUNCE_MS = 400
const utf8Bytes = (value: string): number => new TextEncoder().encode(value).length
const INTERACTIVE_TOOLS = new Set([
  ...QUESTION_CARD_TOOLS,
  'setup_mcp',
  'ask_user_question',
  'approval',
  'request_approval',
  'sudo_password',
  'secret_prompt',
  'password_prompt'
])
const normalizeUrl = (url: string): string => url.trim().replace(/\/+$/, '')

export const $remoteLaunchActive = atom<boolean>(false)
export const $remoteLaunchPicture = atom<RemoteLaunchPicture | null>(null)

let bootInstalled = false
let invalidated = false
let liveReady = false
let saveTimer: number | undefined
let cleanups: Array<() => void> = []
const provisionalIds = new Set<string>()
const endProvisional = (): void => {
  $remoteLaunchActive.set(false)
  $remoteLaunchPicture.set(null)
  provisionalIds.clear()
}

const HELPER_WINS = new Set(['overlay', 'quick', 'wake'])
const isMainNativeWindow = (): boolean =>
  typeof window !== 'undefined' &&
  isMainWindow() &&
  !HELPER_WINS.has(new URLSearchParams(window.location.search).get('win') ?? '') &&
  !isBrowserHostedDesktop() &&
  Boolean(window.hermesDesktop)

export function remoteLaunchTarget(): RemoteLaunchTarget | null {
  if (
    !isMainNativeWindow() ||
    window.hermesDesktop?.assumeFreshInstall ||
    windowProfileOverride() ||
    relayedWindowOwnerRoute()
  ) {
    return null
  }
  const target = window.hermesDesktop?.remoteLaunch
  return target?.identityFingerprint ? target : null
}

function removePictureKey(): void {
  try {
    window.localStorage.removeItem(PICTURE_KEY)
  } catch {
    /* storage unavailable */
  }
}

function readPicture(): RemoteLaunchPicture | null {
  try {
    const raw = window.localStorage.getItem(PICTURE_KEY)
    const pic = raw ? (JSON.parse(raw) as Partial<RemoteLaunchPicture>) : null
    if (
      !pic ||
      pic.version !== 1 ||
      typeof pic.identity !== 'string' ||
      !Array.isArray(pic.sessions) ||
      !Array.isArray(pic.lastMessages)
    ) {
      return null
    }
    return pic as RemoteLaunchPicture
  } catch {
    return null
  }
}

/** Strip in-flight indicators and unresolved interactive prompts from cached preview messages. */
export function sanitizeSavedPreviewMessages(messages: ChatMessage[]): ChatMessage[] {
  if (messages.length === 0) {
    return messages
  }
  const normalized = messages
    .filter((m): m is ChatMessage => Boolean(m && typeof m === 'object'))
    .map(m => (Array.isArray(m.parts) ? m : { ...m, parts: [] }))
  return stripPendingClarifyProjectionForCache(normalized).flatMap(m => {
    const parts = m.parts.filter(
      p => !(p.type === 'tool-call' && INTERACTIVE_TOOLS.has(p.toolName) && p.result === undefined)
    )
    const changed = parts.length !== m.parts.length
    if (
      changed &&
      m.role === 'assistant' &&
      parts.length === 0 &&
      !m.scheduledReport &&
      !m.asyncResult &&
      !m.pluginCard &&
      !m.error &&
      !m.resolvedError
    ) {
      return []
    }
    return !m.pending && !changed ? [m] : [{ ...m, ...(changed ? { parts } : {}), pending: false }]
  })
}

const targetIdentity = (
  t: RemoteLaunchTarget
): Omit<RemoteLaunchPicture, 'lastMessages' | 'lastSessionId' | 'sessions'> => ({
  baseUrl: t.baseUrl,
  connectionId: t.connectionId,
  identity: t.identityFingerprint,
  profile: normalizeProfileKey(t.profile),
  remoteHost: t.remoteHost ?? '',
  remoteKind: t.remoteKind,
  remoteProfile: t.remoteProfile ?? '',
  sshPort: t.sshPort ?? 22,
  version: 1
})

function matchesTarget(pic: RemoteLaunchPicture, target: RemoteLaunchTarget): boolean {
  const expected = targetIdentity(target)
  return (Object.keys(expected) as Array<keyof typeof expected>).every(k => pic[k] === expected[k])
}

function connMatches(rawConn: string | null | undefined, target: RemoteLaunchTarget): boolean {
  const conn = (rawConn ?? '').trim()
  return target.connectionId ? conn === '' || conn === target.connectionId : conn === '' || conn === 'local'
}

/** A gateway stamps chats with its own profile name, which a mapped Desktop profile does not share. */
const targetOwnsProfile = (profile: string | null | undefined, target: RemoteLaunchTarget): boolean =>
  [target.profile, ...(target.remoteProfile ? [target.remoteProfile] : [])].some(
    own => normalizeProfileKey(own) === normalizeProfileKey(profile)
  )

function rowBelongsToTarget(row: SessionInfo, target: RemoteLaunchTarget): boolean {
  if (!row || typeof row !== 'object' || typeof row.id !== 'string' || !row.id) {
    return false
  }
  if (
    (row.profile !== undefined && row.profile !== null && typeof row.profile !== 'string') ||
    (row.connection_id !== undefined && row.connection_id !== null && typeof row.connection_id !== 'string')
  ) {
    return false
  }
  return targetOwnsProfile(row.profile, target) && connMatches(row.connection_id, target)
}

function connectionMatchesTarget(conn: HermesConnection | null | undefined, target: RemoteLaunchTarget): boolean {
  if (!conn || conn.mode !== 'remote' || (conn.connectionId?.trim() || null) !== target.connectionId) {
    return false
  }
  if (target.remoteKind === 'ssh') {
    return (
      (conn.remoteHost?.trim() || '') === (target.remoteHost ?? '') && (conn.ssh?.port ?? 22) === (target.sshPort ?? 22)
    )
  }
  return normalizeUrl(conn.baseUrl || '') === normalizeUrl(target.baseUrl)
}

/** Delete the single saved launch picture (no selective clearing). Latches `invalidated` so a stale preload target cannot write again. */
export function clearRemoteLaunchPicture(abort = false, latch = true): void {
  if (!isMainNativeWindow()) {
    return
  }
  if (latch) {
    invalidated = true
  }
  window.clearTimeout(saveTimer)
  saveTimer = undefined
  removePictureKey()
  const wasProvisional = $remoteLaunchActive.get()
  const prevIds = wasProvisional ? new Set(provisionalIds) : null
  endProvisional()
  if (!abort || !wasProvisional) {
    return
  }
  const hashPath = window.location.hash.replace(/^#/, '').split(/[?#]/, 1)[0] || '/'
  if (routeSessionId(hashPath)) {
    // Replace, never push: a new entry would leave the dropped chat one Back away. `idx` is the router's
    // place in history; the popstate is how HashRouter hears of a URL it did not write.
    window.history.replaceState({ idx: window.history.state?.idx ?? 0 }, '', '#/')
    window.dispatchEvent(new PopStateEvent('popstate', { state: window.history.state }))
  }
  const req = $sessionResumeRequest.get()
  if (req && prevIds?.has(req.sessionId)) {
    $sessionResumeRequest.set(null)
  }
  if (!liveReady) {
    const liveOnly = $sessions.get().filter(row => !isSidebarSnapshotRow(row))
    if (liveOnly.length !== $sessions.get().length) {
      setSessions(liveOnly)
    }
  }
  setMessages([])
  setSelectedStoredSessionId(null)
}

const rowIds = (row: SessionInfo): string[] => [
  row.id,
  ...(row._lineage_root_id ? [row._lineage_root_id] : []),
  ...(row._lineage_ids ?? [])
]

/** Every id a chat has answered to, with the rows that share one. Null when no row lists it, or when two profiles
 *  share any of those ids: the Desktop name and the mapped one can both be profiles over there. */
function chatOfOneProfile(
  id: string,
  allRows: readonly SessionInfo[]
): { ids: Set<string>; profile: string; rows: SessionInfo[] } | null {
  const ids = new Set(allRows.filter(row => sessionMatchesStoredId(row, id)).flatMap(rowIds))
  const rows = allRows.filter(row => rowIds(row).some(own => ids.has(own)))
  const [profile, ...others] = new Set(rows.map(row => normalizeProfileKey(row.profile)))
  return profile && others.length === 0 ? { ids, profile, rows } : null
}

/** The last chat's saved messages, under any id it has answered to. A named owner has to be that chat's own. */
export function savedRemoteMessages(id: string, owner?: null | SessionOwnerRoute): ChatMessage[] {
  const pic = $remoteLaunchPicture.get()
  const chat = pic?.lastSessionId ? chatOfOneProfile(pic.lastSessionId, pic.sessions) : null
  if (!pic || !chat?.ids.has(id)) {
    return []
  }
  const owned =
    !owner ||
    ((owner.connectionId || 'local') === (pic.connectionId || 'local') &&
      normalizeProfileKey(owner.targetProfile ?? owner.profile) === chat.profile)
  return owned ? pic.lastMessages : []
}

function selectedBelongsUniquelyToTarget(
  selected: string | null,
  allRows: readonly SessionInfo[],
  target: RemoteLaunchTarget
): boolean {
  const chat = selected ? chatOfOneProfile(selected, allRows) : null
  if (!chat || chat.rows.some(row => !rowBelongsToTarget(row, target))) {
    return false
  }
  const ownerMatches = (rawConn: string | null | undefined) => {
    const c = (rawConn ?? '').trim()
    return target.connectionId ? c === target.connectionId : c === '' || c === 'local'
  }
  // A chat started here is remembered under the Desktop name, though its row carries the mapped one.
  const own = [chat.profile, normalizeProfileKey(target.profile)]
  for (const id of chat.ids) {
    if (
      !getSessionOwnerHints(id).every(
        owner =>
          ownerMatches(owner.connectionId) && own.includes(normalizeProfileKey(owner.targetProfile ?? owner.profile))
      )
    ) {
      return false
    }
  }
  return true
}

export function flushRemoteLaunchPicture(): void {
  window.clearTimeout(saveTimer)
  saveTimer = undefined
  const target = remoteLaunchTarget()
  if (!liveReady || invalidated || !target || $gatewayState.get() !== 'open') {
    return
  }
  const conn = $connection.get()
  const profile = normalizeProfileKey(target.profile)
  if (!connectionMatchesTarget(conn, target) || normalizeProfileKey($activeGatewayProfile.get()) !== profile) {
    return
  }
  const allRows = $sessions.get()
  const sessions = allRows.filter(row => rowBelongsToTarget(row, target)).slice(0, MAX_SESSIONS)
  if (sessions.length === 0) {
    removePictureKey()
    return
  }
  const selected = $selectedStoredSessionId.get()
  const hasSelected = Boolean(
    selected &&
    savedResumeLastSession(profile, conn ?? undefined) !== false &&
    sessions.some(row => sessionMatchesStoredId(row, selected)) &&
    selectedBelongsUniquelyToTarget(selected, allRows, target)
  )
  const picture: RemoteLaunchPicture = {
    ...targetIdentity(target),
    sessions,
    lastSessionId: hasSelected ? selected : null,
    lastMessages: hasSelected ? sanitizeSavedPreviewMessages($messages.get().slice(-MAX_MESSAGES)) : []
  }
  try {
    const full = JSON.stringify(picture)
    if (utf8Bytes(full) <= MAX_PICTURE_BYTES) {
      window.localStorage.setItem(PICTURE_KEY, full)
      return
    }
    const rowsOnly = JSON.stringify({ ...picture, lastMessages: [] })
    if (utf8Bytes(rowsOnly) <= MAX_PICTURE_BYTES) {
      window.localStorage.setItem(PICTURE_KEY, rowsOnly)
    } else {
      removePictureKey()
    }
  } catch {
    removePictureKey()
  }
}

function scheduleSave(): void {
  if (!liveReady || invalidated || !isMainNativeWindow()) {
    return
  }
  window.clearTimeout(saveTimer)
  saveTimer = window.setTimeout(flushRemoteLaunchPicture, SAVE_DEBOUNCE_MS)
}

/** Called when an authoritative live session page lands: clears the picture pointer and schedules saving; provisional state itself ends when the socket opens. */
export function onRemoteLaunchLiveSessions(): void {
  if (!isMainNativeWindow()) {
    return
  }
  $remoteLaunchPicture.set(null)
  liveReady = true
  scheduleSave()
}

function wireInvalidationListeners(
  bootAtom: { subscribe: (fn: (b: { error: null | string; phase: string }) => void) => () => void },
  target: RemoteLaunchTarget | null
): void {
  const desktop = window.hermesDesktop
  const add = (fn?: () => void) => {
    if (fn) {
      cleanups.push(fn)
    }
  }
  const wipe = () => clearRemoteLaunchPicture(true)
  add(desktop?.onRemoteLogout?.(wipe))
  // Another gateway's or profile's change leaves this window's picture alone, and so does a 'saved' one (a new
  // gateway or a label): no address or login moved. An event that names nothing may be about this gateway.
  add(
    desktop?.connections?.onChanged?.(change => {
      if (
        change?.reason === 'saved' ||
        (change?.connectionId && target?.connectionId && change.connectionId !== target.connectionId)
      ) {
        return
      }
      wipe()
    })
  )
  add(
    desktop?.onConnectionApplied?.(detail => {
      if (detail?.profile && target && normalizeProfileKey(detail.profile) !== normalizeProfileKey(target.profile)) {
        return
      }
      wipe()
    })
  )
  add(
    bootAtom.subscribe(b => {
      if (b.error || ($remoteLaunchActive.get() && b.phase === 'renderer.boot.retry')) {
        clearRemoteLaunchPicture(true, Boolean(b.error))
      }
    })
  )
  add(
    $connection.subscribe(conn => {
      if (conn && target && !connectionMatchesTarget(conn, target)) {
        clearRemoteLaunchPicture(true)
      }
    })
  )
  add(
    $gatewayState.listen(s => {
      if (s === 'open') {
        endProvisional()
        scheduleSave()
      }
    })
  )
  add($messages.listen(scheduleSave))
  add($selectedStoredSessionId.listen(scheduleSave))
  window.addEventListener('pagehide', flushRemoteLaunchPicture)
  cleanups.push(() => window.removeEventListener('pagehide', flushRemoteLaunchPicture))
}

/** Hydrate the single saved launch picture in the main Electron window when every identity field matches. */
export function installRemoteLaunchBoot(bootAtom: {
  subscribe: (fn: (b: { error: null | string; phase: string }) => void) => () => void
}): boolean {
  if (bootInstalled || !isMainNativeWindow()) {
    return false
  }
  bootInstalled = true
  const target = remoteLaunchTarget()
  wireInvalidationListeners(bootAtom, target)
  if ($gatewayState.get() === 'open') {
    return false
  }
  try {
    const pic = target ? readPicture() : null
    const sessions =
      pic && target && matchesTarget(pic, target)
        ? pic.sessions.filter(row => rowBelongsToTarget(row, target)).slice(0, MAX_SESSIONS)
        : []
    if (!pic || sessions.length === 0) {
      removePictureKey()
      return false
    }
    const last = pic.lastSessionId
    const hasLast = typeof last === 'string' && chatOfOneProfile(last, sessions) !== null
    provisionalIds.clear()
    for (const row of sessions) {
      provisionalIds.add(row.id)
      if (row._lineage_root_id) {
        provisionalIds.add(row._lineage_root_id)
      }
      row._lineage_ids?.forEach(id => provisionalIds.add(id))
    }
    $activeGatewayProfile.set(pic.profile)
    setSessions(sessions.map(markSidebarSnapshotRow))
    $remoteLaunchPicture.set({
      ...pic,
      sessions,
      lastSessionId: hasLast ? pic.lastSessionId : null,
      lastMessages: hasLast ? sanitizeSavedPreviewMessages(pic.lastMessages) : []
    })
    $remoteLaunchActive.set(true)
    return true
  } catch {
    removePictureKey()
    endProvisional()
    return false
  }
}

export function _resetRemoteLaunchForTests(): void {
  window.clearTimeout(saveTimer)
  saveTimer = undefined
  cleanups.forEach(fn => fn())
  cleanups = []
  bootInstalled = false
  invalidated = false
  liveReady = false
  endProvisional()
}
