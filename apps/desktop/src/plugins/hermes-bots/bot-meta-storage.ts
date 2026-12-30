/**
 * Bot metadata persistence, v1 -> v2 migration, and confirmed-avatar compaction.
 *
 * Inline base64 avatar data URLs can bloat plugin storage past the browser's
 * localStorage quota (#159315). Stripping them unconditionally would drop photos
 * the gateway never received (offline upload, older gateway without
 * `profiles.set_asset`, or an inactive machine whose photos are not pulled on
 * boot). Instead:
 *
 *  - Startup hydration never rewrites v2 or strips inline photos.
 *  - A photo is eligible to be omitted from disk only after `profiles.get_asset`
 *    has returned those exact bytes in this session AND the install is proven
 *    single-machine (multi-machine installs retain disk copies for inactive
 *    machines, even if the second machine is absent from a launch's roster).
 *  - Legacy `bot-meta` (v1) is deleted only last, after `bot-meta-v2` and its
 *    migration marker are read back and verified on disk.
 */

import * as sdk from '@hermes/plugin-sdk'
import { atom, host } from '@hermes/plugin-sdk'

import { isBackfilledFacePng } from './avatar-image'
import { botConnectionRoute, botRouteKey } from './routing'
import { getPluginCtx } from './shared'
import type { BotMeta, GatewaySource, ProfileRoute, RosterRow } from './types'

export const BOT_META_V1_KEY = 'bot-meta'
export const BOT_META_V2_KEY = 'bot-meta-v2'
export const BOT_META_MIGRATION_KEY = 'bot-meta-v2-migrated'
export const BOT_META_MULTI_MACHINE_KEY = 'bot-meta-multi-machine'

export let botMetaV2Active = false
let botMetaV2Commit = Promise.resolve()
const migratedLocalRoutes = new Map<string, ProfileRoute>()

/** Exact bytes read from the server this session; null means a local edit
 *  still awaiting readback, not an old cache entry from a previous launch. */
const serverConfirmedAvatars = new Map<string, null | string>()
/** Inline avatar bytes currently known to sit on disk (boot hydration / writes). */
const persistedInlineAvatars = new Map<string, string>()
/** Session-scoped set of bots whose server avatar has been validated once. */
export const avatarValidated = new Set<string>()

/** Sticky flag: true once any stored marker, snapshot key, route, source, or
 *  roster row reveals more than one machine on this install. */
let multiMachineSeen = false
let multiMachinePersisted = false
/** True once a Desktop `host.agents()` call settles with a sole-local proof. */
let singleMachineProven = false
/** First connectionId seen in this session (cross-check against a second id). */
let singleConnectionId: null | string = null

/** The persisted record adds two keys the shared domain model deliberately
 *  omits: `chat`, the dead canonical-chat pointer that mergeServerMeta strips
 *  on sight, and `pet`, the extracted pet icon that stays local and is never
 *  sent to the server. */
export interface StoredBotMeta extends BotMeta {
  chat?: unknown
  pet?: unknown
}

/** Appearance records keyed by meta key — `connectionId::profile`, or the bare
 *  bot name on legacy single-source installs. */
export type BotMetaSnapshot = Record<string, StoredBotMeta>

/** `ctx.storage` as bot-meta persistence consumes it. */
export interface BotMetaStorage {
  get?: (key: string, fallback?: unknown) => any
  remove: (key: string) => unknown
  set: (key: string, value: unknown) => unknown
}

/** Topology union returned by `host.agents()`. */
export interface AgentTopologyUnion {
  agents?: Array<{
    connectionId?: string
    connectionKind?: string
    profile?: string
    targetProfile?: string
  }>
  sources?: GatewaySource[]
}

/** A save target resolved into the four things every write site needs. */
export interface BotOwner {
  bot: RosterRow
  key: string
  name: string
  route: null | ProfileRoute
}

/** Per-bot appearance + display meta, persisted via ctx.storage:
 *  { [botName]: { shape, color, title } } */
export const $botMeta = atom<BotMetaSnapshot>({})

// One desktop.log line per route key whose title changes, from any writer
// (hydrate, server merge, save): a title that jumps between scoped keys names
// the moment, the window and the key it landed on.
$botMeta.listen(snapshot => {
  for (const [key, meta] of Object.entries(snapshot)) {
    host.traceIdentityChange?.('bot-meta', key, `title=${JSON.stringify(meta?.title ?? null)}`)
  }
})

/** Freshness fence for the server-meta overlay: a roster snapshot fetched
 *  before the latest local/server metadata write must not overwrite it. */
export const botMetaWriteAt = new Map<string, number>()

const BOT_META_WRITE_FENCE_MS = 60_000

export function noteBotMetaWrite(key: string) {
  const now = Date.now()

  for (const [written, at] of botMetaWriteAt) {
    if (now - at > BOT_META_WRITE_FENCE_MS) {
      botMetaWriteAt.delete(written)
    }
  }

  botMetaWriteAt.set(key, now)
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value))
}

function isInlineDataUrl(value: unknown): value is string {
  return typeof value === 'string' && value.startsWith('data:')
}

function connectionIdFromKey(key: string): null | string {
  const separator = key.indexOf('::')

  if (separator <= 0) {
    return null
  }

  const id = key.slice(0, separator).trim()

  return id && id !== 'legacy' ? id : null
}

function snapshotConnectionIds(snapshot: BotMetaSnapshot): Set<string> {
  const ids = new Set<string>()

  for (const key of Object.keys(snapshot)) {
    const id = connectionIdFromKey(key)

    if (id) {
      ids.add(id)
    }
  }

  return ids
}

async function markMultiMachineSeen(storage?: BotMetaStorage, persist = false): Promise<void> {
  multiMachineSeen = true
  singleMachineProven = false

  if (!persist || multiMachinePersisted || typeof storage?.set !== 'function') {
    return
  }

  multiMachinePersisted = true

  try {
    multiMachinePersisted = (await storage.set(BOT_META_MULTI_MACHINE_KEY, true)) !== false
  } catch {
    multiMachinePersisted = false
  }
}

function observeConnectionId(id: null | string | undefined, storage?: BotMetaStorage, persist = false): void {
  const clean = typeof id === 'string' ? id.trim() : ''

  if (!clean || clean === 'legacy') {
    return
  }

  if (singleConnectionId && singleConnectionId !== clean) {
    void markMultiMachineSeen(storage, persist)

    return
  }

  singleConnectionId = clean
}

function noteSnapshotConnections(snapshot: BotMetaSnapshot, storage?: BotMetaStorage, persist = false): void {
  const ids = snapshotConnectionIds(snapshot)

  if (ids.size > 1) {
    void markMultiMachineSeen(storage, persist)

    return
  }

  for (const id of ids) {
    observeConnectionId(id, storage, persist)
  }
}

function recordPersistedInlineAvatars(snapshot: BotMetaSnapshot): void {
  persistedInlineAvatars.clear()

  for (const [key, entry] of Object.entries(snapshot)) {
    if (entry && isInlineDataUrl(entry.image)) {
      persistedInlineAvatars.set(key, entry.image)
    }
  }
}

function isSoleLocalTopology(union: AgentTopologyUnion | null | undefined): boolean {
  const sources = Array.isArray(union?.sources) ? union.sources : []
  const agents = Array.isArray(union?.agents) ? union.agents : []
  const localAgents = agents.filter(agent => agent?.connectionKind === 'local')

  if (sources.length === 1) {
    return sources[0]?.kind === 'local'
  }

  return sources.length === 0 && localAgents.length > 0 && agents.every(agent => agent?.connectionKind === 'local')
}

function collectUnionConnectionIds(union: AgentTopologyUnion | null | undefined, routes: ProfileRoute[]): Set<string> {
  const ids = new Set<string>()

  for (const source of Array.isArray(union?.sources) ? union.sources : []) {
    const id = String(source?.connectionId || '').trim()

    if (id && id !== 'legacy') {
      ids.add(id)
    }
  }

  for (const agent of Array.isArray(union?.agents) ? union.agents : []) {
    const id = String(agent?.connectionId || '').trim()

    if (id && id !== 'legacy') {
      ids.add(id)
    }
  }

  for (const route of routes) {
    const id = String(route?.connectionId || '').trim()

    if (id && id !== 'legacy') {
      ids.add(id)
    }
  }

  return ids
}

/** Observe a settled `host.agents()` + `host.profileRoutes()` topology snapshot.
 *  Pass `persistMarker = false` during `migrateBotMeta` so boot migration never
 *  adds unexpected storage writes. */
export function observeAgentTopology(
  union: AgentTopologyUnion | null | undefined,
  routes: ProfileRoute[] = [],
  storage: BotMetaStorage | undefined = getPluginCtx()?.storage,
  persistMarker = true
): boolean {
  const ids = collectUnionConnectionIds(union, routes)
  const sources = Array.isArray(union?.sources) ? union.sources : []
  const hasRemote =
    routes.some(route => route?.mode && route.mode !== 'local') ||
    sources.some(source => source?.kind && source.kind !== 'local') ||
    (Array.isArray(union?.agents) ? union.agents : []).some(
      agent => agent?.connectionKind && agent.connectionKind !== 'local'
    )

  if (multiMachineSeen || ids.size > 1 || sources.length > 1 || hasRemote) {
    void markMultiMachineSeen(storage, persistMarker)

    return false
  }

  for (const id of ids) {
    observeConnectionId(id, storage, persistMarker)
  }

  noteSnapshotConnections($botMeta.get(), storage, persistMarker)

  if (multiMachineSeen) {
    return false
  }

  singleMachineProven = isSoleLocalTopology(union)

  return singleMachineProven
}

function collectSourceTopology(sources: GatewaySource[]): { hasRemote: boolean; ids: Set<string> } {
  const ids = new Set<string>()
  let hasRemote = false

  for (const source of sources) {
    const id = String(source?.connectionId || '').trim()

    if (id && id !== 'legacy') {
      ids.add(id)
    }

    if (source?.kind && source.kind !== 'local') {
      hasRemote = true
    }
  }

  return { hasRemote, ids }
}

function collectRowTopology(rows: RosterRow[], ids: Set<string>): boolean {
  let hasRemote = false

  for (const row of rows) {
    const id = String(row?.route?.connectionId || row?.connectionId || '').trim()

    if (id && id !== 'legacy') {
      ids.add(id)
    }

    if (row?.remoteSource || (row?.connectionKind && row.connectionKind !== 'local')) {
      hasRemote = true
    }
  }

  return hasRemote
}

/** Observe a live roster snapshot and source list (called from roster fetch /
 *  publish). A pending fleet snapshot (`fleetPending = true`) can mark multi-
 *  machine when remote rows already exist, but never proves single-machine. */
export function observeRosterTopology(
  rows: RosterRow[],
  sources?: GatewaySource[] | null,
  fleetPending = false,
  storage: BotMetaStorage | undefined = getPluginCtx()?.storage
): void {
  const sourceList = Array.isArray(sources) ? sources : []
  const { hasRemote: remoteSource, ids } = collectSourceTopology(sourceList)
  const remoteRow = collectRowTopology(rows, ids)

  if (multiMachineSeen || ids.size > 1 || sourceList.length > 1 || remoteSource || remoteRow) {
    void markMultiMachineSeen(storage, true)

    return
  }

  for (const id of ids) {
    observeConnectionId(id, storage, true)
  }

  if (fleetPending) {
    singleMachineProven = false
  }
}

export function noteLocalAvatarEdit(key: string, image: BotMeta['image']): void {
  if (image) {
    serverConfirmedAvatars.set(key, null)
  } else {
    serverConfirmedAvatars.delete(key)
  }

  avatarValidated.delete(key)
}

/** A read may refresh a stale cache, but not overwrite an unconfirmed edit
 *  when an upload failed or the gateway still has the previous asset. */
export function noteServerAvatarConfirmed(key: string, dataUrl: string): boolean {
  if (serverConfirmedAvatars.get(key) === null && $botMeta.get()[key]?.image !== dataUrl) {
    return false
  }

  if (key && isInlineDataUrl(dataUrl)) {
    serverConfirmedAvatars.set(key, dataUrl)
  }

  return true
}

/** Clear server-side avatar confirmation (e.g. local edit before upload,
 *  avatar cleared, deleted bot, or server returned `found: false`). */
export function clearServerAvatarConfirmed(key: string): void {
  if (key) {
    serverConfirmedAvatars.delete(key)
  }
}

interface AvatarRead {
  image: string
  key: string
  previous: StoredBotMeta | undefined
}

function isCurrentServerAvatar(key: string, image: string): boolean {
  return serverConfirmedAvatars.get(key) === image && $botMeta.get()[key]?.image === image
}

/** An inactive machine's photos cannot be fetched on the next launch. Fill
 *  an empty slot only, never a replacement, explicit clear or deleted row. */
function cacheFetchedAvatar(latest: BotMetaSnapshot, read: AvatarRead): BotMetaSnapshot | null {
  const { key, image, previous } = read
  const entry = latest[key]

  if (previous?.image !== undefined || (previous && !entry) || entry?.image !== undefined) {
    return null
  }

  if (entry?.imageKind === 'shape' || !isCurrentServerAvatar(key, image)) {
    return null
  }

  return { ...latest, [key]: { ...entry, image } }
}

function compactConfirmedAvatars(latest: BotMetaSnapshot): BotMetaSnapshot | null {
  let next: BotMetaSnapshot | null = null

  for (const [key, image] of persistedInlineAvatars) {
    if (latest[key]?.image !== image || !isCurrentServerAvatar(key, image)) {
      continue
    }

    const { image: _image, ...rest } = latest[key]
    next ??= { ...latest }
    next[key] = rest
  }

  return next
}

/** Automatic maintenance is a patch against the latest committed disk copy,
 *  not a save of this window's cache. Read inside the write queue so earlier
 *  saves and other windows' edits survive. A later fleet publication can
 *  reclaim bytes confirmed before discovery settled without another RPC. */
export function syncConfirmedAvatars(read?: AvatarRead): void {
  const storage = getPluginCtx()?.storage

  if (!storage?.get || (!read && (!persistedInlineAvatars.size || !canDropConfirmedAvatars($botMeta.get())))) {
    return
  }

  botMetaV2Commit = botMetaV2Commit
    .then(async () => {
      const stored = await readMigrationStorage(storage)

      // A missing generation or a half-written migration is not an empty cache.
      if (!stored || stored.v2Committed !== Boolean(stored.v2) || (botMetaV2Active && !stored.v2Committed)) {
        return
      }

      const latest = stored.v2 ?? stored.v1 ?? {}
      const drop = !stored.multiFlag && canDropConfirmedAvatars(latest)
      const next = drop ? compactConfirmedAvatars(latest) : read && cacheFetchedAvatar(latest, read)

      if (!next) {
        return
      }

      if (stored.v2Committed || (!drop && read?.key.includes('::'))) {
        await writeBotMetaV2(storage, next, stored.v2Committed)
      } else {
        await writeStorageChecked(storage, BOT_META_V1_KEY, next)
      }

      recordPersistedInlineAvatars(next)
    })
    .catch(() => undefined)
}

/** True when confirmed server avatars may safely be omitted from localStorage. */
function canDropConfirmedAvatars(snapshot: BotMetaSnapshot): boolean {
  noteSnapshotConnections(snapshot)

  if (multiMachineSeen) {
    return false
  }

  if (typeof host.agents === 'function' && !singleMachineProven) {
    return false
  }

  return true
}

/** Omit inline base64 avatar data URLs from persisted bot metadata ONLY for
 *  entries whose exact bytes `profiles.get_asset` returned in this session,
 *  and ONLY on a proven single-machine install (#159315). Unconfirmed uploads,
 *  offline-only photos, and multi-machine disk copies are kept intact. */
function sanitizePersistedBotMeta(snapshot: BotMetaSnapshot): BotMetaSnapshot {
  const allowDrop = canDropConfirmedAvatars(snapshot)
  const next: BotMetaSnapshot = {}

  for (const [key, entry] of Object.entries(snapshot)) {
    if (!entry || typeof entry !== 'object') {
      continue
    }

    if (isInlineDataUrl(entry.image) && serverConfirmedAvatars.get(key) === entry.image) {
      const local = persistedInlineAvatars.get(key)
      // The server can still have the old photo after a failed replacement.
      // Refresh the view, but don't let an unrelated write erase the fallback.
      if (local && local !== entry.image) {
        next[key] = { ...entry, image: local }
      } else if (allowDrop) {
        const { image: _image, ...rest } = entry
        next[key] = rest
      } else {
        next[key] = entry
      }
    } else {
      next[key] = entry
    }
  }

  return next
}

async function writeStorageChecked(storage: BotMetaStorage, key: string, value: unknown): Promise<void> {
  const result = await storage.set(key, value)

  if (result === false) {
    throw new Error(`bot metadata storage write failed for ${key}`)
  }
}

async function removeStorageChecked(storage: BotMetaStorage, key: string): Promise<void> {
  const result = await storage.remove(key)

  if (result === false) {
    throw new Error(`bot metadata storage remove failed for ${key}`)
  }
}

async function hasVerifiedCommittedV2(storage: BotMetaStorage): Promise<boolean> {
  if (typeof storage.get !== 'function') {
    return false
  }

  const [storedV2, storedMarker] = await Promise.all([
    storage.get(BOT_META_V2_KEY),
    storage.get(BOT_META_MIGRATION_KEY)
  ])

  return storedMarker === true && isPlainRecord(storedV2)
}

async function writeBotMetaV2(storage: BotMetaStorage, snapshot: BotMetaSnapshot, committed: boolean) {
  // Once v1 is gone, clearing a committed marker would make the only good
  // copy unreadable on quit or quota failure. localStorage replaces one key
  // atomically, so only first-time migrations need the marker protocol.
  if (committed) {
    await writeStorageChecked(storage, BOT_META_V2_KEY, snapshot)

    return
  }

  await removeStorageChecked(storage, BOT_META_MIGRATION_KEY)

  try {
    await writeStorageChecked(storage, BOT_META_V2_KEY, snapshot)
    await writeStorageChecked(storage, BOT_META_MIGRATION_KEY, true)
  } catch (error) {
    await Promise.allSettled([BOT_META_MIGRATION_KEY, BOT_META_V2_KEY].map(key => storage.remove(key)))

    throw error
  }
}

export function commitBotMetaV2(storage: BotMetaStorage | undefined, snapshot: BotMetaSnapshot) {
  const persistedSnapshot = sanitizePersistedBotMeta(snapshot)

  const commit = botMetaV2Commit.then(async () => {
    if (typeof storage?.remove !== 'function' || typeof storage?.set !== 'function') {
      throw new Error('bot metadata v2 storage is unavailable')
    }

    await writeBotMetaV2(storage, persistedSnapshot, await hasVerifiedCommittedV2(storage))
    recordPersistedInlineAvatars(persistedSnapshot)
  })

  botMetaV2Commit = commit.catch(() => undefined)

  return commit
}

export function persistBotMetaSnapshot(value: Record<string, BotMeta>, scoped = false): Promise<void> {
  try {
    const storage = getPluginCtx()?.storage
    const useV2 = scoped || botMetaV2Active || Object.keys(value).some(key => key.includes('::'))

    if (useV2) {
      return commitBotMetaV2(storage, value).catch(() => undefined)
    }

    if (typeof storage?.set !== 'function') {
      return Promise.resolve()
    }

    const sanitized = sanitizePersistedBotMeta(value)

    return Promise.resolve<unknown>(storage.set(BOT_META_V1_KEY, sanitized))
      .then(result => {
        if (result !== false) {
          recordPersistedInlineAvatars(sanitized)
        }
      })
      .catch(() => undefined)
  } catch {
    return Promise.resolve()
  }
}

export function botOwner(owner: RosterRow | string): BotOwner {
  if (typeof owner === 'string') {
    const name = owner.trim()
    const route = migratedLocalRoutes.get(name)

    return {
      bot: route
        ? {
            name,
            sourceScoped: true,
            route
          }
        : {
            name
          },
      name,
      key: route ? botRouteKey(route) : name,
      route: route || null
    }
  }

  const name = String(owner?.name || '').trim()
  const route = botConnectionRoute(owner)

  return {
    bot: owner,
    name,
    key: route ? botRouteKey(route) : name,
    route
  }
}

const parseOrbShape = typeof sdk !== 'undefined' && 'parseOrbShape' in sdk ? sdk.parseOrbShape : undefined
const setPortalAgentAvatar =
  typeof sdk !== 'undefined' && 'setPortalAgentAvatar' in sdk ? sdk.setPortalAgentAvatar : undefined
const setProfileColor = typeof sdk !== 'undefined' && 'setProfileColor' in sdk ? sdk.setProfileColor : undefined

/** Keep the Redesign sidebar, Overview, and Agent Settings in sync whenever a bot's orb,
 *  mask color, or custom photo is saved through Bot Mode dialogs. `connectionId` scopes
 *  the record to the bot's machine; omitting it keeps the legacy bare key. */
export function mirrorOrbAppearanceToPortal(
  name: string,
  patch: Pick<BotMeta, 'color' | 'image' | 'shape'>,
  connectionId?: null | string
): void {
  if (!name) {
    return
  }

  const isLocalScope = !connectionId || connectionId === 'local'

  if (patch.color !== undefined && isLocalScope && setProfileColor) {
    setProfileColor(name, patch.color || null)
  }

  if (!setPortalAgentAvatar) {
    return
  }

  const orb = parseOrbShape?.(patch.shape)
  const hasImageUpdate = 'image' in patch
  // A rasterized classic face is not a photo: when one arrives, leave any
  // already-mirrored custom photo alone instead of clearing it.
  const removeImage = hasImageUpdate && !patch.image
  const cleanImage = patch.image && !isBackfilledFacePng(patch.image) ? patch.image : null
  const imagePatch = removeImage ? { image: null } : cleanImage ? { image: cleanImage } : {}
  const colorPatch = patch.color !== undefined ? { color: patch.color || null } : {}

  if (orb || 'image' in imagePatch || 'color' in colorPatch) {
    setPortalAgentAvatar(
      name,
      {
        ...(orb ? { index: orb.index, inverted: orb.inverted } : {}),
        ...colorPatch,
        ...imagePatch
      },
      connectionId
    )
  }
}

function mirrorHydratedEntries(snapshot: BotMetaSnapshot): void {
  for (const [key, meta] of Object.entries(snapshot)) {
    const separator = key.indexOf('::')
    const connectionId = separator > 0 ? key.slice(0, separator) : undefined
    const name = separator > 0 ? key.slice(separator + 2) : key

    if (!name || connectionId === 'legacy') {
      continue
    }

    const patch: Pick<BotMeta, 'color' | 'image' | 'shape'> = {}

    if (meta.color) {
      patch.color = meta.color
    }

    if (meta.shape) {
      patch.shape = meta.shape
    }

    if (meta.image && !isBackfilledFacePng(meta.image)) {
      patch.image = meta.image
    }

    if (Object.keys(patch).length > 0) {
      mirrorOrbAppearanceToPortal(name, patch, connectionId)
    }
  }
}

function hydrateBotMeta(snapshot: BotMetaSnapshot, remap: Map<string, string> | null = null): BotMetaSnapshot {
  const next = {
    ...snapshot
  }

  for (const [key, meta] of Object.entries($botMeta.get())) {
    const target = remap?.get(key) || key
    next[target] = {
      ...(next[target] || {}),
      ...meta
    }
  }

  $botMeta.set(next)
  mirrorHydratedEntries(next)

  return next
}

async function removeLegacyV1IfV2Verified(storage: BotMetaStorage | undefined): Promise<void> {
  if (!storage || typeof storage.remove !== 'function') {
    return
  }

  try {
    if (await hasVerifiedCommittedV2(storage)) {
      await storage.remove(BOT_META_V1_KEY)
    }
  } catch {
    /* best-effort cleanup of retired v1 copy */
  }
}

function resolveSoleLocalRoutes(
  v1: BotMetaSnapshot,
  union: AgentTopologyUnion,
  routes: ProfileRoute[]
): null | { migrated: BotMetaSnapshot; pendingLocalRoutes: Map<string, ProfileRoute> } {
  const localAgents = (union.agents || []).filter(agent => agent?.connectionKind === 'local')
  const migrated: BotMetaSnapshot = {}
  const pendingLocalRoutes = new Map<string, ProfileRoute>()

  for (const [name, meta] of Object.entries(v1)) {
    const existing = routes.find(candidate => candidate?.mode === 'local' && candidate?.profile === name)
    const fallbackAgent = existing ? null : localAgents.find(candidate => candidate.profile === name)
    const connectionId = existing?.connectionId || fallbackAgent?.connectionId

    if (!connectionId) {
      return null
    }

    const captured: ProfileRoute = {
      connectionId,
      mode: 'local',
      profile: name,
      targetProfile: existing?.targetProfile || fallbackAgent?.targetProfile || name
    }

    migrated[botRouteKey(captured)] = meta
    pendingLocalRoutes.set(name, captured)
  }

  return { migrated, pendingLocalRoutes }
}

function mergeSessionIntoMigrated(
  migrated: BotMetaSnapshot,
  pendingLocalRoutes: Map<string, ProfileRoute>
): BotMetaSnapshot {
  const remap = new Map([...pendingLocalRoutes].map(([name, route]) => [name, botRouteKey(route)]))
  const hydrated: BotMetaSnapshot = { ...migrated }

  for (const [key, meta] of Object.entries($botMeta.get())) {
    const target = remap.get(key) || key
    hydrated[target] = {
      ...(hydrated[target] || {}),
      ...meta
    }
  }

  return hydrated
}

async function readMigrationStorage(storage: BotMetaStorage | undefined): Promise<null | {
  multiFlag: boolean
  v1: BotMetaSnapshot | null
  v2: BotMetaSnapshot | null
  v2Committed: boolean
}> {
  if (typeof storage?.get !== 'function') {
    return { multiFlag: false, v1: null, v2: null, v2Committed: false }
  }

  try {
    const [v1, v2, v2Committed, multiFlag] = await Promise.all([
      storage.get(BOT_META_V1_KEY),
      storage.get(BOT_META_V2_KEY),
      storage.get(BOT_META_MIGRATION_KEY),
      storage.get(BOT_META_MULTI_MACHINE_KEY)
    ])

    return {
      multiFlag: multiFlag === true,
      v1: isPlainRecord(v1) ? (v1 as BotMetaSnapshot) : null,
      v2: isPlainRecord(v2) ? (v2 as BotMetaSnapshot) : null,
      v2Committed: v2Committed === true
    }
  } catch {
    return null
  }
}

/** Migrate name-keyed appearance state only when the live registry proves
 *  there is one local source. A v1 name cannot identify a machine in a
 *  multi-source desktop, so the conservative result there is to retain v1 as
 *  rollback data and leave remote rows unpainted. */
export async function migrateBotMeta(storage: BotMetaStorage | undefined = getPluginCtx()?.storage) {
  const stored = await readMigrationStorage(storage)

  if (!stored) {
    return false
  }

  if (stored.multiFlag) {
    multiMachineSeen = true
    multiMachinePersisted = true
    singleMachineProven = false
  }

  if (stored.v2Committed && stored.v2) {
    noteSnapshotConnections(stored.v2)
    recordPersistedInlineAvatars(stored.v2)
    hydrateBotMeta(stored.v2)
    botMetaV2Active = true

    // Never rewrite v2 at startup — any inline photo on disk might not have
    // reached the server yet or may belong to an inactive machine. Reclaim any
    // lingering v1 copy only after reading v2 and its marker back from disk.
    if (stored.v1) {
      await removeLegacyV1IfV2Verified(storage)
    }

    return true
  }

  if (!stored.v1 || typeof host.agents !== 'function') {
    if (stored.v1) {
      recordPersistedInlineAvatars(stored.v1)
      hydrateBotMeta(stored.v1)
    }

    return false
  }

  let union: AgentTopologyUnion
  let routes: ProfileRoute[]

  try {
    union = (await host.agents()) as AgentTopologyUnion
    routes = typeof host.profileRoutes === 'function' ? ((await host.profileRoutes()) as ProfileRoute[]) || [] : []
  } catch {
    recordPersistedInlineAvatars(stored.v1)
    hydrateBotMeta(stored.v1)

    return false
  }

  const soleLocal = observeAgentTopology(union, routes, storage, false)

  if (!soleLocal) {
    recordPersistedInlineAvatars(stored.v1)
    hydrateBotMeta(stored.v1)

    return false
  }

  const resolved = resolveSoleLocalRoutes(stored.v1, union, routes)

  if (!resolved) {
    recordPersistedInlineAvatars(stored.v1)
    hydrateBotMeta(stored.v1)

    return false
  }

  const hydrated = mergeSessionIntoMigrated(resolved.migrated, resolved.pendingLocalRoutes)

  try {
    await commitBotMetaV2(storage, hydrated)
  } catch {
    botMetaV2Active = false
    recordPersistedInlineAvatars(stored.v1)
    hydrateBotMeta(stored.v1)

    return false
  }

  // Delete v1 ONLY last, after v2 and its marker have been verified on disk.
  await removeLegacyV1IfV2Verified(storage)

  migratedLocalRoutes.clear()

  for (const [name, route] of resolved.pendingLocalRoutes) {
    migratedLocalRoutes.set(name, route)
  }

  hydrateBotMeta(hydrated)
  botMetaV2Active = true

  return true
}
