/**
 * Gateway side of Redesign's agent appearance: read a profile's Bot Mode
 * metadata + custom avatar into the local mirror, and write appearance edits
 * back without clobbering `title` / `groups` / `pinned` / `screenAutoOpen`.
 *
 * This file is core, so it talks to the gateway directly instead of importing
 * the Bot Mode plugin. It intentionally owns its copy of the 160px backfill
 * check: that heuristic is the contract for telling a rasterized classic face
 * from a real uploaded photo.
 */

import { JsonRpcGatewayError } from '@hermes/shared'

import { requestGatewayForAgent, requestGatewayForProfile, retainGatewayForAgent } from '@/store/gateway'
import { isKeptRoute } from '@/store/gateway-kept-routes'
import { isPrimaryRegistryRoute } from '@/store/gateway-shared-route'

import {
  $portalAgentAvatars,
  $portalAgentPhotos,
  formatOrbShape,
  isSafeAvatarDataUrl,
  parseOrbShape,
  portalAgentAvatarKey,
  portalAvatarClock,
  portalAvatarWrittenSince,
  type ResolvedPortalAgentAvatar,
  resolvePortalAgentAvatar,
  setPortalAgentAvatar
} from './portal-agent-avatar'
import { $profileColors, normalizeProfileKey, setProfileColor } from './profile'

export interface PortalAgentOwner {
  connectionId?: null | string
  profile: string
}

export interface PortalAgentAppearancePatch {
  color?: null | string
  /** `null` explicitly removes the custom photo. */
  image?: null | string
  index?: number
  inverted?: boolean
}

interface ProfilesListRow {
  has_avatar?: boolean
  name?: string
  ui_meta?: Record<string, unknown>
  ui_meta_revisions?: Record<string, number>
}

interface ProfilesListResult {
  profiles?: ProfilesListRow[]
}

interface ProfilesGetAssetResult {
  data?: string
  found?: boolean
}

interface ProfilesConfigureResult {
  applied?: {
    ui_meta?: boolean
    ui_meta_conflicts?: Record<string, unknown>
  }
}

/** How many times a configure re-reads the server after losing a CAS race. */
const CAS_ATTEMPTS = 3
/** Monotonic write fence per agent key so an older in-flight read never clobbers a newer local edit. */
const appearanceWriteEpoch = new Map<string, number>()
/** The roster backfill draws the classic SVG face at 160x160; uploads are 256. */
function isBackfilledAvatarPng(dataUrl: null | string | undefined): boolean {
  if (!dataUrl || !dataUrl.startsWith('data:image/png;base64,')) {
    return false
  }

  try {
    const bin = atob(dataUrl.slice('data:image/png;base64,'.length).slice(0, 48))

    if (bin.length < 24) {
      return false
    }

    const width =
      (bin.charCodeAt(16) << 24) | (bin.charCodeAt(17) << 16) | (bin.charCodeAt(18) << 8) | bin.charCodeAt(19)

    const height =
      (bin.charCodeAt(20) << 24) | (bin.charCodeAt(21) << 16) | (bin.charCodeAt(22) << 8) | bin.charCodeAt(23)

    return width === 160 && height === 160
  } catch {
    return false
  }
}

function ownerProfile(owner: PortalAgentOwner): string {
  return normalizeProfileKey(owner.profile)
}

function ownerConnection(owner: PortalAgentOwner): null | string {
  const connectionId = typeof owner.connectionId === 'string' ? owner.connectionId.trim() : ''

  return connectionId || null
}

function requestOnOwner<T>(
  owner: PortalAgentOwner,
  method: string,
  params: Record<string, unknown>,
  foreground = false
): Promise<T> {
  const profile = ownerProfile(owner)
  const connectionId = ownerConnection(owner)
  const options = foreground ? { spawnPriority: 'foreground' as const } : undefined

  return connectionId
    ? requestGatewayForAgent<T>(connectionId, profile, method, params, undefined, undefined, options)
    : requestGatewayForProfile<T>(profile, method, params, undefined, undefined, options)
}

function serverBotMeta(row: ProfilesListRow | null | undefined): Record<string, unknown> {
  const meta = row?.ui_meta?.['hermes-bots']

  return meta && typeof meta === 'object' && !Array.isArray(meta) ? (meta as Record<string, unknown>) : {}
}

async function readServerRow(owner: PortalAgentOwner): Promise<null | ProfilesListRow> {
  const result = await requestOnOwner<ProfilesListResult>(owner, 'profiles.list', {
    include_sessions: false
  })

  const profiles = Array.isArray(result?.profiles) ? result.profiles : []
  const profile = ownerProfile(owner)

  return profiles.find(row => row?.name === profile) ?? null
}

/** Drop the data-URL-only fields before a ui_meta write; they ride `profiles.set_asset`. */
function withoutDataUrlFields(meta: Record<string, unknown>): Record<string, unknown> {
  const { chat: _chat, image: _image, pet: _pet, ...rest } = meta

  return rest
}

/**
 * Read a profile's Bot Mode appearance into Redesign's local stores. Purely a
 * mirror: this never writes to the gateway. Existing custom photos always win
 * over a default orb, and a photo already cached locally is never replaced.
 */
async function fetchServerAvatarPhoto(
  owner: PortalAgentOwner,
  profile: string,
  row: ProfilesListRow,
  meta: Record<string, unknown>,
  localImage: null | string,
  onFailure?: () => void
): Promise<null | string | undefined> {
  if (!row.has_avatar && meta.imageKind === 'shape') {
    return null
  }

  if (localImage) {
    return undefined
  }

  const metaImage = typeof meta.image === 'string' ? meta.image : null

  if (isSafeAvatarDataUrl(metaImage) && !isBackfilledAvatarPng(metaImage)) {
    return metaImage
  }

  if (!row.has_avatar) {
    return undefined
  }

  try {
    const asset = await requestOnOwner<ProfilesGetAssetResult>(owner, 'profiles.get_asset', {
      asset: 'avatar',
      name: profile
    })

    if (asset?.found && isSafeAvatarDataUrl(asset.data) && !isBackfilledAvatarPng(asset.data)) {
      return asset.data
    }
  } catch (error) {
    /* older gateway: the orb is still a correct fallback */
    if (!(error instanceof JsonRpcGatewayError)) {
      onFailure?.()
    }
  }

  return undefined
}

const allAvatarsSyncInFlight = new Map<string, Promise<void>>()
const syncedConnections = new Set<string>()

interface BackgroundRead {
  avatars: ReturnType<typeof $portalAgentAvatars.get>
  photos: ReturnType<typeof $portalAgentPhotos.get>
  clock: number
  failed: boolean
  onFailure: () => void
  heldColors: Array<() => void>
  joined: boolean
}

const backgroundReads = new Map<string, BackgroundRead>()

function startBackgroundRead(): BackgroundRead {
  const read: BackgroundRead = {
    avatars: $portalAgentAvatars.get(),
    photos: $portalAgentPhotos.get(),
    clock: portalAvatarClock(),
    failed: false,
    onFailure: () => {
      read.failed = true
    },
    heldColors: [],
    joined: false
  }

  return read
}

function joinBackgroundRead(read: BackgroundRead | undefined): void {
  if (read) {
    read.joined = true
    read.heldColors.splice(0).forEach(write => write())
  }
}

function colorEdited(initial: BackgroundRead, key: string): boolean {
  return (
    initial.avatars[key]?.color !== $portalAgentAvatars.get()[key]?.color ||
    portalAvatarWrittenSince(key, 'color', initial.clock)
  )
}

// Profile colors are shared across browsers, so a background read writes them only once a foreground caller joins.
function writeProfileColor(
  profile: string,
  connectionId: null | string,
  color: null | string,
  startEpoch: number,
  initial?: BackgroundRead
): void {
  if (connectionId && connectionId !== 'local') {
    return
  }

  if (!initial) {
    setProfileColor(profile, color)

    return
  }

  const key = portalAgentAvatarKey(profile, connectionId)

  initial.heldColors.push(() => {
    if ((appearanceWriteEpoch.get(key) ?? 0) === startEpoch && !colorEdited(initial, key)) {
      setProfileColor(profile, color)
    }
  })

  if (initial.joined) {
    joinBackgroundRead(initial)
  }
}

// Bot Mode bypasses the settings write epoch, so drop each field edited while the read was in flight.
function dropEditedFields(patch: PortalAgentAppearancePatch, initial: BackgroundRead, key: string): void {
  const before = initial.avatars[key]
  const current = $portalAgentAvatars.get()[key]

  if (colorEdited(initial, key)) {
    delete patch.color
  }

  if (
    before?.index !== current?.index ||
    before?.inverted !== current?.inverted ||
    portalAvatarWrittenSince(key, 'orb', initial.clock)
  ) {
    delete patch.index
    delete patch.inverted
  }

  if (initial.photos[key] !== $portalAgentPhotos.get()[key] || portalAvatarWrittenSince(key, 'image', initial.clock)) {
    delete patch.image
  }
}

async function applyServerRowToLocal(
  owner: PortalAgentOwner,
  row: ProfilesListRow,
  startEpoch: number,
  /** The source that supplied the row; asset reads ride it while the cache stays under `owner`. */
  fetchOwner: PortalAgentOwner = owner,
  initial?: BackgroundRead
): Promise<void> {
  const profile = ownerProfile(owner)
  const connectionId = ownerConnection(owner)
  const key = portalAgentAvatarKey(profile, connectionId)

  if ((appearanceWriteEpoch.get(key) ?? 0) !== startEpoch) {
    return
  }

  const meta = serverBotMeta(row)
  const local = resolvePortalAgentAvatar(
    profile,
    $portalAgentAvatars.get(),
    $profileColors.get(),
    undefined,
    connectionId
  )

  const patch: PortalAgentAppearancePatch = {}

  if ('color' in meta) {
    const nextColor = typeof meta.color === 'string' && meta.color.trim() ? meta.color.trim() : null
    patch.color = nextColor
    writeProfileColor(profile, connectionId, nextColor, startEpoch, initial)
  }

  const orb = parseOrbShape(typeof meta.shape === 'string' ? meta.shape : null)

  if (orb) {
    patch.index = orb.index
    patch.inverted = orb.inverted
  }

  const nextPhoto = await fetchServerAvatarPhoto(fetchOwner, profile, row, meta, local.image, initial?.onFailure)

  if (nextPhoto !== undefined) {
    patch.image = nextPhoto
  }

  if ((appearanceWriteEpoch.get(key) ?? 0) !== startEpoch) {
    return
  }

  if (initial) {
    dropEditedFields(patch, initial, key)
  }

  if (Object.keys(patch).length > 0) {
    setPortalAgentAvatar(profile, patch, connectionId)
  }

  if (initial && 'color' in patch) {
    initial.avatars = { ...initial.avatars, [key]: $portalAgentAvatars.get()[key] ?? {} }
  }
}

export async function syncProfileAvatarFromGateway(owner: PortalAgentOwner): Promise<void> {
  const profile = ownerProfile(owner)
  const connectionId = ownerConnection(owner)
  const key = portalAgentAvatarKey(profile, connectionId)
  const startEpoch = appearanceWriteEpoch.get(key) ?? 0
  let row: null | ProfilesListRow

  try {
    row = await readServerRow(owner)
  } catch {
    return
  }

  if (!row) {
    return
  }

  await applyServerRowToLocal(owner, row, startEpoch)
}

/** Hydrate every profile's custom artwork/appearance from one `profiles.list` call on boot and
 *  gateway reconnect so in-memory `$portalAgentPhotos` never stays empty after reload/restart (#166319). */
export function syncAllProfileAvatarsFromGateway(options?: {
  background?: boolean
  connectionId?: null | string
  profile?: null | string
}): Promise<void> {
  const connectionId = ownerConnection({ connectionId: options?.connectionId, profile: options?.profile ?? 'default' })
  const flightKey = connectionId ?? 'local'
  const existing = allAvatarsSyncInFlight.get(flightKey)

  if (existing) {
    if (!options?.background) {
      joinBackgroundRead(backgroundReads.get(flightKey))
    }

    return existing
  }

  const owner: PortalAgentOwner = {
    connectionId,
    profile: options?.profile?.trim() || 'default'
  }

  const initial = options?.background ? startBackgroundRead() : undefined

  if (initial) {
    backgroundReads.set(flightKey, initial)
  }

  const flight = (async () => {
    let result: ProfilesListResult

    // Snapshot before the read: a profile edited while this list is in flight
    // must not be overwritten by the row that read started with (#167888).
    const startEpochs = new Map(appearanceWriteEpoch)

    try {
      result = await requestOnOwner<ProfilesListResult>(owner, 'profiles.list', {
        include_sessions: false
      })
    } catch {
      return
    }

    const profiles = Array.isArray(result?.profiles) ? result.profiles : []
    const tasks: Array<Promise<void>> = []

    for (const row of profiles) {
      const name = typeof row?.name === 'string' ? row.name.trim() : ''

      if (!name) {
        continue
      }

      const rowOwner: PortalAgentOwner = { connectionId, profile: name }
      const key = portalAgentAvatarKey(name, connectionId)
      const startEpoch = startEpochs.get(key) ?? 0
      // One gateway answers `profiles.get_asset` for every profile it listed;
      // per-profile backend reads would open secondary connections.
      tasks.push(applyServerRowToLocal(rowOwner, row, startEpoch, owner, initial))
    }

    await Promise.allSettled(tasks)

    if (!initial?.failed) {
      syncedConnections.add(flightKey)
    }
  })().finally(() => {
    if (allAvatarsSyncInFlight.get(flightKey) === flight) {
      allAvatarsSyncInFlight.delete(flightKey)
      backgroundReads.delete(flightKey)
    }
  })

  allAvatarsSyncInFlight.set(flightKey, flight)

  return flight
}

export async function syncBackgroundProfileAvatars(connectionId: string, profile?: string): Promise<void> {
  const route = normalizeProfileKey(profile)
  const sync = () => syncAllProfileAvatarsFromGateway({ background: true, connectionId, profile: route })

  if (isKeptRoute(connectionId, route) || isPrimaryRegistryRoute(connectionId, route)) {
    await sync()

    return
  }

  if (syncedConnections.has(connectionId) || allAvatarsSyncInFlight.has(connectionId)) {
    return
  }

  // A one-off socket closes between requests, so each photo read would dial again.
  const release = await retainGatewayForAgent(connectionId, route).catch(() => null)

  if (release) {
    await sync().finally(release)
  }
}

interface LocalAppearanceFlags {
  appearanceChanged: boolean
  imageChanged: boolean
}

function applyLocalAppearance(
  profile: string,
  connectionId: null | string,
  patch: PortalAgentAppearancePatch
): LocalAppearanceFlags {
  const colorChanged = 'color' in patch

  if (colorChanged && (!connectionId || connectionId === 'local')) {
    setProfileColor(profile, patch.color ?? null)
  }

  const appearanceChanged = 'index' in patch || 'inverted' in patch
  const imageChanged = 'image' in patch

  if (!appearanceChanged && !imageChanged && !colorChanged) {
    return { appearanceChanged, imageChanged }
  }

  const localPatch: { color?: null | string; image?: null | string; index?: number; inverted?: boolean } = {}

  if (colorChanged) {
    localPatch.color = patch.color ?? null
  }

  if (patch.index !== undefined) {
    localPatch.index = patch.index
  }

  if (patch.inverted !== undefined) {
    localPatch.inverted = patch.inverted
  }

  if (imageChanged) {
    localPatch.image = patch.image ?? null
  }

  setPortalAgentAvatar(profile, localPatch, connectionId)

  return { appearanceChanged, imageChanged }
}

function buildServerAppearanceFields(
  patch: PortalAgentAppearancePatch,
  before: Pick<ResolvedPortalAgentAvatar, 'image' | 'index' | 'inverted'>,
  { appearanceChanged, imageChanged }: LocalAppearanceFlags
): Record<string, unknown> {
  const fields: Record<string, unknown> = {}

  if ('color' in patch) {
    fields.color = patch.color ?? null
  }

  if (appearanceChanged) {
    fields.shape = formatOrbShape(patch.index ?? before.index, patch.inverted ?? before.inverted)
  }

  if (imageChanged) {
    fields.imageKind = patch.image ? 'photo' : 'shape'
  } else if (appearanceChanged && !before.image) {
    fields.imageKind = 'shape'
  }

  if ('color' in patch || appearanceChanged || imageChanged) {
    fields.custom = true
  }

  return fields
}

function buildMergedUiMeta(row: ProfilesListRow, fields: Record<string, unknown>): Record<string, unknown> {
  return {
    'hermes-bots': {
      ...withoutDataUrlFields(serverBotMeta(row)),
      ...fields
    }
  }
}

async function configureServerUiMeta(
  owner: PortalAgentOwner,
  profile: string,
  fields: Record<string, unknown>,
  initialRow: ProfilesListRow
): Promise<null | ProfilesListRow> {
  let row: null | ProfilesListRow = initialRow

  for (let attempt = 0; attempt < CAS_ATTEMPTS && row; attempt += 1) {
    if (attempt > 0) {
      try {
        row = await readServerRow(owner)
      } catch {
        break
      }
    }

    if (!row) {
      break
    }

    const revisions = row.ui_meta_revisions
    const revision = revisions ? Math.max(0, Number(revisions['hermes-bots'] || 0)) : null

    const params: Record<string, unknown> = {
      name: profile,
      ui_meta: buildMergedUiMeta(row, fields)
    }

    if (revision !== null && Number.isFinite(revision)) {
      params.ui_meta_expected_revisions = { 'hermes-bots': revision }
    }

    let result: ProfilesConfigureResult

    try {
      result = await requestOnOwner<ProfilesConfigureResult>(owner, 'profiles.configure', params, true)
    } catch {
      return null
    }

    if (!result?.applied?.ui_meta_conflicts) {
      break
    }
  }

  return row
}

async function syncServerAvatarAsset(
  owner: PortalAgentOwner,
  profile: string,
  image: null | string | undefined,
  beforeImage: null | string,
  hadServerAvatar: boolean
): Promise<void> {
  try {
    if (isSafeAvatarDataUrl(image) && image !== beforeImage) {
      await requestOnOwner(
        owner,
        'profiles.set_asset',
        {
          asset: 'avatar',
          data: image,
          name: profile
        },
        true
      )
    } else if (image === null && hadServerAvatar) {
      await requestOnOwner(
        owner,
        'profiles.set_asset',
        {
          asset: 'avatar',
          clear: true,
          name: profile
        },
        true
      )
    }
  } catch {
    /* older gateway: the local mirror still carries the change */
  }
}

/**
 * Merge one appearance edit into the profile's existing `ui_meta['hermes-bots']`
 * and its avatar asset. Local stores update immediately; the gateway round-trip
 * preserves every non-appearance key and uses CAS revisions when supported.
 */
export async function persistPortalAgentAppearance(
  owner: PortalAgentOwner,
  patch: PortalAgentAppearancePatch,
  options: { throwOnFailure?: boolean } = {}
): Promise<void> {
  const profile = ownerProfile(owner)
  const connectionId = ownerConnection(owner)
  const key = portalAgentAvatarKey(profile, connectionId)
  appearanceWriteEpoch.set(key, (appearanceWriteEpoch.get(key) ?? 0) + 1)

  const before = resolvePortalAgentAvatar(
    profile,
    $portalAgentAvatars.get(),
    $profileColors.get(),
    undefined,
    connectionId
  )

  const avatarsBefore = $portalAgentAvatars.get()
  const colorsBefore = $profileColors.get()

  const flags = applyLocalAppearance(profile, connectionId, patch)

  try {
    let row: null | ProfilesListRow

    try {
      row = await readServerRow(owner)
    } catch (error) {
      if (options.throwOnFailure) {
        throw error
      }

      return
    }

    if (!row) {
      if (options.throwOnFailure) {
        throw new Error('The agent appearance could not be saved.')
      }

      return
    }

    const fields = buildServerAppearanceFields(patch, before, flags)
    const reconciledRow = await configureServerUiMeta(owner, profile, fields, row)

    if (!reconciledRow) {
      if (options.throwOnFailure) {
        throw new Error('The agent appearance could not be saved.')
      }

      return
    }

    const shouldClearStaleAvatar =
      !flags.imageChanged && fields.imageKind === 'shape' && Boolean(reconciledRow.has_avatar)

    if (!flags.imageChanged && !shouldClearStaleAvatar) {
      return
    }

    await syncServerAvatarAsset(
      owner,
      profile,
      shouldClearStaleAvatar ? null : patch.image,
      before.image,
      Boolean(reconciledRow.has_avatar) || Boolean(before.image)
    )
  } catch (error) {
    if (options.throwOnFailure) {
      $portalAgentAvatars.set(avatarsBefore)
      $profileColors.set(colorsBefore)
      throw error
    }
  }
}
