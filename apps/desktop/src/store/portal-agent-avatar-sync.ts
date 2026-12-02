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

import { requestGatewayForAgent, requestGatewayForProfile } from '@/store/gateway'

import {
  $portalAgentAvatars,
  formatOrbShape,
  parseOrbShape,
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
  params: Record<string, unknown>
): Promise<T> {
  const profile = ownerProfile(owner)
  const connectionId = ownerConnection(owner)

  return connectionId
    ? requestGatewayForAgent<T>(connectionId, profile, method, params)
    : requestGatewayForProfile<T>(profile, method, params)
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
export async function syncProfileAvatarFromGateway(owner: PortalAgentOwner): Promise<void> {
  const profile = ownerProfile(owner)
  const connectionId = ownerConnection(owner)
  let row: null | ProfilesListRow

  try {
    row = await readServerRow(owner)
  } catch {
    return
  }

  if (!row) {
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

  if ('color' in meta) {
    setProfileColor(profile, typeof meta.color === 'string' && meta.color.trim() ? meta.color : null)
  }

  const patch: { image?: null | string; index?: number; inverted?: boolean } = {}
  const orb = parseOrbShape(typeof meta.shape === 'string' ? meta.shape : null)

  if (orb) {
    patch.index = orb.index
    patch.inverted = orb.inverted
  }

  if (!local.image) {
    if (typeof meta.image === 'string' && meta.image && !isBackfilledAvatarPng(meta.image)) {
      patch.image = meta.image
    } else if (row.has_avatar) {
      try {
        const asset = await requestOnOwner<ProfilesGetAssetResult>(owner, 'profiles.get_asset', {
          asset: 'avatar',
          name: profile
        })

        if (asset?.found && asset.data && !isBackfilledAvatarPng(asset.data)) {
          patch.image = asset.data
        }
      } catch {
        /* older gateway: the orb is still a correct fallback */
      }
    }
  }

  if (patch.index !== undefined || patch.inverted !== undefined || patch.image !== undefined) {
    setPortalAgentAvatar(profile, patch, connectionId)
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
  if ('color' in patch) {
    setProfileColor(profile, patch.color ?? null)
  }

  const appearanceChanged = 'index' in patch || 'inverted' in patch
  const imageChanged = 'image' in patch

  if (!appearanceChanged && !imageChanged) {
    return { appearanceChanged, imageChanged }
  }

  const localPatch: { image?: null | string; index?: number; inverted?: boolean } = {}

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
      result = await requestOnOwner<ProfilesConfigureResult>(owner, 'profiles.configure', params)
    } catch {
      break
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
    if (typeof image === 'string' && image.trim() && image !== beforeImage) {
      await requestOnOwner(owner, 'profiles.set_asset', {
        asset: 'avatar',
        data: image,
        name: profile
      })
    } else if (image === null && hadServerAvatar) {
      await requestOnOwner(owner, 'profiles.set_asset', {
        asset: 'avatar',
        clear: true,
        name: profile
      })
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
  patch: PortalAgentAppearancePatch
): Promise<void> {
  const profile = ownerProfile(owner)
  const connectionId = ownerConnection(owner)

  const before = resolvePortalAgentAvatar(
    profile,
    $portalAgentAvatars.get(),
    $profileColors.get(),
    undefined,
    connectionId
  )

  const flags = applyLocalAppearance(profile, connectionId, patch)

  let row: null | ProfilesListRow

  try {
    row = await readServerRow(owner)
  } catch {
    return
  }

  if (!row) {
    return
  }

  const fields = buildServerAppearanceFields(patch, before, flags)
  const reconciledRow = await configureServerUiMeta(owner, profile, fields, row)

  if (!flags.imageChanged || !reconciledRow) {
    return
  }

  await syncServerAvatarAsset(
    owner,
    profile,
    patch.image,
    before.image,
    Boolean(reconciledRow.has_avatar) || Boolean(before.image)
  )
}
