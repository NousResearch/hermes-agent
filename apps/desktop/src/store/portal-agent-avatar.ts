import { atom } from 'nanostores'

import { Codecs, persistentAtom } from '@/lib/persisted'
import { portalAgentSwatch, type PortalAgentSwatch } from '@/lib/portal-profile-color'
import { resolveProfileColor } from '@/lib/profile-color'
import { normalizeProfileKey } from '@/store/profile'
/** Total avatars in the Figma Artwork sheet (DUK4TVmEOoIrej6IJVq6uc, node 17030:3: 16×16). */
export const PORTAL_AVATAR_COUNT = 256
export const PORTAL_AVATAR_GRID = 16
/** Default agent wears Figma's Blue example (avatar-031 → 0-based index 30). */
export const DEFAULT_AGENT_AVATAR_INDEX = 30

export interface PortalAgentAvatarConfig {
  /** 0..255 index into `agent-avatars-sheet.avif`. */
  index?: number
  /** True applies Figma's 17032:1384 inverted duotone pass before the color mask. */
  inverted?: boolean
  /** Optional connection-scoped mask color so remote same-named agents don't clobber local. */
  color?: null | string
  /** Optional custom uploaded/generated photo data URL (kept in memory, never duplicated in localStorage). */
  image?: null | string
}
export interface ParsedOrbShape {
  index: number
  inverted: boolean
}

const ORB_SHAPE_RE = /^orb:(\d{1,3})(:inv)?$/
const RASTER_DATA_URL_RE = /^data:image\/(png|jpe?g|webp|gif);base64,/i

export function isSafeAvatarDataUrl(value: null | string | undefined): value is string {
  return typeof value === 'string' && RASTER_DATA_URL_RE.test(value.trim())
}
export function clampAvatarIndex(index: number): number {
  if (!Number.isFinite(index)) {
    return DEFAULT_AGENT_AVATAR_INDEX
  }

  return ((Math.trunc(index) % PORTAL_AVATAR_COUNT) + PORTAL_AVATAR_COUNT) % PORTAL_AVATAR_COUNT
}

/** Parse a synced `BotMeta.shape` orb token (`orb:30` or `orb:30:inv`). */
export function parseOrbShape(shape: null | string | undefined): ParsedOrbShape | null {
  if (!shape) {
    return null
  }

  const match = ORB_SHAPE_RE.exec(shape.trim())

  if (!match) {
    return null
  }

  const index = Number.parseInt(match[1]!, 10)

  if (index < 0 || index >= PORTAL_AVATAR_COUNT) {
    return null
  }

  return { index, inverted: Boolean(match[2]) }
}

/** Encode an orb selection for `BotMeta.shape` so it syncs across machines via `profiles.configure`. */
export function formatOrbShape(index: number, inverted = false): string {
  const clamped = clampAvatarIndex(index)

  return inverted ? `orb:${clamped}:inv` : `orb:${clamped}`
}

/** Deterministic avatar index in 0..255 for a profile name; default/hermes gets avatar-031 (index 30). */
export function defaultAvatarIndexFor(profile: null | string | undefined): number {
  const key = normalizeProfileKey(profile)

  if (key === 'default' || key === 'hermes') {
    return DEFAULT_AGENT_AVATAR_INDEX
  }

  let hash = 2166136261

  for (let i = 0; i < key.length; i += 1) {
    hash ^= key.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }

  return (hash >>> 0) % PORTAL_AVATAR_COUNT
}

function sanitizePersistedAvatarConfig(value: unknown): Omit<PortalAgentAvatarConfig, 'image'> | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return null
  }

  const raw = value as Record<string, unknown>
  const out: Omit<PortalAgentAvatarConfig, 'image'> = {}

  if (
    typeof raw.index === 'number' &&
    Number.isInteger(raw.index) &&
    raw.index >= 0 &&
    raw.index < PORTAL_AVATAR_COUNT
  ) {
    out.index = raw.index
  }

  if (typeof raw.inverted === 'boolean') {
    out.inverted = raw.inverted
  }

  if (typeof raw.color === 'string' && raw.color.trim()) {
    out.color = raw.color.trim()
  }

  return Object.keys(out).length > 0 ? out : null
}

/** Compact per-agent orb preferences persisted in localStorage (base64 photos stay in memory below). */
export const $portalAgentAvatars = persistentAtom<Record<string, PortalAgentAvatarConfig>>(
  'hermes.desktop.portalAgentAvatars.v1',
  {},
  Codecs.json(value => {
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      return {}
    }

    const out: Record<string, PortalAgentAvatarConfig> = {}

    for (const [key, entry] of Object.entries(value as Record<string, unknown>)) {
      const parsed = sanitizePersistedAvatarConfig(entry)

      if (parsed) {
        out[normalizeProfileKey(key)] = parsed
      }
    }

    return out
  })
)

/** In-memory mirror of synced/uploaded custom avatar data URLs (avoids duplicating base64 PNGs in localStorage). */
export const $portalAgentPhotos = atom<Record<string, null | string>>({})

/** Storage key for one agent's appearance: bare key for local/unscoped, `${connectionId}:${profile}` for remotes. */
export function portalAgentAvatarKey(profile: string, connectionId?: null | string): string {
  const key = normalizeProfileKey(profile)
  const scope = typeof connectionId === 'string' ? connectionId.trim() : ''

  return scope && scope !== 'local' ? `${scope}:${key}` : key
}

function dropPortalAvatarKey(key: string): void {
  const current = $portalAgentAvatars.get()

  if (Object.hasOwn(current, key)) {
    const { [key]: _dropped, ...rest } = current
    $portalAgentAvatars.set(rest)
  }

  const photos = $portalAgentPhotos.get()

  if (Object.hasOwn(photos, key)) {
    const { [key]: _droppedPhoto, ...restPhotos } = photos
    $portalAgentPhotos.set(restPhotos)
  }
}

type AvatarField = 'color' | 'image' | 'orb'
const avatarWrites = new Map<string, number>()
let avatarClock = 0

export const portalAvatarClock = (): number => avatarClock
export const portalAvatarWrittenSince = (key: string, field: AvatarField, clock: number): boolean =>
  (avatarWrites.get(`${field}:${key}`) ?? 0) > clock

function stampAvatarWrite(key: string, field: AvatarField): void {
  avatarClock += 1
  avatarWrites.set(`${field}:${key}`, avatarClock)
}

function stampAvatarEdit(key: string, patch: PortalAgentAvatarConfig): void {
  if ('color' in patch) {
    stampAvatarWrite(key, 'color')
  }

  if (patch.index !== undefined || patch.inverted !== undefined) {
    stampAvatarWrite(key, 'orb')
  }
}

function setPortalPhotoKey(key: string, image: null | string | undefined): void {
  stampAvatarWrite(key, 'image')
  const photos = $portalAgentPhotos.get()
  const nextPhoto = isSafeAvatarDataUrl(image) ? image : null

  if (photos[key] !== nextPhoto) {
    $portalAgentPhotos.set({ ...photos, [key]: nextPhoto })
  }
}

export function setPortalAgentAvatar(
  profile: string,
  patch: PortalAgentAvatarConfig | null,
  connectionId?: null | string,
  /** The user chose these values, so an older read must not replace them even if they look unchanged. */
  edited = false
): void {
  const key = portalAgentAvatarKey(profile, connectionId)

  if (patch === null) {
    dropPortalAvatarKey(key)

    return
  }

  if (edited) {
    stampAvatarEdit(key, patch)
  }

  if ('image' in patch) {
    setPortalPhotoKey(key, patch.image)
  }

  if (patch.index === undefined && patch.inverted === undefined && !('color' in patch)) {
    return
  }

  const current = $portalAgentAvatars.get()

  const prev = (Object.hasOwn(current, key) ? current[key] : undefined) ?? {}
  const merged: Omit<PortalAgentAvatarConfig, 'image'> = {
    ...(prev.index !== undefined ? { index: prev.index } : {}),
    ...(prev.inverted !== undefined ? { inverted: prev.inverted } : {}),
    ...(prev.color ? { color: prev.color } : {})
  }

  if (patch.index !== undefined) {
    merged.index = clampAvatarIndex(patch.index)
  }

  if (patch.inverted !== undefined) {
    merged.inverted = patch.inverted
  }

  if ('color' in patch) {
    if (typeof patch.color === 'string' && patch.color.trim()) {
      merged.color = patch.color.trim()
    } else {
      delete merged.color
    }
  }

  const sanitized = sanitizePersistedAvatarConfig(merged)

  if (!sanitized) {
    if (Object.hasOwn(current, key)) {
      const { [key]: _dropped, ...rest } = current
      $portalAgentAvatars.set(rest)
    }

    return
  }

  $portalAgentAvatars.set({ ...current, [key]: sanitized })
}

export function rekeyPortalAgentAvatar(fromProfile: string, toProfile?: string, connectionId?: null | string): void {
  const fromKey = portalAgentAvatarKey(fromProfile, connectionId)
  const current = $portalAgentAvatars.get()
  const photos = $portalAgentPhotos.get()

  if (Object.hasOwn(current, fromKey)) {
    const { [fromKey]: entry, ...rest } = current
    $portalAgentAvatars.set(
      toProfile === undefined ? rest : { ...rest, [portalAgentAvatarKey(toProfile, connectionId)]: entry }
    )
  }

  if (Object.hasOwn(photos, fromKey)) {
    const { [fromKey]: photo, ...restPhotos } = photos
    $portalAgentPhotos.set(
      toProfile === undefined ? restPhotos : { ...restPhotos, [portalAgentAvatarKey(toProfile, connectionId)]: photo }
    )
  }
}
export function dropPortalAgentAvatar(profile: string, connectionId?: null | string): void {
  rekeyPortalAgentAvatar(profile, undefined, connectionId)
}

export interface ResolvedPortalAgentAvatar {
  index: number
  inverted: boolean
  image: null | string
  mask: PortalAgentSwatch
}

/** Resolve one agent's stored appearance. Local/unscoped agents read the bare key; remote
 *  connections read ONLY their own `${connectionId}:${profile}` slot so changing a local
 *  agent's artwork never bleeds onto a same-named remote agent (HADESK-291). */
function storedAvatarFor(
  storedAvatars: Readonly<Record<string, PortalAgentAvatarConfig>>,
  profile: null | string | undefined,
  connectionId?: null | string
): PortalAgentAvatarConfig | undefined {
  const key = normalizeProfileKey(profile)
  const scopedKey = portalAgentAvatarKey(key, connectionId)
  const photos = $portalAgentPhotos.get()
  const base = Object.hasOwn(storedAvatars, scopedKey) ? storedAvatars[scopedKey] : undefined
  const resolvedPhoto = Object.hasOwn(photos, scopedKey) ? photos[scopedKey] : undefined

  if (!base && resolvedPhoto === undefined) {
    return undefined
  }

  return {
    ...base,
    ...(resolvedPhoto !== undefined ? { image: resolvedPhoto } : {})
  }
}

/** Resolve the exact orb artwork, invert mode, mask swatch, and custom photo for an agent. */
export function resolvePortalAgentAvatar(
  profile: null | string | undefined,
  storedAvatars: Readonly<Record<string, PortalAgentAvatarConfig>>,
  profileColors: Readonly<Record<string, string>>,
  overrides?: {
    color?: null | string
    image?: null | string
    index?: number
    inverted?: boolean
    shape?: null | string
  },
  connectionId?: null | string
): ResolvedPortalAgentAvatar {
  const key = normalizeProfileKey(profile)
  const isRemote = portalAgentAvatarKey(key, connectionId) !== key
  const stored = storedAvatarFor(storedAvatars, key, connectionId)
  const parsedShape = parseOrbShape(overrides?.shape)
  const index = clampAvatarIndex(overrides?.index ?? parsedShape?.index ?? stored?.index ?? defaultAvatarIndexFor(key))
  const inverted = overrides?.inverted ?? parsedShape?.inverted ?? stored?.inverted ?? false
  const image = overrides && 'image' in overrides ? (overrides.image ?? null) : (stored?.image ?? null)
  const ownProfileColor = Object.hasOwn(profileColors, key) ? profileColors[key] : undefined
  const resolvedColor =
    overrides?.color !== undefined && overrides.color !== null
      ? overrides.color
      : (stored?.color ??
        (isRemote ? resolveProfileColor(key, {}) : (ownProfileColor ?? resolveProfileColor(key, profileColors))))
  const mask = portalAgentSwatch(resolvedColor)

  return { image, index, inverted, mask }
}
