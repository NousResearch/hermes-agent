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
  /** Optional custom uploaded/generated photo data URL (mirrored from Bot Mode / profile assets). */
  image?: null | string
}

export interface ParsedOrbShape {
  index: number
  inverted: boolean
}

const ORB_SHAPE_RE = /^orb:(\d{1,3})(:inv)?$/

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

function sanitizeAvatarConfig(value: unknown): PortalAgentAvatarConfig | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return null
  }

  const raw = value as Record<string, unknown>
  const out: PortalAgentAvatarConfig = {}

  if (typeof raw.index === 'number' && Number.isInteger(raw.index) && raw.index >= 0 && raw.index < PORTAL_AVATAR_COUNT) {
    out.index = raw.index
  }

  if (typeof raw.inverted === 'boolean') {
    out.inverted = raw.inverted
  }

  if (typeof raw.image === 'string' && raw.image.trim()) {
    out.image = raw.image
  } else if (raw.image === null) {
    out.image = null
  }

  return Object.keys(out).length > 0 ? out : null
}

/** Per-profile artwork orb customization (index, inverted flag, mirrored custom photo). */
export const $portalAgentAvatars = persistentAtom<Record<string, PortalAgentAvatarConfig>>(
  'hermes.desktop.portalAgentAvatars.v1',
  {},
  Codecs.json(value => {
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      return {}
    }

    const out: Record<string, PortalAgentAvatarConfig> = {}

    for (const [key, entry] of Object.entries(value as Record<string, unknown>)) {
      const parsed = sanitizeAvatarConfig(entry)

      if (parsed) {
        out[normalizeProfileKey(key)] = parsed
      }
    }

    return out
  })
)

/** Storage key for one agent's appearance: connection-scoped when known, bare otherwise. */
export function portalAgentAvatarKey(profile: string, connectionId?: null | string): string {
  const key = normalizeProfileKey(profile)
  const scope = typeof connectionId === 'string' ? connectionId.trim() : ''

  return scope ? `${scope}:${key}` : key
}

export function setPortalAgentAvatar(
  profile: string,
  patch: PortalAgentAvatarConfig | null,
  connectionId?: null | string
): void {
  const key = portalAgentAvatarKey(profile, connectionId)
  const current = $portalAgentAvatars.get()

  if (patch === null) {
    if (!Object.hasOwn(current, key)) {
      return
    }

    const { [key]: _dropped, ...rest } = current
    $portalAgentAvatars.set(rest)

    return
  }

  const prev = current[key] ?? {}
  const merged: PortalAgentAvatarConfig = { ...prev }

  if (patch.index !== undefined) {
    merged.index = clampAvatarIndex(patch.index)
  }

  if (patch.inverted !== undefined) {
    merged.inverted = patch.inverted
  }

  if ('image' in patch) {
    // Keep an explicit null: it shadows a legacy bare-record photo during
    // connection-scoped lookup, so choosing an orb really removes the photo.
    merged.image = patch.image || null
  }

  const sanitized = sanitizeAvatarConfig(merged)

  if (!sanitized) {
    if (Object.hasOwn(current, key)) {
      const { [key]: _dropped, ...rest } = current
      $portalAgentAvatars.set(rest)
    }

    return
  }

  $portalAgentAvatars.set({ ...current, [key]: sanitized })
}

export function rekeyPortalAgentAvatar(
  fromProfile: string,
  toProfile?: string,
  connectionId?: null | string
): void {
  const fromKey = portalAgentAvatarKey(fromProfile, connectionId)
  const current = $portalAgentAvatars.get()

  if (!Object.hasOwn(current, fromKey)) {
    return
  }

  const { [fromKey]: entry, ...rest } = current

  if (toProfile === undefined) {
    $portalAgentAvatars.set(rest)

    return
  }

  $portalAgentAvatars.set({ ...rest, [portalAgentAvatarKey(toProfile, connectionId)]: entry })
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

/** Resolve one agent's stored appearance: its connection-scoped record, with the bare
 *  (pre-scoping) record filling every key it does not carry. */
function storedAvatarFor(
  storedAvatars: Readonly<Record<string, PortalAgentAvatarConfig>>,
  profile: null | string | undefined,
  connectionId?: null | string
): PortalAgentAvatarConfig | undefined {
  const key = normalizeProfileKey(profile)
  const scopedKey = portalAgentAvatarKey(key, connectionId)
  const bare = storedAvatars[key]

  if (scopedKey === key) {
    return bare
  }

  const scoped = storedAvatars[scopedKey]

  if (!scoped) {
    return bare
  }

  return bare ? { ...bare, ...scoped } : scoped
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
  const stored = storedAvatarFor(storedAvatars, key, connectionId)
  const parsedShape = parseOrbShape(overrides?.shape)
  const index = clampAvatarIndex(
    overrides?.index ?? parsedShape?.index ?? stored?.index ?? defaultAvatarIndexFor(key)
  )
  const inverted = overrides?.inverted ?? parsedShape?.inverted ?? stored?.inverted ?? false
  const image = overrides && 'image' in overrides ? (overrides.image ?? null) : (stored?.image ?? null)
  const resolvedColor =
    overrides?.color !== undefined && overrides.color !== null
      ? overrides.color
      : (profileColors[key] ?? resolveProfileColor(key, profileColors))
  const mask = portalAgentSwatch(resolvedColor)

  return { image, index, inverted, mask }
}
