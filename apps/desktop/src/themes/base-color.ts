/**
 * Base colour preference (surface tint/hue) for Precision Studio.
 *
 * Mirrors how skin, mode, and accent persist:
 * - Stored per profile (`PROFILE_BASE_COLORS_KEY`) with a global fallback (`BASE_COLOR_KEY`),
 *   both listed in `SHARED_KEYS` (`lib/ui-preferences/keys.ts`) so native Desktop and Webapp
 *   stay in sync across the machine.
 * - Live hover/picker previews ride on `$baseColorOverride` without writing to storage until
 *   committed via `persistBaseColor`.
 */

import { atom } from 'nanostores'

import { persistString, persistStringRecord, storedString, storedStringRecord } from '@/lib/storage'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'

import {
  DEFAULT_BASE_COLOR_HEX,
  resolveBaseColorPick,
  type ResolvedBaseColor
} from './precision-studio'

export const BASE_COLOR_KEY = 'hermes.desktop.baseColor.v1'
export const PROFILE_BASE_COLORS_KEY = 'hermes.desktop.profileBaseColors.v1'

export const BASE_COLOR_STORAGE_KEYS: ReadonlySet<string> = new Set([BASE_COLOR_KEY, PROFILE_BASE_COLORS_KEY])

/** Transient live-preview base colour (hover/picker drag). `null` paints the committed pick. */
export const $baseColorOverride = atom<null | string>(null)

export function setBaseColorOverride(value: null | string): void {
  if (value === null) {
    $baseColorOverride.set(null)

    return
  }

  const resolved = resolveBaseColorPick(value)

  $baseColorOverride.set(resolved ? resolved.hex : null)
}

/** Reactive revision bumped whenever the persisted base colour changes (or a peer window writes). */
export const $baseColorVersion = atom<number>(0)

export function notifyBaseColorStorageChange(): void {
  $baseColorVersion.set($baseColorVersion.get() + 1)
}

function readStoredPick(profile: string): null | string {
  const key = normalizeProfileKey(profile)

  return storedStringRecord(PROFILE_BASE_COLORS_KEY)[key] ?? storedString(BASE_COLOR_KEY)
}

/** Resolve the committed base colour for `profile` (defaults to the active gateway profile). */
export function activeBaseColor(profile = $activeGatewayProfile.get()): ResolvedBaseColor {
  const raw = readStoredPick(profile)

  if (!raw) {
    return { id: null, hex: DEFAULT_BASE_COLOR_HEX }
  }

  return resolveBaseColorPick(raw) ?? { id: null, hex: DEFAULT_BASE_COLOR_HEX }
}

/**
 * Persist a base colour pick (`null` / `'default'` / `'slate'` resets to the default slate).
 * Unknown input is ignored. Clears any active live preview.
 */
export function persistBaseColor(value: null | string, profile = $activeGatewayProfile.get()): boolean {
  const resolved = value === null ? { id: null, hex: DEFAULT_BASE_COLOR_HEX } : resolveBaseColorPick(value)

  if (!resolved) {
    return false
  }

  const key = normalizeProfileKey(profile)
  const serialized = resolved.id

  if (key === 'default') {
    persistString(BASE_COLOR_KEY, serialized)
  } else {
    const record = { ...storedStringRecord(PROFILE_BASE_COLORS_KEY) }

    if (serialized === null) {
      delete record[key]
      persistString(BASE_COLOR_KEY, null)
    } else {
      record[key] = serialized
      persistString(BASE_COLOR_KEY, serialized)
    }

    persistStringRecord(PROFILE_BASE_COLORS_KEY, record)
  }

  $baseColorOverride.set(null)
  $baseColorVersion.set($baseColorVersion.get() + 1)

  return true
}
