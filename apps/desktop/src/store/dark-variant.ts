/**
 * Dark-mode contrast variant preference (`default` | `dimmed` | `high-contrast`) for Precision Studio.
 *
 * Stored per profile with a global fallback (listed in `SHARED_KEYS` so Desktop and Webapp stay
 * in sync). When unset and the OS reports `(prefers-contrast: more)`, automatically resolves to
 * `high-contrast`.
 */

import { atom } from 'nanostores'

import { persistString, persistStringRecord, storedString, storedStringRecord } from '@/lib/storage'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { DARK_VARIANTS, type DarkVariant } from '@/themes/precision-studio'

export const DARK_VARIANT_KEY = 'hermes.desktop.darkVariant.v1'
export const PROFILE_DARK_VARIANTS_KEY = 'hermes.desktop.profileDarkVariants.v1'

export const DARK_VARIANT_STORAGE_KEYS: ReadonlySet<string> = new Set([DARK_VARIANT_KEY, PROFILE_DARK_VARIANTS_KEY])

export const $darkVariantVersion = atom<number>(0)

export function notifyDarkVariantStorageChange(): void {
  $darkVariantVersion.set($darkVariantVersion.get() + 1)
}

export function isDarkVariant(value: string | null | undefined): value is DarkVariant {
  return typeof value === 'string' && (DARK_VARIANTS as readonly string[]).includes(value)
}

/** Explicit stored pick (`null` when the user has not explicitly chosen a variant). */
export function storedDarkVariant(profile = $activeGatewayProfile.get()): DarkVariant | null {
  const key = normalizeProfileKey(profile)
  const raw = storedStringRecord(PROFILE_DARK_VARIANTS_KEY)[key] ?? storedString(DARK_VARIANT_KEY)

  return isDarkVariant(raw) ? raw : null
}

/** Effective variant: explicit pick wins, otherwise OS `prefers-contrast: more` promotes to `high-contrast`. */
export function resolveEffectiveDarkVariant(explicit: DarkVariant | null, prefersMoreContrast: boolean): DarkVariant {
  if (explicit) {
    return explicit
  }

  return prefersMoreContrast ? 'high-contrast' : 'default'
}

export function activeDarkVariant(prefersMoreContrast = false, profile = $activeGatewayProfile.get()): DarkVariant {
  return resolveEffectiveDarkVariant(storedDarkVariant(profile), prefersMoreContrast)
}

export function persistDarkVariant(variant: DarkVariant | null, profile = $activeGatewayProfile.get()): void {
  const key = normalizeProfileKey(profile)
  const serialized = variant === null || variant === 'default' ? null : variant

  if (key === 'default') {
    persistString(DARK_VARIANT_KEY, serialized)
  } else {
    const record = { ...storedStringRecord(PROFILE_DARK_VARIANTS_KEY) }

    if (serialized === null) {
      delete record[key]
      persistString(DARK_VARIANT_KEY, null)
    } else {
      record[key] = serialized
      persistString(DARK_VARIANT_KEY, serialized)
    }

    persistStringRecord(PROFILE_DARK_VARIANTS_KEY, record)
  }

  $darkVariantVersion.set($darkVariantVersion.get() + 1)
}
