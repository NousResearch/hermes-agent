import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { normalize } from '@/lib/text'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $focusedMachineInDoubt, $focusedMachineOutOfReach } from '@/store/focused-agent'
import { activeGateway, activeGatewayConnectionId, activeGatewayProfileKey } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import {
  $petInfo,
  hasPetSpriteForMeta,
  mergePetInfoMeta,
  type PetInfo,
  type PetInfoMeta,
  petProfile,
  setPetInfo
} from '@/store/pet'

/**
 * Feature store for the petdex gallery picker (Cmd+K "Pets…" + Settings).
 *
 * Why this exists: `pet.gallery` does a *network* manifest fetch on the gateway,
 * so re-pulling it after every adopt/toggle made the picker feel laggy and made
 * two components (palette + settings) each carry their own copy of the same
 * fetch / thumb-cache / optimistic-mutation logic. This store centralizes it:
 *
 *  - The gallery is fetched once and cached; reopening the picker is instant.
 *  - Mutations (adopt / enable / remove) patch local state and only re-pull the
 *    cheap, local `pet.info` — never the network manifest again.
 *  - Thumbnails are deduped in a process-global cache (the backend disk-caches
 *    too, so a slug is fetched at most once per session).
 *
 * Consumers just `useStore($petGallery)` and call the actions; no component
 * owns gallery state anymore.
 */

export interface GalleryPet {
  slug: string
  displayName: string
  installed: boolean
  spritesheetUrl?: string
  /** petdex's hand-picked set — used only to rank "popular" pets first. */
  curated?: boolean
  /** Hatched locally by the user (createdBy=generator) — badged + ranked first. */
  generated?: boolean
  /** Imported pets have no remote source to reinstall after deletion. */
  imported?: boolean
}

export interface PetGallery {
  enabled: boolean
  active: string
  pets: GalleryPet[]
  catalogComplete?: boolean
}

export type PetGalleryStatus = 'idle' | 'loading' | 'ready' | 'stale' | 'error'

/** The recovering `requestGateway` from `useGatewayRequest` — passed in so the
 *  store reuses the hook's reconnect/reauth handling instead of duplicating it. */
export type GatewayRequest = <T>(
  method: string,
  params?: Record<string, unknown>,
  timeoutMs?: number,
  signal?: AbortSignal
) => Promise<T>

/** Profile-scoped pet RPC. Pets are per-profile, so every call carries the shown
 *  pet's profile (the gateway no-ops it for the launch profile). One chokepoint so
 *  no call site can forget it. An operation that awaits or defers passes the
 *  profile it started for: the shown pet follows the focused chat, so a later
 *  `petProfile()` can name another agent. */
const petRpc = <T>(
  request: GatewayRequest,
  method: string,
  params: Record<string, unknown> = {},
  profile: string = petProfile()
): Promise<T> => request<T>(method, { ...params, profile })

/** Whether `profile`'s pet is still the one on screen (a reply for another agent must not paint it). */
const stillShown = (profile: string): boolean => petProfile() === profile

/** A JSON-RPC "method not found" — the backend predates the pet RPCs. */
export const $petGallery = atom<PetGallery | null>(null)
export const $petGalleryStatus = atom<PetGalleryStatus>('idle')
export const $petGalleryError = atom<string | null>(null)

// Which action is in flight, so rows/buttons can show a spinner. A slug for a
// per-pet mutation; the `TOGGLE_*` sentinels for the on/off switch.
export const TOGGLE_ON = '\u0000on'
export const TOGGLE_OFF = '\u0000off'
export const $petBusy = atom<string | null>(null)

// Process-global caches (survive component unmount → instant reopen).
const thumbCache = new Map<string, Promise<string | null>>()
let galleryLoad: Promise<void> | null = null
let importRevision = 0
let catalogMerged = false

/**
 * Drop the cached gallery, thumbnails, and in-flight load so the next open
 * refetches against the now-active profile's backend. Called on a profile switch
 * (pets are per-profile) — the floating pet's own `pet.info` poll repaints the
 * new profile's mascot, and the picker reloads its gallery on next mount.
 */
export function resetPetGallery(): void {
  importRevision++
  galleryLoad = null
  thumbCache.clear()
  catalogMerged = false
  $petGallery.set(null)
  $petGalleryStatus.set('idle')
  $petGalleryError.set(null)
  $petBusy.set(null)
}

export function loadPetThumb(request: GatewayRequest, slug: string, url?: string): Promise<string | null> {
  let pending = thumbCache.get(slug)

  if (!pending) {
    pending = petRpc<{ ok: boolean; dataUri?: string }>(request, 'pet.thumb', { slug, url: url ?? '' })
      .then(result => (result?.ok && result.dataUri ? result.dataUri : null))
      .catch(() => null)
    thumbCache.set(slug, pending)
  }

  return pending
}

/**
 * Fetch the gallery once and cache a complete catalog. Pass `{ force: true }`
 * to refresh; concurrent callers share both phases of an in-flight load.
 */
export function loadPetGallery(request: GatewayRequest, options: { force?: boolean } = {}): Promise<void> {
  if (!options.force && $petGallery.get() && $petGalleryStatus.get() === 'ready' && catalogMerged) {
    // Reopened: what refused the last change may no longer hold.
    $petGalleryError.set(null)

    return Promise.resolve()
  }

  if (galleryLoad) {
    return galleryLoad
  }

  const owner = petProfile()
  const revision = importRevision

  const load = (async () => {
    if (!$petGallery.get()) {
      $petGalleryStatus.set('loading')
    }

    try {
      // Show local pets immediately without replacing an already complete catalog.
      const [local] = await Promise.all([
        petRpc<PetGallery>(request, 'pet.gallery', { localOnly: true }, owner),
        syncInfo(request, owner)
      ])

      if (!stillShown(owner) || revision !== importRevision || !local) {
        return
      }

      if (!catalogMerged) {
        $petGallery.set(local)
      }
      $petGalleryStatus.set('ready')
      $petGalleryError.set(null)
    } catch (e) {
      if (!stillShown(owner) || revision !== importRevision) {
        return
      }
      if (isMissingRpcMethod(e)) {
        $petGalleryStatus.set('stale')
      } else if (!$petGallery.get()) {
        $petGalleryStatus.set('error')
        $petGalleryError.set(e instanceof Error ? e.message : 'Could not reach the petdex gallery.')
      }
      return
    }

    try {
      const full = await petRpc<PetGallery>(request, 'pet.gallery', {}, owner)

      if (full && stillShown(owner) && revision === importRevision) {
        // Older gateways do not report completeness; retain their existing behavior.
        const complete = full.catalogComplete !== false
        if (complete || !catalogMerged) {
          catalogMerged = complete
          $petGallery.set(full)
          $petGalleryStatus.set('ready')
        }
      }
    } catch {
      // Keep local pets visible; the next open retries the catalog.
    }
  })()

  galleryLoad = load
  void load.finally(() => {
    if (galleryLoad === load) {
      galleryLoad = null
    }
  })
  return load
}

// Push the live mascot state (cheap, local config read) without re-pulling the
// network gallery — the floating pet repaints, the picker keeps its cache.
async function syncInfo(request: GatewayRequest, owner: string = petProfile()): Promise<void> {
  try {
    let meta: PetInfoMeta | null = null

    try {
      meta = await petRpc<PetInfoMeta>(request, 'pet.info.meta', {}, owner)
    } catch (e) {
      if (!isMissingRpcMethod(e)) {
        throw e
      }

      const info = await petRpc<PetInfo>(request, 'pet.info', {}, owner)

      if (info && stillShown(owner)) {
        setPetInfo(info)
      }

      return
    }

    if (!meta || !stillShown(owner)) {
      return
    }

    if (!meta.enabled) {
      setPetInfo({ enabled: false })

      return
    }

    const current = $petInfo.get()

    if (hasPetSpriteForMeta(current, meta)) {
      const merged = mergePetInfoMeta(current, meta)

      if (merged !== current) {
        setPetInfo(merged)
      }

      return
    }

    const info = await petRpc<PetInfo>(request, 'pet.info', {}, owner)

    if (info && stillShown(owner)) {
      setPetInfo(info)
    }
  } catch {
    // The mutation already succeeded; a stale mascot self-heals on its poll.
  }
}

/**
 * Reflect a just-adopted *local* pet without any network: optimistically mark it
 * active/installed in the cached gallery and repaint the live mascot via the
 * local `pet.info`. Adopting a generated pet is a disk+config op — it must never
 * wait on `pet.gallery`'s remote petdex manifest fetch.
 */
export async function applyAdoptedPet(request: GatewayRequest, slug: string, displayName: string): Promise<void> {
  patchGallery(gallery => ({
    ...gallery,
    enabled: true,
    active: slug,
    pets: gallery.pets.some(p => p.slug === slug)
      ? gallery.pets.map(p => (p.slug === slug ? { ...p, installed: true, displayName } : p))
      : [...gallery.pets, { slug, displayName, installed: true, spritesheetUrl: '' }]
  }))
  await syncInfo(request)
}

/**
 * Filter (drop the internal `clawd*` pets + apply a search query) and rank the
 * gallery for a picker. Ranking has no popularity data, so it leans on the
 * signals we do have: active pet first, then installed, then curated. Shared by
 * the Cmd-K palette and the Settings grid so the two can't drift — each caller
 * applies its own cap and reads `.length` for the total.
 */
export function rankedGalleryPets(gallery: PetGallery | null, query = ''): GalleryPet[] {
  if (!gallery) {
    return []
  }

  const needle = normalize(query)

  // User-generated pets first, then the active pet, then installed, then curated.
  // Guard every term with a boolean — local-only pets omit curated/generated, and
  // `Number(undefined)` is NaN, which poisons the sort (it would sink those pets
  // below the render cap and hide them entirely).
  const rank = (p: GalleryPet) =>
    (p.generated ? 8 : 0) +
    (gallery.enabled && p.slug === gallery.active ? 4 : 0) +
    (p.installed ? 2 : 0) +
    (p.curated ? 1 : 0)

  return gallery.pets
    .filter(
      p =>
        !/^clawd(-|$)/i.test(p.slug) &&
        (!needle || p.slug.toLowerCase().includes(needle) || p.displayName.toLowerCase().includes(needle))
    )
    .sort((a, b) => rank(b) - rank(a))
}

function patchGallery(fn: (gallery: PetGallery) => PetGallery): void {
  const current = $petGallery.get()

  if (current) {
    $petGallery.set(fn(current))
  }
}

/** Why no pet may be changed now, or null. Pet RPCs go out on the window's own connection, so with a chat of
 *  another machine in front a write would change the window agent's pet behind the user's back. */
export function petChangeRefusal(): null | string {
  const machine = $focusedMachineOutOfReach.get()

  if (machine) {
    return translateNow('commandCenter.pets.otherConnection', machineLabel(machine))
  }

  return $focusedMachineInDoubt.get() ? translateNow('commandCenter.pets.unclearConnection') : null
}

export const machineLabel = (machine: string): string =>
  $connectionsRegistry.get()?.connections.find(row => row.id === machine)?.label || machine

function refuseForeignOwner(): boolean {
  const refusal = petChangeRefusal()

  if (refusal) {
    $petGalleryError.set(refusal)
  }

  return refusal !== null
}

/** Shared mutation wrapper: spin, fire, patch on success, surface failures. */
async function mutate(
  busyKey: string,
  fallback: string,
  request: GatewayRequest,
  run: () => Promise<void>
): Promise<boolean> {
  if (refuseForeignOwner()) {
    return false
  }

  $petBusy.set(busyKey)
  $petGalleryError.set(null)

  try {
    await run()
    await syncInfo(request)

    return true
  } catch (e) {
    if (isMissingRpcMethod(e)) {
      $petGalleryStatus.set('stale')
    } else {
      $petGalleryError.set(e instanceof Error ? e.message : fallback)
    }

    return false
  } finally {
    $petBusy.set(null)
  }
}

const MAX_PET_FILE_BYTES = 100 * 1024 * 1024
let importSequence = 0

export function capturePetImportRoute() {
  const owner = petProfile()
  const gateway = activeGateway()
  const connection = activeGatewayConnectionId()
  const profile = activeGatewayProfileKey()

  return {
    owner,
    isCurrent: () => stillShown(owner) && gateway === activeGateway() && connection === activeGatewayConnectionId() && profile === activeGatewayProfileKey()
  }
}

/** Copy a chosen file to the owning gateway profile and select it. */
export async function importPet(request: GatewayRequest, file: File, fallback: string, contextChanged: string, route: ReturnType<typeof capturePetImportRoute>): Promise<boolean> {
  const { owner, isCurrent: ownsRoute } = route
  const busyKey = `\u0000import${++importSequence}`

  try {
    if (!ownsRoute()) {
      throw new Error(contextChanged)
    }

    $petBusy.set(busyKey)
    $petGalleryError.set(null)
    if (!file.size || file.size > MAX_PET_FILE_BYTES) {
      throw new Error(fallback)
    }

    const data = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader()
      reader.onerror = () => reject(reader.error ?? new Error(fallback))
      reader.onload = () => {
        if (typeof reader.result !== 'string' || !reader.result.includes(',')) {
          reject(new Error(fallback))
        } else {
          resolve(reader.result.slice(reader.result.indexOf(',') + 1))
        }
      }
      reader.readAsDataURL(file)
    })

    if (!ownsRoute()) {
      throw new Error(contextChanged)
    }

    const result = await petRpc<{ ok: boolean; slug: string; displayName: string }>(request, 'pet.import', {
      filename: file.name,
      dataBase64: data
    }, owner)

    if (!result?.ok || !result.slug) {
      throw new Error(fallback)
    }

    if (ownsRoute()) {
      importRevision++
      const gallery = $petGallery.get() ?? { enabled: false, active: '', pets: [] }
      $petGallery.set({
        ...gallery,
        enabled: true,
        active: result.slug,
        pets: [...gallery.pets.filter(pet => pet.slug !== result.slug), {
          slug: result.slug, displayName: result.displayName, installed: true, imported: true, spritesheetUrl: ''
        }]
      })
      $petGalleryStatus.set('ready')
      if (!catalogMerged) {
        galleryLoad = null
        void loadPetGallery(request)
      }
      await syncInfo(request, owner)
    }

    return ownsRoute()
  } catch (error) {
    if (ownsRoute()) {
      $petGalleryError.set(error instanceof Error ? error.message : fallback)
    } else {
      notifyError(error, fallback)
    }

    return false
  } finally {
    if ($petBusy.get() === busyKey) {
      $petBusy.set(null)
    }
  }
}

/** Install (if needed) + activate a pet. Optimistically marks it active. */
export function adoptPet(request: GatewayRequest, slug: string, fallback: string): Promise<boolean> {
  return mutate(slug, fallback, request, async () => {
    await petRpc(request, 'pet.select', { slug })
    patchGallery(g => ({
      ...g,
      enabled: true,
      active: slug,
      pets: g.pets.map(p => (p.slug === slug ? { ...p, installed: true } : p))
    }))
  })
}

/**
 * Turn the floating mascot on/off. On enable, activates the current pet (or the
 * first installed one). Returns false without firing if there's nothing to show.
 */
export function setPetEnabled(
  request: GatewayRequest,
  on: boolean,
  copy: { noneAvailable: string; fallback: string }
): Promise<boolean> {
  const gallery = $petGallery.get()

  if (!on && !(gallery?.enabled ?? false)) {
    return Promise.resolve(true)
  }

  let slug = gallery?.active || ''

  if (on) {
    slug = slug || gallery?.pets.find(p => p.installed)?.slug || ''

    if (!slug) {
      $petGalleryError.set(copy.noneAvailable)

      return Promise.resolve(false)
    }
  }

  return mutate(on ? TOGGLE_ON : TOGGLE_OFF, copy.fallback, request, async () => {
    if (on) {
      await petRpc(request, 'pet.select', { slug })
    } else {
      await petRpc(request, 'pet.disable')
    }

    patchGallery(g => ({ ...g, enabled: on, active: on ? slug : g.active }))
  })
}

// Pet scale bounds — mirror `agent/pet/constants.py` (MIN_SCALE / MAX_SCALE) so
// the slider and the server clamp to the same range.
export const PET_SCALE_MIN = 0.1
export const PET_SCALE_MAX = 3.0
export const PET_SCALE_DEFAULT = 0.33
export const clampPetScale = (n: number) => Math.max(PET_SCALE_MIN, Math.min(PET_SCALE_MAX, n))

// Wheel → scale. Multiplicative so one notch feels the same at any size. Tuned
// for a discrete mouse-wheel notch (deltaY ≈ ±100); trackpad two-finger scroll
// (smaller deltas) just resizes more gently, which is fine.
const WHEEL_SCALE_K = 0.0015

/**
 * Next pet scale for one mouse-wheel step over the pet. Scrolling up (deltaY < 0)
 * grows it, scrolling down shrinks it; the result is clamped to the slider's range.
 */
export function nextScaleFromWheel(current: number | undefined, deltaY: number): number {
  const base = current ?? PET_SCALE_DEFAULT

  return clampPetScale(base * Math.exp(-deltaY * WHEEL_SCALE_K))
}

let scalePersist: ReturnType<typeof setTimeout> | undefined

/**
 * Resize the floating pet. Updates `$petInfo` synchronously so the on-screen pet
 * (and the slider) react on the same frame, then debounce-persists to
 * `display.pet.scale` so a slider drag fires one RPC, not one per pixel. No poll
 * or event needed — the pet already renders from `$petInfo.scale`.
 */
export function setPetScale(request: GatewayRequest, scale: number): void {
  const next = clampPetScale(scale)
  // The resize belongs to the pet on screen NOW; the debounced write must not land on
  // whichever agent's chat is focused 200 ms later.
  const owner = petProfile()

  setPetInfo({ ...$petInfo.get(), scale: next })

  clearTimeout(scalePersist)
  scalePersist = setTimeout(() => {
    petRpc<{ ok: boolean; scale?: number }>(request, 'pet.scale', { scale: next }, owner)
      .then(result => {
        // Reconcile with the server's clamp (cheap; only matters at the bounds).
        if (typeof result?.scale === 'number' && stillShown(owner) && result.scale !== $petInfo.get().scale) {
          setPetInfo({ ...$petInfo.get(), scale: result.scale })
        }
      })
      .catch(() => {
        // Cosmetic — the pet already resized; persistence self-heals next write.
      })
  }, 200)
}

/** Export a pet as a `.zip` (pet.json + spritesheet) and save it via the browser. */
export async function exportPet(request: GatewayRequest, slug: string, fallback: string): Promise<boolean> {
  $petBusy.set(slug)
  $petGalleryError.set(null)

  try {
    const res = await petRpc<{ ok: boolean; filename: string; zipBase64: string }>(request, 'pet.export', { slug })

    if (!res?.ok || !res.zipBase64) {
      throw new Error(fallback)
    }

    const bytes = Uint8Array.from(atob(res.zipBase64), c => c.charCodeAt(0))
    const url = URL.createObjectURL(new Blob([bytes], { type: 'application/zip' }))
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = res.filename || `${slug}.zip`
    anchor.click()
    URL.revokeObjectURL(url)

    return true
  } catch (e) {
    $petGalleryError.set(e instanceof Error ? e.message : fallback)

    return false
  } finally {
    $petBusy.set(null)
  }
}

/**
 * Rename a pet — optimistic. The new name shows instantly (so the dialog can
 * close immediately); the RPC runs in the background and the backend also
 * realigns the slug/dir, so we reconcile the slug + thumb cache when it returns,
 * and roll the name back if it fails.
 */
export function renamePet(request: GatewayRequest, slug: string, name: string, fallback: string): Promise<boolean> {
  const trimmed = name.trim()

  if (!trimmed || refuseForeignOwner()) {
    return Promise.resolve(false)
  }

  const prev = $petGallery.get()?.pets.find(p => p.slug === slug)?.displayName ?? ''

  // Optimistic: paint the new name now (slug reconciles when the RPC returns).
  patchGallery(g => ({
    ...g,
    pets: g.pets.map(p => (p.slug === slug ? { ...p, displayName: trimmed } : p))
  }))
  $petGalleryError.set(null)

  return (async () => {
    try {
      const res = await petRpc<{ ok: boolean; slug: string; displayName: string }>(request, 'pet.rename', {
        slug,
        name: trimmed
      })

      if (!res?.ok) {
        throw new Error(fallback)
      }

      const newSlug = res.slug || slug

      if (newSlug !== slug) {
        thumbCache.delete(slug)
        patchGallery(g => ({
          ...g,
          active: g.active === slug ? newSlug : g.active,
          pets: g.pets
            .filter(p => p.slug !== newSlug || p.slug === slug)
            .map(p => (p.slug === slug ? { ...p, slug: newSlug, displayName: res.displayName || trimmed } : p))
        }))
      }

      return true
    } catch (e) {
      // Roll the optimistic name back so the list reflects on-disk truth.
      patchGallery(g => ({
        ...g,
        pets: g.pets.map(p => (p.slug === slug ? { ...p, displayName: prev } : p))
      }))
      $petGalleryError.set(e instanceof Error ? e.message : fallback)

      return false
    }
  })()
}

/** Uninstall a pet; turns the mascot off if it was the active one. */
export function removePet(request: GatewayRequest, slug: string, fallback: string): Promise<boolean> {
  return mutate(slug, fallback, request, async () => {
    await petRpc(request, 'pet.remove', { slug })
    // Evict the by-slug thumb cache so a reused slug doesn't render this pet's
    // stale thumbnail (the backend drops its disk thumb in parallel).
    thumbCache.delete(slug)
    patchGallery(g => ({
      ...g,
      enabled: g.active === slug ? false : g.enabled,
      active: g.active === slug ? '' : g.active,
      // Petdex pets can be reinstalled from the manifest, so we just mark them
      // uninstalled. Generated / local-only pets have no remote source — once
      // deleted they're gone, so drop them from the list entirely.
      pets: g.pets.flatMap(p => {
        if (p.slug !== slug) {
          return [p]
        }

        return p.generated || p.imported || !p.spritesheetUrl ? [] : [{ ...p, installed: false }]
      })
    }))
  })
}
