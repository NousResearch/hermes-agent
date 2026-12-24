import { atom } from 'nanostores'

import type { DesktopRegistryConnection, HermesConnection } from '@/global'
import { sshTargetKey } from '@/lib/connection-scoped'
import { downscaleDataUrlForPreview, FALLBACK_PLACEHOLDER } from '@/lib/image-resize'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $connection } from '@/store/session'
import { $workspaceChangeTick } from '@/store/workspace-events'

const CACHE_MAX_ENTRIES = 24
const CACHE_MAX_ENTRY_CHARS = 4 * 1024 * 1024
const CACHE_MAX_TOTAL_CHARS = 8 * 1024 * 1024
const AMBIENT_KEY = '__ambient__'

// Image/screenshot-producing tools that can overwrite an existing image file
// without matching `MUTATING_TOOL_RE` in `workspace-events.ts` (avoiding noisy
// file-tree/git rescans while keeping cached directive previews fresh).
const MEDIA_MUTATING_TOOL_RE =
  /image_gen|generate_image|image_edit|screenshot|computer_use|screen_capture|capture_.*screen|take_snapshot|render_|save_|export_|download|crop|resize|draw|plot|chart|canvas/i

export interface CachedDirectiveImage {
  chars: number
  src: string
  zoomSrc: string
}

interface DirectiveImageStore {
  entries: Map<string, CachedDirectiveImage>
  generation: number
  inflight: Map<string, Promise<CachedDirectiveImage | null>>
  totalChars: number
}

// Scoped by `window.hermesDesktop` so each real window shares one bounded cache
// across chat switches while tests that swap the mock bridge stay isolated.
const stores = new WeakMap<object, DirectiveImageStore>()
const seenConnectionTargets = new Map<string, string>()
const seenRegistryTargets = new Map<string, string>()
let cacheGeneration = 0

/** Increments only when a saved connection's endpoint target changes or is
 *  removed, so already-mounted `DirectiveImage` instances re-fetch from the
 *  new host without reloading on profile switches or unrelated file edits. */
export const $directiveImageEndpointGeneration = atom(0)

function connectionTarget(connection: HermesConnection): string {
  if (connection.mode !== 'remote') {
    return 'local'
  }

  const target =
    connection.remoteKind === 'ssh'
      ? connection.remoteIdentity || sshTargetKey(connection) || connection.remoteHost || ''
      : connection.baseUrl || ''

  return `remote\0${connection.remoteKind ?? ''}\0${target}`
}

function registryEntryTarget(entry: DesktopRegistryConnection): string {
  return [
    entry.kind,
    entry.url ?? '',
    entry.host ?? '',
    entry.user ?? '',
    entry.port ?? '',
    entry.remoteProfile ?? '',
    entry.cloudMachineId ?? '',
    entry.installId ?? ''
  ].join('\0')
}

export function invalidateDirectiveImageCache(): void {
  cacheGeneration += 1
}

function invalidateForEndpointChange(): void {
  cacheGeneration += 1
  $directiveImageEndpointGeneration.set($directiveImageEndpointGeneration.get() + 1)
}

/** True when a completed tool may have overwritten an image on disk without
 *  triggering `toolMayMutateFiles`. */
export function toolMayMutateMedia(payload: { name?: unknown; tool?: unknown }): boolean {
  const name = String(payload.name ?? payload.tool ?? '')

  return MEDIA_MUTATING_TOOL_RE.test(name)
}

$workspaceChangeTick.listen(() => {
  invalidateDirectiveImageCache()
})

$connection.listen(connection => {
  if (!connection) {
    return
  }

  const key = connection.connectionId || AMBIENT_KEY
  const next = connectionTarget(connection)
  const previous = seenConnectionTargets.get(key)

  seenConnectionTargets.set(key, next)

  if (previous !== undefined && previous !== next) {
    invalidateForEndpointChange()
  }
})

$connectionsRegistry.listen(registry => {
  if (!registry) {
    seenRegistryTargets.clear()

    return
  }

  let changed = false
  const currentIds = new Set<string>()

  for (const entry of registry.connections) {
    currentIds.add(entry.id)
    const next = registryEntryTarget(entry)
    const previous = seenRegistryTargets.get(entry.id)

    seenRegistryTargets.set(entry.id, next)

    if (previous !== undefined && previous !== next) {
      changed = true
    }
  }

  for (const id of [...seenRegistryTargets.keys()]) {
    if (!currentIds.has(id)) {
      seenRegistryTargets.delete(id)
      changed = true
    }
  }

  if (changed) {
    invalidateForEndpointChange()
  }
})

function storeForBridge(bridge: object | undefined): DirectiveImageStore | null {
  if (!bridge) {
    return null
  }

  let store = stores.get(bridge)

  if (!store) {
    store = { entries: new Map(), generation: cacheGeneration, inflight: new Map(), totalChars: 0 }
    stores.set(bridge, store)
  } else if (store.generation !== cacheGeneration) {
    store.entries.clear()
    store.inflight.clear()
    store.totalChars = 0
    store.generation = cacheGeneration
  }

  return store
}

function setCached(bridge: object | undefined, key: string, entry: CachedDirectiveImage, generation: number): void {
  if (generation !== cacheGeneration || entry.chars > CACHE_MAX_ENTRY_CHARS) {
    return
  }

  const store = storeForBridge(bridge)

  if (!store) {
    return
  }

  const previous = store.entries.get(key)

  if (previous) {
    store.totalChars -= previous.chars
    store.entries.delete(key)
  }

  while (
    store.entries.size >= CACHE_MAX_ENTRIES ||
    (store.entries.size > 0 && store.totalChars + entry.chars > CACHE_MAX_TOTAL_CHARS)
  ) {
    const oldest = store.entries.keys().next().value

    if (oldest === undefined) {
      break
    }

    const removed = store.entries.get(oldest)
    store.entries.delete(oldest)

    if (removed) {
      store.totalChars -= removed.chars
    }
  }

  store.entries.set(key, entry)
  store.totalChars += entry.chars
}

export function getCachedDirectiveImage(bridge: object | undefined, key: string): CachedDirectiveImage | undefined {
  const store = storeForBridge(bridge)

  if (!store) {
    return undefined
  }

  const entry = store.entries.get(key)

  if (entry) {
    store.entries.delete(key)
    store.entries.set(key, entry)
  }

  return entry
}

export function loadDirectiveImage(
  bridge: object | undefined,
  key: string,
  readDataUrl: () => Promise<string | null>
): Promise<CachedDirectiveImage | null> {
  const cached = getCachedDirectiveImage(bridge, key)

  if (cached) {
    return Promise.resolve(cached)
  }

  const generation = cacheGeneration
  const store = storeForBridge(bridge)
  const existing = store?.inflight.get(key)

  if (existing) {
    return existing
  }

  const pending = readDataUrl()
    .then(async url => {
      if (!url) {
        return null
      }

      // Full resolution powers the click-to-zoom lightbox and Save; the inline
      // <img> gets a bounded thumbnail so a turn full of screenshots does not
      // hand Chromium multi-MB paint sources.
      const thumbnail = await downscaleDataUrlForPreview(url)
      const preview = thumbnail && thumbnail !== FALLBACK_PLACEHOLDER ? thumbnail : url
      const entry: CachedDirectiveImage = {
        chars: preview.length + (url === preview ? 0 : url.length),
        src: preview,
        zoomSrc: url
      }
      setCached(bridge, key, entry, generation)

      return entry
    })
    .catch(() => null)
    .finally(() => {
      if (store && store.inflight.get(key) === pending) {
        store.inflight.delete(key)
      }
    })

  store?.inflight.set(key, pending)

  return pending
}
