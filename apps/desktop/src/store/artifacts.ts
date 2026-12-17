import { atom } from 'nanostores'

import { getApiRequestConnection, getApiRequestProfile } from '@/api/client'
import { artifactContentHash, type ArtifactDetection, type ArtifactKind, artifactSlug } from '@/lib/artifact-detect'

import { closeArtifactPreviewTabs, openPreview, type PreviewTarget } from './preview'
import { $activeSessionId } from './session'
import { $focusedStoredSessionId } from './session-focus'

/**
 * ARTIFACT REGISTRY — substantial generated content (HTML pages, large SVGs,
 * long code) produced in the transcript, promoted out of the message flow into
 * versioned content the right rail can preview. The registry is authoritative
 * for artifact content; a rail tab only ever holds a reference to it, so a new
 * version shows up in an already-open tab.
 *
 * Identity: one artifact = one (session, slug) pair, where the slug derives
 * from kind + language + title. When the model regenerates "the dashboard"
 * three times in a session, that is ONE artifact with three versions, exactly
 * like a document the user keeps refining — not three cards.
 *
 * Memory-only: the transcript is the durable copy. Cards re-register as they
 * render, so a reload rebuilds the registry (and its version history) for free
 * instead of parking megabytes of generated HTML in localStorage.
 */

export interface ArtifactVersion {
  content: string
  createdAt: number
  hash: string
}

export interface ArtifactRecord {
  createdAt: number
  id: string
  kind: ArtifactKind
  language: string
  sessionId: string
  slug: string
  /** Gateway + profile the transcript was rendered from ({@link activeArtifactSource}). */
  source: string
  title: string
  updatedAt: number
  /** Oldest → newest. The last entry is the current version. */
  versions: ArtifactVersion[]
}

export type ArtifactRegistry = Record<string, ArtifactRecord[]>

const DEFAULT_ARTIFACT_SOURCE = 'local/default'

/**
 * The (gateway, profile) the app is talking to right now. Picking another
 * gateway or profile is a live activation with no registry wipe, and each
 * backend mints its own session ids, so the same id can name two different
 * chats. Records carry the source they were rendered under and ids embed it
 * (the primary's default profile keeps the bare `<session>:<slug>` form), so
 * versions, notes and open tabs from one source never land on another's chat.
 */
export function artifactSourceKey(connectionId: null | string | undefined, profile: null | string | undefined): string {
  return `${encodeURIComponent(connectionId?.trim() || 'local')}/${encodeURIComponent(profile?.trim() || 'default')}`
}

export const activeArtifactSource = (): string => artifactSourceKey(getApiRequestConnection(), getApiRequestProfile())

/** True when `record` was rendered under `source` (default: the one active now). */
export const isActiveSourceArtifact = (
  record: Pick<ArtifactRecord, 'source'>,
  source: string = activeArtifactSource()
): boolean => (record.source || DEFAULT_ARTIFACT_SOURCE) === source

export const $artifactRegistry = atom<ArtifactRegistry>({})

/** Per-artifact selected version index; absent = newest. */
export const $artifactVersionSelection = atom<Record<string, number>>({})

const MAX_ARTIFACTS_PER_SESSION = 24
const MAX_VERSIONS_PER_ARTIFACT = 20
const MAX_SESSIONS = 40

/**
 * Global retained-content budget in UTF-16 code units (the representation
 * actually held by JS strings). Count caps alone still admit up to
 * 40×24×20 = 19,200 unbounded content strings; this bounds the duplicate
 * history the registry pins in memory (#108172). Content is never truncated:
 * the transcript stays the durable copy, evicted cards re-register on render,
 * and the single newest record is always retained even when oversized.
 */
const MAX_REGISTRY_CONTENT_UNITS = 4 * 1024 * 1024

function recordContentUnits(record: ArtifactRecord): number {
  let total = 0

  for (const version of record.versions) {
    total += version.content.length
  }

  return total
}

function registryContentUnits(records: readonly ArtifactRecord[]): number {
  let total = 0

  for (const record of records) {
    total += recordContentUnits(record)
  }

  return total
}

function pruneRegistry(registry: ArtifactRegistry): ArtifactRegistry {
  const entries = Object.entries(registry)
    .map(([sessionId, records]) => {
      const trimmed = [...records]
        .sort((a, b) => b.updatedAt - a.updatedAt)
        .slice(0, MAX_ARTIFACTS_PER_SESSION)
        .sort((a, b) => a.createdAt - b.createdAt)

      return [sessionId, trimmed] as const
    })
    .filter(([, records]) => records.length > 0)
    .sort(([, a], [, b]) => {
      const latest = (records: readonly ArtifactRecord[]) => Math.max(...records.map(record => record.updatedAt))

      return latest(b) - latest(a)
    })
    .slice(0, MAX_SESSIONS)

  return Object.fromEntries(enforceContentBudget(entries))
}

/**
 * Enforce {@link MAX_REGISTRY_CONTENT_UNITS} after the count caps.
 *
 * 1. Evict the globally-oldest HISTORICAL versions first — every record's
 *    latest version survives this pass.
 * 2. If the latest-only records still exceed the budget, evict the oldest
 *    whole records; the registry's single newest record is always retained,
 *    even when it alone is over budget. Content is never truncated or
 *    rewritten — eviction removes whole version entries / whole records only.
 * 3. Explicit version selections ($artifactVersionSelection pins by array
 *    index) follow their hash: a selected surviving version keeps pointing at
 *    the same content after index shifts, and a selection whose version was
 *    evicted snaps back to newest.
 */
function enforceContentBudget(entries: readonly (readonly [string, ArtifactRecord[]])[]): [string, ArtifactRecord[]][] {
  // Capture each explicitly selected version's hash BEFORE pruning: after the
  // array shifts, the selection index no longer names the version the user
  // pinned, so the hash is the only stable handle.
  const selection = $artifactVersionSelection.get()
  const selectedHashes = new Map<string, string>()

  for (const [artifactId, index] of Object.entries(selection)) {
    const hash = findArtifact(Object.fromEntries(entries), artifactId)?.versions[index]?.hash

    if (hash) {
      selectedHashes.set(artifactId, hash)
    }
  }

  const working: [string, ArtifactRecord[]][] = entries.map(([sessionId, records]) => [
    sessionId,
    records.map(record => ({ ...record, versions: [...record.versions] }))
  ])

  if (registryContentUnits(working.flatMap(([, records]) => records)) <= MAX_REGISTRY_CONTENT_UNITS) {
    return working
  }

  // Pass 1: drop globally-oldest historical versions until the registry fits.
  const historical = working
    .flatMap(([, records]) => records)
    .flatMap(record => record.versions.slice(0, -1).map(version => ({ record, version })))
    .sort((left, right) => left.version.createdAt - right.version.createdAt)

  for (const { record, version } of historical) {
    if (registryContentUnits(working.flatMap(([, records]) => records)) <= MAX_REGISTRY_CONTENT_UNITS) {
      break
    }

    record.versions = record.versions.filter(candidate => candidate !== version)
  }

  // Pass 2: latest-only records still over budget — evict the oldest whole
  // records until the registry fits. The registry's newest record is never
  // evicted, even when it alone is oversized.
  const byAge = working
    .flatMap(([sessionId, records]) => records.map(record => ({ record, sessionId })))
    .sort((left, right) => left.record.updatedAt - right.record.updatedAt)

  for (const { record, sessionId } of byAge) {
    if (registryContentUnits(working.flatMap(([, records]) => records)) <= MAX_REGISTRY_CONTENT_UNITS) {
      break
    }

    const retained = working.flatMap(([, records]) => records)

    if (retained.length <= 1) {
      break
    }

    const sessionEntry = working.find(([id]) => id === sessionId)

    if (sessionEntry) {
      sessionEntry[1] = sessionEntry[1].filter(candidate => candidate !== record)
    }
  }

  reconcileVersionSelection(working, selectedHashes)

  return working.filter(([, records]) => records.length > 0)
}

/**
 * Re-point explicit version selections after pruning shifted version arrays.
 * The hash of each selected version is captured against the pruned records:
 * a selected surviving version keeps pointing at the same content (whatever
 * its new index), and a selection whose version was evicted snaps back to
 * newest (absent = newest).
 */
function reconcileVersionSelection(
  entries: readonly (readonly [string, ArtifactRecord[]])[],
  selectedHashes: ReadonlyMap<string, string>
): void {
  const selection = $artifactVersionSelection.get()
  const prunedById = new Map<string, ArtifactRecord>()

  for (const [, records] of entries) {
    for (const record of records) {
      prunedById.set(record.id, record)
    }
  }

  let updated: Record<string, number> | null = null

  for (const [artifactId, selectedHash] of selectedHashes) {
    const record = prunedById.get(artifactId)
    const next: Record<string, number> = updated ?? { ...selection }
    const newIndex = record?.versions.findIndex(version => version.hash === selectedHash) ?? -1

    if (newIndex < 0 || newIndex === record!.versions.length - 1) {
      // Selected version was evicted (or the record went away, or pruning
      // left it as the newest): absent = newest.
      delete next[artifactId]
      updated = next

      continue
    }

    if (newIndex !== selection[artifactId]) {
      next[artifactId] = newIndex
      updated = next
    }
  }

  if (updated) {
    $artifactVersionSelection.set(updated)
  }
}

/** Lookup against a registry value, for components that already subscribe to
 *  the atom and need the record to change identity when it does. */
export function findArtifact(registry: ArtifactRegistry, artifactId: string): ArtifactRecord | null {
  for (const records of Object.values(registry)) {
    const found = records.find(record => record.id === artifactId)

    if (found) {
      return found
    }
  }

  return null
}

export function getArtifact(artifactId: string): ArtifactRecord | null {
  return findArtifact($artifactRegistry.get(), artifactId)
}

export function artifactsForSession(sessionId: string | null | undefined): ArtifactRecord[] {
  const id = sessionId?.trim()

  if (!id) {
    return []
  }

  return ($artifactRegistry.get()[id] ?? []).filter(record => isActiveSourceArtifact(record))
}

interface UpsertResult {
  artifactId: string
  record: ArtifactRecord
  /** True when this call appended a NEW version (vs. deduped/no-op). */
  versionAdded: boolean
}

/**
 * Register (or version) an artifact for a session. Same slug + same content
 * hash is a no-op (streaming remounts and transcript re-renders call this
 * repeatedly); same slug + new content appends a version.
 */
export function upsertArtifact(
  sessionId: string | null | undefined,
  detection: ArtifactDetection,
  content: string
): UpsertResult | null {
  const id = sessionId?.trim()
  const trimmed = content.trim()

  if (!id || !trimmed) {
    return null
  }

  const slug = artifactSlug(detection)
  const hash = artifactContentHash(trimmed)
  const source = activeArtifactSource()
  const registry = $artifactRegistry.get()
  const bucket = registry[id] ?? []
  // A bucket holds one source's chat: another gateway/profile rendering the
  // same session id replaces it instead of versioning onto it. The transcript
  // stays the durable copy, so the evicted source re-registers when shown again.
  const records = bucket.filter(record => isActiveSourceArtifact(record, source))

  if (records.length !== bucket.length) {
    dropVersionSelections(bucket.filter(record => !records.includes(record)).map(record => record.id))
  }

  const existing = records.find(record => record.slug === slug)
  const now = Date.now()

  if (existing) {
    const known = existing.versions.some(version => version.hash === hash)

    if (known) {
      return { artifactId: existing.id, record: existing, versionAdded: false }
    }

    const versions = [...existing.versions, { content: trimmed, createdAt: now, hash }].slice(
      -MAX_VERSIONS_PER_ARTIFACT
    )

    const next: ArtifactRecord = {
      ...existing,
      // A regenerated artifact may carry a sharper title (html <title> arrives
      // late in the stream); prefer the newest non-generic one.
      title: detection.title || existing.title,
      updatedAt: now,
      versions
    }

    $artifactRegistry.set(
      pruneRegistry({
        ...registry,
        [id]: records.map(record => (record.id === existing.id ? next : record))
      })
    )

    return { artifactId: existing.id, record: next, versionAdded: true }
  }

  const record: ArtifactRecord = {
    createdAt: now,
    id: source === DEFAULT_ARTIFACT_SOURCE ? `${id}:${slug}` : `${id}:${slug}@${source}`,
    kind: detection.kind,
    language: detection.language,
    sessionId: id,
    slug,
    source,
    title: detection.title,
    updatedAt: now,
    versions: [{ content: trimmed, createdAt: now, hash }]
  }

  $artifactRegistry.set(pruneRegistry({ ...registry, [id]: [...records, record] }))

  return { artifactId: record.id, record, versionAdded: true }
}

/** A rail tab for an artifact references the registry by id rather than
 *  carrying content, so an open tab follows the artifact as it gains versions. */
export function artifactPreviewTarget(record: ArtifactRecord): PreviewTarget {
  return { kind: 'artifact', label: record.title, source: record.id, url: record.id }
}

/** Open an artifact in the right rail at `versionIndex` (default: newest).
 *  User-initiated only (card click) — never called from streaming, per the
 *  no-hijack rule. */
export function openArtifact(artifactId: string, versionIndex?: number) {
  const record = getArtifact(artifactId)

  if (!record) {
    return
  }

  selectArtifactVersion(artifactId, versionIndex ?? record.versions.length - 1)

  // The artifact belongs to the chat that generated it: clicking its card in a
  // split tile must file the preview under THAT tile's session, not whichever
  // chat happens to hold focus. Before the chat's first stored id binds the
  // registry is keyed by the live runtime id instead — that artifact is a
  // pending-runtime tab, so it opens ownerless and adopts the stored id when
  // it arrives (passing the runtime id as a stored owner would strand it).
  const liveRuntime = record.sessionId === $activeSessionId.get() && !$focusedStoredSessionId.get()

  openPreview(artifactPreviewTarget(record), liveRuntime ? null : record.sessionId)
}

export function selectArtifactVersion(artifactId: string, versionIndex: number) {
  const record = getArtifact(artifactId)

  if (!record) {
    return
  }

  const clamped = Math.max(0, Math.min(record.versions.length - 1, versionIndex))
  const selection = $artifactVersionSelection.get()

  if (clamped === record.versions.length - 1) {
    if (artifactId in selection) {
      const { [artifactId]: _dropped, ...rest } = selection
      $artifactVersionSelection.set(rest)
    }

    return
  }

  $artifactVersionSelection.set({ ...selection, [artifactId]: clamped })
}

function dropVersionSelections(artifactIds: readonly string[]) {
  const selection = $artifactVersionSelection.get()
  const next = { ...selection }

  for (const artifactId of artifactIds) {
    delete next[artifactId]
  }

  if (Object.keys(next).length !== Object.keys(selection).length) {
    $artifactVersionSelection.set(next)
  }
}

export function clearArtifactRegistry() {
  $artifactRegistry.set({})
  $artifactVersionSelection.set({})
  closeArtifactPreviewTabs()
}
