import { artifactIdentity, type ArtifactRecord } from './artifact-utils'

/** A briefing series: its current edition and the editions it replaced, newest first. */
export interface BriefingSeries {
  key: string
  series: string
  profile: string
  current: ArtifactRecord
  /** Predecessors along the explicit `supersedes` chain, newest first. Failed runs never appear. */
  previous: ArtifactRecord[]
}

const profileOf = (record: Pick<ArtifactRecord, 'profile'>) => record.profile || 'default'

const declaredAt = (record: ArtifactRecord) => record.report?.declaredAt ?? record.timestamp
const newestFirst = (a: ArtifactRecord, b: ArtifactRecord) => declaredAt(b) - declaredAt(a)
const ownerKey = (profile: string, connectionId = '') => JSON.stringify([connectionId, profile])

export const briefingSeriesKey = (profile: string, series: string, connectionId = '') =>
  JSON.stringify([connectionId, profile, series])

/**
 * Group report editions into series and pick each series' current edition.
 *
 * Membership and order come only from what the producer declared (`report.series`,
 * `report.supersedes`): a file without a declaration never joins a series, however new it is, and a
 * run that declared failure never becomes current. The current edition is the good edition no other
 * good edition supersedes; creation time only breaks a tie between two such heads.
 */
export function resolveBriefingSeries(records: readonly ArtifactRecord[]): BriefingSeries[] {
  const groups = new Map<string, Map<string, ArtifactRecord>>()
  for (const record of records) {
    if (!record.report || record.origin === 'uploaded') {
      continue
    }
    const key = briefingSeriesKey(profileOf(record), record.report.series, record.connectionId)
    const editions = groups.get(key) ?? new Map<string, ArtifactRecord>()
    const identity = artifactIdentity(record.value)
    const prior = editions.get(identity)
    // A failed overwrite invalidates the old bytes. Merely mentioning a path isn't a new edition.
    if (
      !prior ||
      declaredAt(record) > declaredAt(prior) ||
      (declaredAt(record) === declaredAt(prior) && record.report.failed)
    ) {
      editions.set(identity, record)
    }
    groups.set(key, editions)
  }

  const out: BriefingSeries[] = []
  for (const [key, byIdentity] of groups) {
    const editions = [...byIdentity.values()].filter(record => !record.report?.failed).sort(newestFirst)
    if (!editions.length) {
      continue
    }
    // Failed editions are links, not candidates. C -> failed B -> A still supersedes A.
    const superseded = new Set<string>()
    for (const edition of editions) {
      let link = edition.report?.supersedes
      while (link) {
        const id = artifactIdentity(link)
        if (superseded.has(id)) {
          break
        }
        superseded.add(id)
        link = byIdentity.get(id)?.report?.supersedes
      }
    }
    const current = editions.find(edition => !superseded.has(artifactIdentity(edition.value))) ?? editions[0]!
    out.push({
      key,
      series: current.report!.series,
      profile: profileOf(current),
      current,
      previous: predecessors(current, byIdentity)
    })
  }

  return out.sort((left, right) => newestFirst(left.current, right.current))
}

function predecessors(current: ArtifactRecord, byIdentity: ReadonlyMap<string, ArtifactRecord>): ArtifactRecord[] {
  const seen = new Set([artifactIdentity(current.value)])
  const chain: ArtifactRecord[] = []
  let link = current.report?.supersedes

  while (link) {
    const identity = artifactIdentity(link)
    const edition = byIdentity.get(identity)

    if (!edition || seen.has(identity)) {
      break
    }

    seen.add(identity)
    if (!edition.report?.failed) {
      chain.push(edition)
    }
    link = edition.report?.supersedes
  }

  return chain
}

const LAST_OPENED_STORAGE_KEY = 'hermes.desktop.briefings.last-opened.v2'
const MAX_TRACKED_SERIES_PER_PROFILE = 100

type LastOpenedStore = Record<string, Record<string, { id: string; at: number }>>

function readStore(): LastOpenedStore {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(LAST_OPENED_STORAGE_KEY) || '{}') as unknown

    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as LastOpenedStore) : {}
  } catch {
    return {}
  }
}

/** When the user last opened an edition of a series. Kept on this device, per profile. */
export function briefingLastOpened(
  profile: string,
  series: string,
  connectionId = ''
): { id: string; at: number } | null {
  const entry = readStore()[ownerKey(profile, connectionId)]?.[series]

  return entry && typeof entry.at === 'number' && typeof entry.id === 'string' ? entry : null
}

export function recordBriefingOpened(
  profile: string,
  series: string,
  record: Pick<ArtifactRecord, 'id' | 'connectionId'>,
  at = Date.now()
) {
  const store = readStore()
  const owner = ownerKey(profile, record.connectionId)
  const entries = { ...store[owner], [series]: { id: record.id, at } }

  // Keep the most recently opened series only, so a long-lived profile cannot grow the entry forever.
  const kept = Object.entries(entries)
    .sort(([, left], [, right]) => right.at - left.at)
    .slice(0, MAX_TRACKED_SERIES_PER_PROFILE)

  try {
    window.localStorage.setItem(
      LAST_OPENED_STORAGE_KEY,
      JSON.stringify({ ...store, [owner]: Object.fromEntries(kept) })
    )
  } catch {
    // Storage full or disabled: last-opened is a convenience, never a reason to fail the open.
  }
}
