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

export const briefingSeriesKey = (profile: string, series: string) => `${profile}\u0000${series}`

/**
 * Group report editions into series and pick each series' current edition.
 *
 * Membership and order come only from what the producer declared (`report.series`,
 * `report.supersedes`): a file without a declaration never joins a series, however new it is, and a
 * run that declared failure never becomes current. The current edition is the good edition no other
 * good edition supersedes; creation time only breaks a tie between two such heads.
 */
export function resolveBriefingSeries(records: readonly ArtifactRecord[]): BriefingSeries[] {
  const groups = new Map<string, ArtifactRecord[]>()

  for (const record of records) {
    if (!record.report || record.report.failed || record.origin === 'uploaded') {
      continue
    }

    const key = briefingSeriesKey(profileOf(record), record.report.series)
    const editions = groups.get(key) ?? []

    // One edition per file in a series: the newest declaration of that file wins.
    const identity = artifactIdentity(record.value)
    const existing = editions.findIndex(edition => artifactIdentity(edition.value) === identity)

    if (existing === -1) {
      editions.push(record)
    } else if (record.timestamp > editions[existing]!.timestamp) {
      editions[existing] = record
    }

    groups.set(key, editions)
  }

  const out: BriefingSeries[] = []

  for (const [key, editions] of groups) {
    const byIdentity = new Map(editions.map(edition => [artifactIdentity(edition.value), edition]))

    const superseded = new Set(
      editions
        .map(edition => edition.report?.supersedes)
        .filter((path): path is string => Boolean(path))
        .map(artifactIdentity)
        .filter(identity => byIdentity.has(identity))
    )

    const heads = editions
      .filter(edition => !superseded.has(artifactIdentity(edition.value)))
      .sort((left, right) => right.timestamp - left.timestamp)

    // Every edition superseded means a cycle: fall back to the newest rather than hide the series.
    const current = heads[0] ?? [...editions].sort((left, right) => right.timestamp - left.timestamp)[0]!
    out.push({
      key,
      series: current.report!.series,
      profile: profileOf(current),
      current,
      previous: predecessors(current, byIdentity)
    })
  }

  return out.sort((left, right) => right.current.timestamp - left.current.timestamp)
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
    chain.push(edition)
    link = edition.report?.supersedes
  }

  return chain
}

const LAST_OPENED_STORAGE_KEY = 'hermes.desktop.briefings.last-opened.v1'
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
export function briefingLastOpened(profile: string, series: string): { id: string; at: number } | null {
  const entry = readStore()[profile]?.[series]

  return entry && typeof entry.at === 'number' && typeof entry.id === 'string' ? entry : null
}

export function recordBriefingOpened(
  profile: string,
  series: string,
  record: Pick<ArtifactRecord, 'id'>,
  at = Date.now()
) {
  const store = readStore()
  const entries = { ...store[profile], [series]: { id: record.id, at } }

  // Keep the most recently opened series only, so a long-lived profile cannot grow the entry forever.
  const kept = Object.entries(entries)
    .sort(([, left], [, right]) => right.at - left.at)
    .slice(0, MAX_TRACKED_SERIES_PER_PROFILE)

  try {
    window.localStorage.setItem(
      LAST_OPENED_STORAGE_KEY,
      JSON.stringify({ ...store, [profile]: Object.fromEntries(kept) })
    )
  } catch {
    // Storage full or disabled: last-opened is a convenience, never a reason to fail the open.
  }
}
