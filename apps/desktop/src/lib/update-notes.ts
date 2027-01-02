/**
 * "What's in this update" for the updates overlay, read from public GitHub.
 *
 * Stable channel: the release's own notes (Highlights headlines, else bullets
 * across non-skipped sections, else prose paragraphs or blockquotes). Canary:
 * its matching canary release when available, else the merged PRs in its known
 * commit range. Main: the newest merged PR titles. All paths are best-effort;
 * the caller keeps the commit changelog when nothing comes back.
 */

const REPOSITORY = 'NousResearch/hermes-agent'
const api = (repository = REPOSITORY): string => `https://api.github.com/repos/${repository}`
const site = (repository = REPOSITORY): string => `https://github.com/${repository}`
const MAX_ITEMS = 5
// Recent merges and release pointers move over time; re-read them, but not on every dialog open.
const PULLS_TTL_MS = 10 * 60_000
const WINDOWS_QUAD_RE = /^\d+\.\d+\.\d+\.\d+$/
const SEMVER_CANARY_TAG_RE = /^v(\d+\.\d+\.\d+)\+(canary\.\d{8}T\d{6}Z)$/
const CANARY_RELEASE_TAG_RE = /^canary\.\d{8}T\d{6}Z-v\d+\.\d+\.\d+$/

export type UpdateNotesSource = { kind: 'release'; tag: null | string } | { kind: 'prs' }

interface NotesStatus {
  branch?: string
  channel?: string
  commits?: readonly { sha?: string }[]
  behind?: null | number
  currentSha?: string
  latestTag?: null | string
  releaseTag?: null | string
  /** The configured update repository; the official one when absent. */
  repository?: string
  rollback?: boolean
  sourceVersion?: string
  targetSha?: string
}

interface PullRow {
  title?: string
  merged_at?: null | string
  merge_commit_sha?: null | string
}

function githubReleaseTag(tag: null | string | undefined): null | string {
  if (!tag || WINDOWS_QUAD_RE.test(tag)) {
    return null
  }

  const canary = SEMVER_CANARY_TAG_RE.exec(tag)

  return canary ? `${canary[2]}-v${canary[1]}` : tag
}

/** The release a stable update installs: packaged feeds name a tag, source checks a version. */
export function updateReleaseTag(status: NotesStatus): null | string {
  return (
    status.releaseTag ||
    status.latestTag ||
    (status.channel === 'stable' && status.sourceVersion ? `v${status.sourceVersion}` : null)
  )
}

/** Which notes describe this update; null when neither fits (custom branch, rollback). */
export function updateNotesSource(status: NotesStatus): null | UpdateNotesSource {
  if (status.rollback) {
    return null
  }

  if (status.channel === 'stable') {
    return { kind: 'release', tag: githubReleaseTag(updateReleaseTag(status)) }
  }

  if (status.channel === 'canary') {
    const tag = githubReleaseTag(status.releaseTag ?? status.latestTag)

    return tag && CANARY_RELEASE_TAG_RE.test(tag) ? { kind: 'release', tag } : { kind: 'prs' }
  }

  // A named branch decides on its own; only a branch-less status (packaged feed) goes by channel.
  return (status.branch ?? status.channel) === 'main' ? { kind: 'prs' } : null
}

const isSha = (value?: string): value is string => Boolean(value && /^[0-9a-f]{7,40}$/i.test(value))

/** Where "more info" lives: the release page, or the compare view of exactly this update. */
export function updateNotesUrl(source: UpdateNotesSource, status: NotesStatus): string {
  const base = site(status.repository)

  if (source.kind === 'release') {
    return source.tag ? `${base}/releases/tag/${encodeURIComponent(source.tag)}` : `${base}/releases/latest`
  }

  return isSha(status.currentSha) && isSha(status.targetSha)
    ? `${base}/compare/${status.currentSha}...${status.targetSha}`
    : `${base}/commits/main`
}

// Full text: the dialog clamps the display and keeps the whole item for hover.
function plain(markdown: string): string {
  return markdown
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\*\*|__|`/g, '')
    .replace(/\s*[—–-]\s*@[A-Za-z0-9-]+[.\s]*$/, '')
    .replace(/\s*\([0-9a-f]{7,40}\)[.\s]*$/i, '')
    .replace(/\s*\([^()]*#\d+[^()]*\)[.\s]*$/, '')
    .replace(/[\s.:;,]+$/, '')
}

// How-to-install and credits sections are not "what changed".
const SKIPPED_SECTION = /updating|upgrad|install|download|contributor|changelog|smoke/i
const HIGHLIGHTS_RE = /highlights/i
const HEADING_RE = /^#{1,6}\s+(.*)$/
const BULLET_RE = /^[-*]\s+(.+)$/
const FENCE_RE = /^ {0,3}(`{3,}|~{3,})(.*)$/
const ALERT_RE = /^>\s*\[![A-Z]+\]/
const BOUNDARY_RE =
  /^(?:\s*$|\s*<!--|\s*\||[-*_]{3,}\s*$|!\[|(?:[-*]|\d+\.)\s+|\*\*(?:release date|full changelog)(?::\*\*|\*\*:))/i

interface Fence {
  char: string
  len: number
}

type HighlightsState = 'none' | 'active' | 'done'

interface ReleaseScanState {
  fence: Fence | null
  highlightsState: HighlightsState
  skipped: boolean
  inAlert: boolean
  highlights: string[]
  bullets: string[]
  paragraphs: string[]
  quotes: string[]
  proseBuf: string[]
  quoteBuf: string[]
}

function createScanState(): ReleaseScanState {
  return {
    fence: null,
    highlightsState: 'none',
    skipped: false,
    inAlert: false,
    highlights: [],
    bullets: [],
    paragraphs: [],
    quotes: [],
    proseBuf: [],
    quoteBuf: []
  }
}

function bulletHeadline(raw: string): string {
  const bold = /^\*\*(.+?)\*\*(.*)$/.exec(raw)

  if (bold) {
    const lead = bold[1].trim()
    const rest = bold[2].trim()

    if (rest && !lead.endsWith(':') && !rest.startsWith(':')) {
      return plain(lead)
    }
  }

  return plain(raw)
}

function flushLines(buf: string[], out: string[]): void {
  if (buf.length === 0) {
    return
  }

  const text = plain(buf.join(' '))
  buf.length = 0

  if (text) {
    out.push(text)
  }
}

function flushScanBuffers(state: ReleaseScanState): void {
  flushLines(state.proseBuf, state.paragraphs)
  flushLines(state.quoteBuf, state.quotes)
}

function pushOrFlush(text: string, buf: string[], out: string[]): void {
  if (text) {
    buf.push(text)
  } else {
    flushLines(buf, out)
  }
}

function nextFence(line: string, fence: Fence | null): Fence | null {
  const match = FENCE_RE.exec(line)

  if (!match) {
    return fence
  }

  const marker = match[1]

  if (!fence) {
    return { char: marker[0], len: marker.length }
  }

  return marker[0] === fence.char && marker.length >= fence.len && match[2].trim() === '' ? null : fence
}

function recordHeading(title: string, state: ReleaseScanState): void {
  flushScanBuffers(state)
  state.inAlert = false
  state.skipped = SKIPPED_SECTION.test(title)

  if (state.highlightsState === 'active') {
    state.highlightsState = 'done'
  } else if (state.highlightsState === 'none' && HIGHLIGHTS_RE.test(title)) {
    state.highlightsState = 'active'
  }
}

function recordBullet(raw: string, state: ReleaseScanState, max: number): void {
  flushScanBuffers(state)
  state.inAlert = false
  const text = bulletHeadline(raw)

  if (!text) {
    return
  }

  if (state.highlightsState === 'active') {
    if (state.highlights.length < max) {
      state.highlights.push(text)
    }
  } else if (state.highlightsState === 'none' && !state.skipped && state.bullets.length < max) {
    state.bullets.push(text)
  }
}

function recordQuote(line: string, state: ReleaseScanState): void {
  flushLines(state.proseBuf, state.paragraphs)
  state.inAlert = state.inAlert || ALERT_RE.test(line)
  pushOrFlush(!state.inAlert && !state.skipped ? line.replace(/^>\s*/, '') : '', state.quoteBuf, state.quotes)
}

function scanReleaseLine(line: string, state: ReleaseScanState, max: number): void {
  const fence = nextFence(line, state.fence)

  if (fence !== state.fence || state.fence) {
    if (fence && !state.fence) {
      flushScanBuffers(state)
      state.inAlert = false
    }

    state.fence = fence

    return
  }

  const heading = HEADING_RE.exec(line)

  if (heading) {
    recordHeading(heading[1], state)

    return
  }

  const bullet = BULLET_RE.exec(line)

  if (bullet) {
    recordBullet(bullet[1], state, max)

    return
  }

  if (line.startsWith('>')) {
    recordQuote(line, state)

    return
  }

  state.inAlert = false
  flushLines(state.quoteBuf, state.quotes)
  pushOrFlush(state.skipped || BOUNDARY_RE.test(line) ? '' : line, state.proseBuf, state.paragraphs)
}

/** Up to five headlines: Highlights bullets, else bullets across change sections, else prose. */
export function extractReleaseHighlights(body: string, max = MAX_ITEMS): string[] {
  if (max <= 0) {
    return []
  }

  const state = createScanState()

  for (const line of body.split(/\r?\n/)) {
    scanReleaseLine(line, state, max)

    if (state.highlights.length >= max) {
      break
    }
  }

  flushScanBuffers(state)

  if (state.highlightsState !== 'none' && state.highlights.length > 0) {
    return state.highlights.slice(0, max)
  }

  if (state.highlightsState === 'none' && state.bullets.length > 0) {
    return state.bullets.slice(0, max)
  }

  return (state.paragraphs.length > 0 ? state.paragraphs : state.quotes).slice(0, max)
}

/** The update's commits when the list covers all of it; null when any may be missing. */
function completeCommitShas(
  commits: readonly { sha?: string }[] | undefined,
  behind: null | number | undefined
): null | string[] {
  const shas = (commits ?? []).map(commit => commit.sha).filter(isSha)

  return shas.length > 0 && behind === shas.length ? shas : null
}

/**
 * The newest merged PRs. A complete commit list pins them to this update exactly
 * (a merged PR's merge_commit_sha is a commit on main); otherwise the newest
 * merges stand in for it.
 */
export function latestMergedPrTitles(
  pulls: readonly PullRow[],
  commits: readonly { sha?: string }[],
  behind: null | number | undefined,
  max = MAX_ITEMS
): string[] {
  const shas = completeCommitShas(commits, behind)

  return pulls
    .filter(pull => pull.merged_at && pull.title?.trim())
    .filter(pull => !shas || shas.some(sha => pull.merge_commit_sha?.startsWith(sha)))
    .sort((a, b) => String(b.merged_at).localeCompare(String(a.merged_at)))
    .slice(0, max)
    .map(pull => (pull.title ?? '').replace(/\s+/g, ' ').trim())
}

class HttpStatusError extends Error {
  readonly status: number

  constructor(status: number, url: string) {
    super(`GitHub answered ${status} for ${url}`)
    this.status = status
  }
}

async function getJson(url: string): Promise<unknown> {
  const response = await fetch(url, {
    headers: { Accept: 'application/vnd.github+json' },
    signal: AbortSignal.timeout(8000)
  })

  if (!response.ok) {
    throw new HttpStatusError(response.status, url)
  }

  return response.json()
}

const releases = new Map<string, { at: number; items: Promise<null | string[]> }>()
let pulls: null | { at: number; repository?: string; rows: Promise<readonly PullRow[]> } = null

function recentPulls(repository?: string): Promise<readonly PullRow[]> {
  if (!pulls || pulls.repository !== repository || Date.now() - pulls.at > PULLS_TTL_MS) {
    // Recently updated closed PRs hold the newest merges; one request, no auth.
    const rows = getJson(
      `${api(repository)}/pulls?state=closed&base=main&sort=updated&direction=desc&per_page=100`
    ).then((json): readonly PullRow[] => (Array.isArray(json) ? json : []))

    pulls = { at: Date.now(), repository, rows }
    rows.catch(() => {
      pulls = null
    })
  }

  return pulls.rows
}

/** A release's headlines; null when GitHub confirms the tag has no release. */
async function readRelease(tag: null | string, repository?: string): Promise<null | string[]> {
  try {
    const base = `${api(repository)}/releases`
    const release = await getJson(tag ? `${base}/tags/${encodeURIComponent(tag)}` : `${base}/latest`)

    return extractReleaseHighlights(String((release as { body?: unknown })?.body ?? ''))
  } catch (error) {
    if (tag && error instanceof HttpStatusError && error.status === 404) {
      return null
    }

    throw error
  }
}

function releaseHighlights(tag: null | string, repository?: string): Promise<null | string[]> {
  const key = `${repository ?? ''}:${tag ?? 'latest'}`
  const cached = releases.get(key)
  const now = Date.now()

  if (cached && now - cached.at <= PULLS_TTL_MS) {
    return cached.items
  }

  const items = readRelease(tag, repository)
  const entry = { at: now, items }
  releases.set(key, entry)
  items.catch(() => {
    if (releases.get(key) === entry) {
      releases.delete(key)
    }
  })

  return items
}

function fetchPrItems(status: NotesStatus): Promise<string[]> {
  // A canary build trails main, so without its whole commit list the newest merges may not be in it.
  if (status.channel === 'canary' && !completeCommitShas(status.commits, status.behind)) {
    return Promise.resolve([])
  }

  return recentPulls(status.repository)
    .then(rows => latestMergedPrTitles(rows, status.commits ?? [], status.behind))
    .catch(() => [])
}

export interface UpdateNotes {
  /** Empty when GitHub is unreachable or has none. */
  items: string[]
  /** GitHub confirmed the tagged release does not exist, so there is no page to link. */
  missing: boolean
}

/** The notes for this update. Merged PRs are filtered per status. */
export async function fetchUpdateNotes(source: UpdateNotesSource, status: NotesStatus): Promise<UpdateNotes> {
  if (source.kind !== 'release') {
    return { items: await fetchPrItems(status), missing: false }
  }

  let items: null | string[]

  try {
    items = await releaseHighlights(source.tag, status.repository)
  } catch {
    return { items: [], missing: false }
  }

  return {
    items: status.channel === 'canary' && !items?.length ? await fetchPrItems(status) : (items ?? []),
    missing: items === null
  }
}
