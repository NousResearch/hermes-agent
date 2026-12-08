import { backendScopeKey } from '@hermes/shared'
import { atom, computed } from 'nanostores'

import { $apiRequestScope } from '@/api/client'
import { listAllProfileSessions } from '@/api/sessions'
import type { SessionInfo } from '@/types/hermes'

import { nextDeltaFenceTick, recordDeltaRefreshCommit } from './delta-refresh-watermarks'
import { $sidebarShowArchived } from './layout'
import { $sessions } from './session'

// The backend's `/api/profiles/sessions` page cap (`le=500`). The Electron
// merge path (remote profiles, registry gateways) answers every page by
// re-reading the prefix through offset + limit, so fewer, larger pages keep a
// deep archive from re-reading that prefix once per 200 rows.
const ARCHIVED_FETCH_PAGE_SIZE = 500

// A hard stop for a backend whose pages never run dry (offset ignored, or a total that keeps
// growing): 100,000 archived rows, far past any archive the Settings list can show.
const ARCHIVED_FETCH_MAX_PAGES = 200

/**
 * Pages through `archived=only` until every archived row is loaded.
 *
 * The offset advances by the page size only — never by the number of rows
 * received. The list endpoints deliberately back-fill pinned conversations
 * past their LIMIT (and the pin back-fill ignores the archived filter, so a
 * non-archived pin rides along on an archived page), which means a page can
 * return more rows than `limit`. Using the row count as the next offset would
 * skip archived rows that the back-fill displaced; the page size is the only
 * cursor the server's pagination contract guarantees.
 *
 * Back-filled pins can repeat across pages (a pinned row past the window is
 * re-appended by every page whose window covers it), so rows dedupe by owner
 * and id on the way in. Termination: `page.total` counts only archived rows, so stop
 * after that many distinct archived rows have arrived. Older backends can
 * let a live pin displace an archived row from a page; cursor >= total would
 * leave that final row unread. An empty page also stops the loop. Live pins
 * can ride along even past the end, so once the cursor has covered `total`,
 * a page with no new archived row stops it too: a row archived or reordered
 * mid-load can leave the distinct count short for good. Before the end a page
 * may hold only pins an earlier page back-filled, so it keeps paging; but a
 * page whose unpinned rows all came in already means the backend is not
 * advancing its window, and that stops it. ARCHIVED_FETCH_MAX_PAGES bounds the
 * rest.
 */
interface ArchivedSessionsPageResult {
  excludedConnections: string[]
  excludedProfiles: string[]
  sessions: SessionInfo[]
}

type ArchivedPage = Awaited<ReturnType<typeof listAllProfileSessions>>

interface PageTally {
  newArchived: number
  newUnpinned: number
  unpinned: number
}

/** Adds the page's unseen rows to `sessions`, keyed by owner and id. */
function ingestPage(rows: readonly SessionInfo[], seen: Set<string>, sessions: SessionInfo[]): PageTally {
  const tally: PageTally = { newArchived: 0, newUnpinned: 0, unpinned: 0 }

  for (const session of rows) {
    const identity = `${session.connection_id || ''}\0${session.profile || 'default'}\0${session.id}`
    const fresh = !seen.has(identity)

    tally.unpinned += session.pinned ? 0 : 1

    if (fresh) {
      seen.add(identity)
      sessions.push(session)
      tally.newArchived += session.archived ? 1 : 0
      tally.newUnpinned += session.pinned ? 0 : 1
    }
  }

  return tally
}

function noteCoverage(page: ArchivedPage, connections: Set<string>, profiles: Set<string>): void {
  for (const connId of page.uncovered_connections ?? []) {
    if (connId) {
      connections.add(connId)
    }
  }

  for (const err of page.errors ?? []) {
    if (err?.profile) {
      profiles.add(err.profile)
    }
  }
}

function pagingDone(page: ArchivedPage, archivedCount: number, tally: PageTally, offset: number, pageIndex: number) {
  const stalled =
    tally.newArchived === 0 && (offset >= page.total || (tally.unpinned > 0 && tally.newUnpinned === 0))

  return page.sessions.length === 0 || archivedCount >= page.total || stalled || pageIndex >= ARCHIVED_FETCH_MAX_PAGES
}

async function fetchArchivedSessionsWithCoverage(): Promise<ArchivedSessionsPageResult> {
  const sessions: SessionInfo[] = []
  const seen = new Set<string>()
  const excludedConnections = new Set<string>()
  const excludedProfiles = new Set<string>()
  let archivedCount = 0
  let offset = 0

  for (let pageIndex = 1; ; pageIndex += 1) {
    const page = await listAllProfileSessions(ARCHIVED_FETCH_PAGE_SIZE, 0, 'only', 'recent', 'all', {}, offset)

    noteCoverage(page, excludedConnections, excludedProfiles)
    const tally = ingestPage(page.sessions, seen, sessions)
    archivedCount += tally.newArchived
    offset += ARCHIVED_FETCH_PAGE_SIZE

    if (pagingDone(page, archivedCount, tally, offset, pageIndex)) {
      return {
        excludedConnections: [...excludedConnections],
        excludedProfiles: [...excludedProfiles],
        sessions
      }
    }
  }
}

export async function listEveryArchivedSession(): Promise<SessionInfo[]> {
  const { sessions } = await fetchArchivedSessionsWithCoverage()

  return sessions
}

export const $archivedSessions = atom<SessionInfo[]>([])
export const $archivedSessionsLoading = atom(false)

/** The sidebar row under the pointer, so the Archive shortcut can archive it without opening it. */
export const $hoveredSessionRow = atom<{ archive: () => void; el: HTMLElement } | null>(null)

// Each load takes a generation; only the newest may publish or clear the
// flag. The scope key pins it to the connection/profile it was issued on, so
// a switch mid-load starts a fresh fetch and strands the previous one.
let archiveGeneration = 0
let loadingScope: null | string = null

function archiveScopeKey(): string {
  const { connectionId, profile } = $apiRequestScope.get()

  return backendScopeKey(connectionId, profile)
}

export async function loadArchivedSessions(): Promise<void> {
  const scope = archiveScopeKey()

  if ($archivedSessionsLoading.get() && loadingScope === scope) {
    return
  }

  lastArchiveLoadAt = Date.now()

  const generation = ++archiveGeneration
  const fetchConnectionId = $apiRequestScope.get().connectionId
  const fetchStartedAt = nextDeltaFenceTick()
  loadingScope = scope

  $archivedSessionsLoading.set(true)

  try {
    const { excludedConnections, excludedProfiles, sessions } = await fetchArchivedSessionsWithCoverage()

    if (generation === archiveGeneration && archiveScopeKey() === scope) {
      $archivedSessions.set(sessions)
      recordDeltaRefreshCommit({
        connectionId: fetchConnectionId,
        excludedConnections,
        excludedProfiles,
        kind: 'all',
        startedAt: fetchStartedAt,
        target: 'archived'
      })
    }
  } catch {
    // A background refresh must not turn a usable Archived view into an empty
    // one when the backend is temporarily unavailable. Keep the last good set.
  } finally {
    if (generation === archiveGeneration) {
      $archivedSessionsLoading.set(false)
    }
  }
}

// A sessions.changed that touched archived rows refetches the open Archived view, and a run of cron
// completions sends them back to back. Those refetches coalesce: they start at most once per
// ARCHIVE_REFRESH_GAP_MS (counting any load), and one that lands while a load runs waits for the
// next slot, so a burst costs a full read every few seconds instead of one per event, and the last
// event of a burst is still read.
const ARCHIVE_REFRESH_GAP_MS = 10_000
let lastArchiveLoadAt = -Infinity
let archiveRefreshTimer: null | ReturnType<typeof setTimeout> = null

export function refreshArchivedSessionsSoon(): void {
  if (archiveRefreshTimer) {
    return
  }

  archiveRefreshTimer = setTimeout(
    () => {
      archiveRefreshTimer = null

      if (!$sidebarShowArchived.get()) {
        return
      }

      // A load running now, or one that started since this was scheduled, takes this slot.
      if ($archivedSessionsLoading.get()) {
        lastArchiveLoadAt = Date.now()
      }

      if (lastArchiveLoadAt + ARCHIVE_REFRESH_GAP_MS > Date.now()) {
        refreshArchivedSessionsSoon()

        return
      }

      void loadArchivedSessions()
    },
    Math.max(0, lastArchiveLoadAt + ARCHIVE_REFRESH_GAP_MS - Date.now())
  )
}

/** A chat the user just archived (tile menu, the session.archive hotkey) shows in an open Archived
 *  view at once: the sessions.changed its write sends is a background refetch, and those wait out
 *  the coalescing gap. */
export function reloadOpenArchivedView(): void {
  if ($sidebarShowArchived.get()) {
    void loadArchivedSessions()
  }
}

// Rows from another connection/profile must not linger (or be acted on), and
// nothing else reloads on a switch: the sidebar effect watches only the
// Archived toggle and background sync waits for a backend sessions.changed.
// Clear on every real scope change; reload (superseding a load stranded on
// the old scope) while Archived is showing. The keep-last-good fallback in
// loadArchivedSessions is therefore per scope.
let observedScope = archiveScopeKey()

$apiRequestScope.listen(() => {
  const scope = archiveScopeKey()

  if (scope === observedScope) {
    return
  }

  observedScope = scope
  $archivedSessions.set([])

  if ($sidebarShowArchived.get()) {
    void loadArchivedSessions()
  }
})

/** Spend on a session — provider-reported price when we have one, our own
 *  estimate otherwise. */
export const sessionCostUsd = (session: SessionInfo): number =>
  session.actual_cost_usd || session.estimated_cost_usd || 0

/** Whether ANY loaded session reports spend. Subscription auth never quotes a
 *  price, so for those users a cost sort would rank a list of zeroes — the
 *  menu hides the option instead of offering a dead one. */
export const $sessionsHaveCost = computed($sessions, sessions => sessions.some(session => sessionCostUsd(session) > 0))
