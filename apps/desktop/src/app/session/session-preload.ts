import { clearLatestSessionMessagesPrefetch, LATEST_MESSAGES_HANDOFF_TTL_MS } from '@/api/sessions'
import { getLatestSessionMessages } from '@/hermes'
import { gatewayRouteState } from '@/store/gateway'
import {
  $sessionsChangeTick,
  type SessionsChangeNotice,
  sessionsChangeNoticeForTick,
  sessionsNoticeMatchesOwner
} from '@/store/live-sync'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  ownerLookupSessionRows,
  sessionMatchesStoredId,
  sessionOwnerRouteFromRow
} from '@/store/session'
import { $sessionDotStateById, hasLiveTurn } from '@/store/session-dot-state'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionTiles, sessionOwnerOpenable } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import { transcriptRestScope } from './hooks/use-session-actions/provisional-transcript'
import { ambientResumeConnectionId } from './hooks/use-session-actions/resume-owner'

interface PreloadHost {
  /** Stored chat → runtime: tells a chat already in hand from one to read. */
  bindings: { readonly current: ReadonlyMap<string, string> }
  /** Re-read an open chat's newest page. */
  refresh: (sessionId: string, runtimeId: string, owner: SessionOwnerRoute) => void
}

let host: null | PreloadHost = null

export function registerPreloadHost(next: PreloadHost): () => void {
  host = next

  return () => {
    if (host === next) {
      host = null
    }
  }
}

/** The listed row a chat opens from, and the owner that row proves. An omitted row still has durable
 *  metadata in the unified list. */
export function sessionOpenTarget(sessionId: string, session?: SessionInfo) {
  const row = session ?? ownerLookupSessionRows().find(listed => sessionMatchesStoredId(listed, sessionId))

  return { ownerRoute: sessionOwnerRouteFromRow(row), row }
}

/**
 * Read a chat's newest page ahead of its resume, which adopts that same read (HADESK-427). The click
 * and the hover both come through here, so neither can read where the other would not: only a row
 * whose owner is proven and whose transcript is not already in hand. A speculative untagged read
 * could poison another backend's tail.
 */
export function seedSessionTranscript(
  sessionId: string,
  session?: SessionInfo,
  allowed: (owner: SessionOwnerRoute) => boolean = () => true
): void {
  const { ownerRoute, row } = sessionOpenTarget(sessionId, session)

  if (
    !sessionId ||
    !ownerRoute ||
    !host ||
    host.bindings.current.has(sessionId) ||
    $sessionTiles.get().some(tile => tile.storedSessionId === sessionId) ||
    !sessionOwnerOpenable(sessionId, ownerRoute) ||
    !allowed(ownerRoute)
  ) {
    return
  }

  void Promise.resolve()
    .then(() =>
      getLatestSessionMessages(sessionId, transcriptRestScope(ownerRoute, row, ambientResumeConnectionId()), {
        handoff: 'seed'
      })
    )
    .catch(() => undefined)
}

const savesData = (): boolean =>
  Boolean((navigator as Navigator & { connection?: { saveData?: boolean } }).connection?.saveData)

// The gateway batches its change notices, so one can trail the write it names by this much.
const CHANGE_NOTICE_LAG_MS = 3_000

function noticeNames(notice: SessionsChangeNotice, sessionId: string, owner: SessionOwnerRoute): boolean {
  return (
    sessionsNoticeMatchesOwner(notice, owner.connectionId, owner.profile) &&
    (!notice.changes || notice.changes.some(change => change.fullRefresh || change.sessionIds?.includes(sessionId)))
  )
}

let stopWatching: () => void = () => {}

/**
 * A reply can land between the hover's read and the click (sent from a phone, another window). The
 * page lacks it, and an open chat only catches up on a change notice that arrives once it is bound.
 * So a notice before the click forgets the page, and one while the chat opens refreshes it after.
 */
function keepPageCurrent(sessionId: string, owner: SessionOwnerRoute): void {
  stopWatching()

  let changedWhileOpening = false

  const settle = () => {
    const runtimeId = $activeSessionId.get()

    if (!runtimeId || $selectedStoredSessionId.get() !== sessionId) {
      return
    }

    stopWatching()

    if (changedWhileOpening) {
      // After the resume that bound it has painted, which it does in this same task.
      setTimeout(() => host?.refresh(sessionId, runtimeId, owner), 0)
    }
  }

  const unlistenNotices = $sessionsChangeTick.listen(tick => {
    if (!noticeNames(sessionsChangeNoticeForTick(tick), sessionId, owner)) {
      return
    }

    if ($selectedStoredSessionId.get() === sessionId) {
      changedWhileOpening = true
    } else {
      stopWatching()
      clearLatestSessionMessagesPrefetch()
    }
  })

  const unlistenActive = $activeSessionId.listen(settle)
  const timer = setTimeout(() => stopWatching(), LATEST_MESSAGES_HANDOFF_TTL_MS + CHANGE_NOTICE_LAG_MS)

  stopWatching = () => {
    clearTimeout(timer)
    unlistenNotices()
    unlistenActive()
    stopWatching = () => {}
  }
}

/**
 * The pointer rested on a chat's row. One read and nothing else: it goes only where a socket is open
 * already, so a hover never dials a machine or wakes a sleeping one. A chat with a turn running is
 * left to the click, since a page read now would be behind by then.
 */
export function preloadHoveredSession(session: SessionInfo): void {
  // The chat being opened is not bound yet, but its click already read it.
  const opening = $selectedStoredSessionId.get() === session.id

  if (opening || savesData() || hasLiveTurn($sessionDotStateById.get()[session.id] ?? 'idle')) {
    return
  }

  seedSessionTranscript(session.id, session, owner => {
    const { open } = gatewayRouteState(owner.connectionId, owner.profile)

    if (open) {
      keepPageCurrent(session.id, owner)
    }

    return open
  })
}
