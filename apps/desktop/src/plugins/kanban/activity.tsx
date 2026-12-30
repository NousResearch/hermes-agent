/**
 * The task modal's Activity feed: `task_events` rows as operator-readable lines.
 */

import type { KanbanEvent, KanbanTaskDetail } from './types'
import { ago, columnLabel, type KanbanText, ScrollFade, shortId, useKanban } from './ui'

interface EventLine {
  detail?: string
  label: string
}

interface EventReader {
  /** Localized column label of a status field. */
  col: (key: string) => null | string
  k: KanbanText
  /** A linked card's title, or its short id. */
  name: (id: string) => string
  p: Record<string, unknown>
  str: (key: string) => null | string
}

// Backends send the payload parsed; older ones as a JSON string. `raw` is a
// string that is not JSON, kept so it can still be shown.
function readPayload({ payload }: KanbanEvent): { p: Record<string, unknown>; raw?: string } {
  let value: unknown = payload

  if (typeof payload === 'string' && payload) {
    try {
      value = JSON.parse(payload)
    } catch {
      return { p: {}, raw: payload }
    }
  }

  return { p: value && typeof value === 'object' ? (value as Record<string, unknown>) : {} }
}

/** What the worker reported with a heartbeat; null for the runtime's silent
 *  once-a-minute tick. */
function heartbeatNote(event: KanbanEvent): null | string {
  const { p, raw } = readPayload(event)
  const note = p.note ?? raw

  return typeof note === 'string' && note.trim() ? note.trim() : null
}

/** The rows worth reading. A silent tick only renews liveness, which the board
 *  card already shows ("working · 12m", or "no heartbeat" once it stops). */
export const activityEvents = (events: KanbanEvent[]) =>
  events.filter(event => event.kind !== 'heartbeat' || heartbeatNote(event) !== null)

const PARENT_REOPENED = new Set(['ancestor_reopened', 'parent_reopened'])

const EVENT_LINES: Record<string, (e: EventReader) => EventLine> = {
  archived: ({ k }) => ({ label: k.evtArchived }),
  assigned: ({ k, str }) => {
    const assignee = str('assignee')

    return { label: assignee ? k.evtAssignedTo(assignee) : k.evtUnassigned }
  },
  attached: ({ k, str }) => ({ label: k.evtAttached, detail: str('filename') ?? undefined }),
  auto_decompose_failed: ({ k, str }) => ({ label: k.evtSplitFailed, detail: str('reason') ?? undefined }),
  block_loop_detected: ({ k, str }) => ({ label: k.evtBlockLoop, detail: str('reason') ?? undefined }),
  blocked: ({ k, str }) => ({ label: k.evtBlocked, detail: str('reason') ?? undefined }),
  changes_requested: ({ k, str }) => ({ label: k.evtChangesRequested, detail: str('reason') ?? undefined }),
  claim_extended: ({ k }) => ({ label: k.evtClaimExtended }),
  claim_rejected: ({ k, name, str }) => {
    const holder = str('holder')

    return { label: holder ? k.evtWorkspaceBusy(name(holder)) : k.evtNotStartedYet }
  },
  claimed: ({ k, str }) => ({
    label: str('source_status') === 'review' ? k.evtClaimedReview : k.evtClaimedWorker
  }),
  commented: ({ k, str }) => ({ label: k.evtCommentBy(str('author') ?? k.someone) }),
  completed: ({ k }) => ({ label: k.evtCompleted }),
  crashed: ({ k, str }) => ({ label: k.evtCrashed, detail: str('worker_output') ?? undefined }),
  created: ({ col, k, str }) => ({ label: k.evtCreated(col('status') ?? '', str('assignee') ?? '') }),
  // `reason` is a machine code when a parent is named, the worker's words otherwise.
  dependency_wait: ({ k, name, str }) => {
    const parent = str('parent')

    return parent ? { label: k.evtWaitsOn(name(parent)) } : { label: k.evtWaits, detail: str('reason') ?? undefined }
  },
  descendant_invalidated: ({ k, name, str }) => ({ label: k.evtRunsAgain(name(str('ancestor') ?? '?')) }),
  edited: ({ k }) => ({ label: k.evtEdited }),
  gave_up: ({ k, str }) => ({ label: k.evtGaveUp, detail: str('error') ?? undefined }),
  linked: ({ k, name, str }) => ({ label: k.evtLinked(name(str('parent') ?? '?')) }),
  model_override_set: ({ k, str }) => {
    const model = str('model')

    return { label: model ? k.evtModelSet(model) : k.evtModelCleared }
  },
  owner_admitted: ({ k }) => ({ label: k.evtSessionOpened }),
  promoted: ({ k }) => ({ label: k.evtPromoted }),
  protocol_violation: ({ k }) => ({ label: k.evtUnfinished }),
  reasoning_effort_set: ({ k, str }) => {
    const effort = str('reasoning_effort')

    return { label: effort ? k.evtEffortSet(effort) : k.evtEffortCleared }
  },
  reclaimed: ({ k, str }) => ({ label: k.evtReclaimed, detail: str('reason') ?? undefined }),
  reprioritized: ({ k, p }) => ({ label: k.evtReprioritized(String(p.priority ?? '?')) }),
  review_reopened: ({ k }) => ({ label: k.evtReviewReopened }),
  review_requested: ({ k, str }) => ({ label: k.evtReviewRequested, detail: str('summary') ?? undefined }),
  scheduled: ({ k, str }) => ({ label: k.evtScheduled, detail: str('reason') ?? undefined }),
  skipped_nonspawnable: ({ k, str }) => ({ label: k.evtNoProfile(str('assignee') ?? '?') }),
  spawned: ({ k, p }) => ({ label: k.evtWorkerStarted, detail: p.pid != null ? `pid ${p.pid}` : undefined }),
  specified: ({ k }) => ({ label: k.evtSpecified }),
  status: ({ col, k, str }) => {
    const reason = str('reason')

    return {
      label: k.evtMovedTo(col('status') ?? '?'),
      detail: reason && PARENT_REOPENED.has(reason) ? k.evtParentReopened(str('parent') ?? '') : (reason ?? undefined)
    }
  },
  timed_out: ({ k }) => ({ label: k.evtTimedOut }),
  tip_scratch_workspace: ({ k }) => ({ label: k.evtTemporaryWorkspace }),
  unblocked: ({ col, k }) => ({ label: k.evtUnblocked(col('status') ?? '') }),
  unlinked: ({ k, name, str }) => ({ label: k.evtUnlinked(name(str('parent') ?? '?')) }),
  worker_bound: ({ k }) => ({ label: k.evtWorkerReady }),
  worker_result: ({ k, str }) => ({
    label: k.evtSessionEnded,
    detail: str('failure_reason') ?? str('last_output') ?? undefined
  })
}

/**
 * Turn a task_events row into an operator-readable line. The backend logs
 * machine payloads ("status" + {"status":"ready"}); rendering the raw kind
 * made the feed useless ("status · 2 sec. ago" after a drag). Known kinds get
 * prose with the payload folded in; unknown kinds fall back to kind + compact
 * key=value detail so new backend events still say something.
 */
function eventText(event: KanbanEvent, k: KanbanText, name: (id: string) => string): EventLine {
  const { p, raw } = readPayload(event)
  const kind = event.kind.replace(/_/g, ' ')

  if (raw !== undefined) {
    return { label: kind, detail: raw }
  }

  const str = (key: string): null | string => {
    const value = p[key]

    return typeof value === 'string' && value ? value : null
  }

  const col = (key: string) => {
    const value = str(key)

    return value ? columnLabel(k, value) : null
  }

  if (Object.hasOwn(EVENT_LINES, event.kind)) {
    return EVENT_LINES[event.kind]({ col, k, name, p, str })
  }

  const detail = Object.entries(p)
    .filter(([, value]) => value != null && typeof value !== 'object')
    .map(([key, value]) => `${key}=${String(value)}`)
    .join(' ')

  return { label: kind, detail: detail || undefined }
}

/** `events` come from `activityEvents`: the tab's count is the rows shown. */
export function ActivityFeed({
  events,
  linkTasks
}: {
  events: KanbanEvent[]
  linkTasks: KanbanTaskDetail['link_tasks']
}) {
  const k = useKanban()
  const titles = new Map((linkTasks ?? []).map(linked => [linked.id, linked.title]))
  const name = (id: string) => titles.get(id) || shortId(id)

  return (
    <ScrollFade deps={events.length} max="16rem">
      <ul className="flex flex-col gap-1">
        {events.map(event => {
          const note = event.kind === 'heartbeat' ? heartbeatNote(event) : null
          const { detail, label } = note ? { label: k.evtProgress } : eventText(event, k, name)

          return (
            <li className="flex flex-col gap-0.5 text-[0.6875rem]" key={event.id}>
              <div className="flex items-baseline gap-2">
                <span className="shrink-0 text-(--ui-text-secondary)">{label}</span>
                {detail && (
                  <span className="min-w-0 truncate text-[0.625rem] text-(--ui-text-quaternary)" title={detail}>
                    {detail}
                  </span>
                )}
                <span className="ml-auto shrink-0 text-(--ui-text-quaternary)">{ago(event.created_at)}</span>
              </div>
              {/* The worker's own words, whole and as plain text: never markup. */}
              {note && (
                <p className="whitespace-pre-wrap leading-relaxed text-foreground [overflow-wrap:anywhere]">{note}</p>
              )}
            </li>
          )
        })}
      </ul>
    </ScrollFade>
  )
}
