import type { CanonicalGroupMessages } from './canonical-group-locales'
import { fill } from './group-room-ui'

type ChildStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | 'unknown'

/** A privacy-limited snapshot from the room owner, separate from the speaking member's own turn. */
export interface RoomDelegationActivity {
  member_id: string
  task_id: string
  execution_generation: number
  thread_id: string
  children: { id: string; status: ChildStatus; started_at?: number; completed_at?: number }[]
}

type Labels = Pick<CanonicalGroupMessages, 'delegatedTasks' | 'subagentNumber' | 'delegationCompleted' |
  'delegationUnknown' | 'memberQueued' | 'statusWorking' | 'statusFailed' | 'statusCancelled'>

const statusLabels = {
  queued: 'memberQueued', running: 'statusWorking', completed: 'delegationCompleted',
  failed: 'statusFailed', cancelled: 'statusCancelled', unknown: 'delegationUnknown'
} as const satisfies Record<ChildStatus, keyof Labels>

const isActive = (status: ChildStatus) => status === 'queued' || status === 'running'

export function delegationActive(rows: RoomDelegationActivity[] | undefined, thread?: string) {
  return rows?.some(row => (!thread || row.thread_id === thread) && row.children.some(child => isActive(child.status))) ?? false
}

/** The same disclosure in the transcript and member overview. IDs associate updates; only
 *  the owner name, ordinal and reported states are shown. Missing snapshots carry no claim. */
export function MemberDelegations({ memberId, name, rows, labels, nested = false }: {
  memberId: string; name: string; rows?: RoomDelegationActivity[]; labels: Labels; nested?: boolean
}) {
  const children = rows?.filter(row => row.member_id === memberId).flatMap(row =>
    row.children.map(child => ({ key: JSON.stringify([row.task_id, row.execution_generation, child.id]),
      status: Object.hasOwn(statusLabels, child.status) ? child.status : 'unknown' as const })))

  if (!children?.length) {return null}

  const summary = (Object.keys(statusLabels) as ChildStatus[]).flatMap(status => {
    const count = children.filter(child => child.status === status).length

    return count ? [`${count} ${labels[statusLabels[status]]}`] : []
  }).join(' · ')

  return <details aria-label={`${name} · ${labels.delegatedTasks}`} className={nested ? 'ms-8 pb-2 text-xs' : 'mx-3 my-1 rounded-lg bg-(--chrome-action-hover) px-3 py-2 text-xs'}>
    <summary className="cursor-pointer text-(--ui-text-secondary)">
      {!nested && <><strong>{name}</strong>{' · '}</>}{labels.delegatedTasks}{' · '}
      <span aria-live="polite">{summary}</span>
    </summary>
    <ul className="ms-4 mt-2 grid gap-1">
      {children.map(({ key, status }, index) => <li className="flex items-baseline justify-between gap-3" key={key}>
        <span>{fill(labels.subagentNumber, { n: index + 1 })}</span>
        <span className="text-(--ui-text-secondary)">{labels[statusLabels[status]]}</span>
      </li>)}
    </ul>
  </details>
}
