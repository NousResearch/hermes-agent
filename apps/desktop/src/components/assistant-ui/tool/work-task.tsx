import { memo, type ReactNode, useCallback, useEffect, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import {
  SCAFFOLD_LABEL_CLASS,
  SCAFFOLD_META_CLASS,
  ScaffoldRow,
  WORK_STATUS_SUCCESS_CLASS
} from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { ArrowUpRight } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { openSessionInNewWindow } from '@/store/windows'

import { formatDurationSeconds } from './fallback-model'

/** How a delegated child stands, in the words the task list says aloud. */
export type WorkTaskStatus = 'checking' | 'complete' | 'dispatched' | 'failed' | 'queued'

export interface WorkTaskRowModel {
  /** The child's relayed activity, oldest first. */
  activity: string[]
  /** The child's own measured length, when its result carried one. */
  durationSeconds?: number
  goal: string
  id: string
  /** The child's own session id, when it reported one — opens its watch window. */
  sessionId?: string
  /** The live model route serving this child (its primary or current fallback). */
  model?: string
  status: WorkTaskStatus
}

/** Map a backend / subagent status onto the task list's status vocabulary. */
export function workTaskStatus(status: string): WorkTaskStatus {
  if (status === 'completed') {
    return 'complete'
  }

  if (status === 'dispatched' || status === 'queued') {
    // A queued child has not started, so it is not "checking".
    return status
  }

  return status === 'failed' || status === 'interrupted' ? 'failed' : 'checking'
}

const STATUS_CLASS = {
  checking: 'text-(--ui-text-tertiary)',
  complete: WORK_STATUS_SUCCESS_CLASS,
  dispatched: 'text-(--ui-text-tertiary)',
  failed: 'text-destructive',
  queued: 'text-(--ui-text-tertiary)'
} satisfies Record<WorkTaskStatus, string>

const STATUS_LABEL = {
  checking: (t: Translations) => t.assistant.thread.work.checking,
  complete: (t: Translations) => t.assistant.thread.work.complete,
  dispatched: (t: Translations) => t.assistant.thread.work.dispatched,
  failed: (t: Translations) => t.assistant.thread.work.failed,
  queued: (t: Translations) => t.agents.queued
} satisfies Record<WorkTaskStatus, (t: Translations) => string>

const ACTIVITY_VIEWPORT_CLASS = 'max-h-[calc(8*var(--conversation-line-height))]'
const AT_BOTTOM_PX = 1

/**
 * The child's public activity in a viewport exactly eight wrapped text lines tall. New lines follow
 * the tail while the reader is at the bottom; scrolling up pauses the follow, and returning to the
 * bottom resumes it. Wrapping is what makes the bound line-based rather than entry-based.
 */
function WorkTaskActivity({ task }: { task: WorkTaskRowModel }): ReactNode {
  const scrollRef = useRef<HTMLDivElement>(null)
  const followRef = useRef(true)
  const [following, setFollowing] = useState(true)

  useEffect(() => {
    const el = scrollRef.current

    if (el && followRef.current) {
      el.scrollTop = el.scrollHeight
    }
  }, [task.activity])

  return (
    <div
      className={cn(
        ACTIVITY_VIEWPORT_CLASS,
        'scrollbar-overlay min-w-0 overflow-y-auto overscroll-y-contain [overflow-anchor:none]'
      )}
      data-following={following}
      data-slot="aui_work-task-activity"
      onScroll={event => {
        const el = event.currentTarget
        const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight <= AT_BOTTOM_PX

        followRef.current = atBottom

        if (atBottom !== following) {
          setFollowing(atBottom)
        }
      }}
      ref={scrollRef}
    >
      {task.activity.map((text, index) => (
        <p
          className={cn(
            SCAFFOLD_LABEL_CLASS,
            'min-w-0 whitespace-pre-wrap break-words text-(--conversation-scaffold-meta)'
          )}
          key={`${task.id}:activity:${index}`}
        >
          {text}
          {index === task.activity.length - 1 && task.durationSeconds !== undefined
            ? ` · ${formatDurationSeconds(task.durationSeconds)}`
            : ''}
        </p>
      ))}
    </div>
  )
}

/** One named task, its status read in text, and its own activity folded underneath. */
export const WorkTaskRow = memo(function WorkTaskRow({ task }: { task: WorkTaskRowModel }): ReactNode {
  const view = useSessionView()
  const { t } = useI18n()
  const copy = t.assistant.thread.work
  const [open, setOpen] = useState(false)
  const hasActivity = task.activity.length > 0
  const toggleOpen = useCallback(() => setOpen(current => !current), [])
  const sessionId = task.sessionId
  const openSession = useCallback(() => {
    if (sessionId) {
      void openSessionInNewWindow(sessionId, { watch: true, parentSessionId: view.$storedId.get() })
    }
  }, [sessionId, view])

  return (
    <li data-slot="aui_work-task" data-task-id={task.id}>
      <div className="flex min-w-0 items-center gap-1" data-conversation-scaffold="">
        <ScaffoldRow onToggle={hasActivity ? toggleOpen : undefined} open={open}>
          <span className={cn(SCAFFOLD_LABEL_CLASS, 'truncate')}>{task.goal}</span>
          {task.model && (
            <>
              <span aria-hidden className={SCAFFOLD_META_CLASS}>
                {' · '}
              </span>
              <span
                className="shrink-0 whitespace-nowrap text-[length:calc(0.625rem*var(--conversation-meta-scale,1))] text-(--conversation-scaffold-meta)"
                data-slot="aui_work-task-model"
                title={task.model}
              >
                {task.model}
              </span>
            </>
          )}
          <span aria-hidden className={SCAFFOLD_META_CLASS}>
            {' · '}
          </span>
          <span
            aria-live="polite"
            className={cn(SCAFFOLD_META_CLASS, STATUS_CLASS[task.status])}
            data-slot="aui_work-task-status"
            data-status={task.status}
            role="status"
          >
            {STATUS_LABEL[task.status](t)}
          </span>
          {!hasActivity && task.durationSeconds !== undefined && (
            <span className={SCAFFOLD_META_CLASS}> · {formatDurationSeconds(task.durationSeconds)}</span>
          )}
        </ScaffoldRow>
        {sessionId && (
          <button
            aria-label={copy.openTask(task.goal)}
            className="inline-flex size-5 shrink-0 items-center justify-center rounded text-(--conversation-scaffold-meta) transition-colors hover:text-(--conversation-scaffold-text) focus-visible:text-(--conversation-scaffold-text) focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-(--ui-focus)"
            data-slot="aui_work-task-open"
            onClick={openSession}
            type="button"
          >
            <ArrowUpRight aria-hidden className="size-3" />
          </button>
        )}
      </div>
      {open && hasActivity && <WorkTaskActivity task={task} />}
    </li>
  )
})

/** A run of delegated children, in dispatch order. A settled row keeps its place as its status changes. */
export const WorkTaskList = memo(function WorkTaskList({ tasks }: { tasks: readonly WorkTaskRowModel[] }): ReactNode {
  return (
    <ul className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-1" data-slot="aui_work-task-list">
      {tasks.map(task => (
        <WorkTaskRow key={task.id} task={task} />
      ))}
    </ul>
  )
})
