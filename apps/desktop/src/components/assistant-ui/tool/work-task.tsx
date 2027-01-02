import { useStore } from '@nanostores/react'
import { type CSSProperties, memo, type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'

import { SubagentControls } from '@/app/chat/composer/status-stack/subagent-controls'
import { useSessionView } from '@/app/chat/session-view'
import {
  SCAFFOLD_LABEL_CLASS,
  SCAFFOLD_META_CLASS,
  ScaffoldRow,
  WORK_STATUS_SUCCESS_CLASS
} from '@/components/chat/scaffold-row'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { ArrowUpRight } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { openSessionInNewWindow } from '@/store/windows'

import { AgentTraceCanvas } from './agent-trace'
import { type AgentTrace, QUIET_AFTER_MS } from './agent-trace-model'
import { formatDurationSeconds } from './fallback-model'

/** How a delegated child stands, in the words the task list says aloud. */
export type WorkTaskStatus = 'checking' | 'complete' | 'dispatched' | 'failed' | 'queued'

export interface WorkTaskRowModel {
  /** The child's relayed activity, oldest first. */
  activity: string[]
  /** The child's own measured length, when its result carried one. */
  durationSeconds?: number
  goal: string
  /** Set when another agent of the list started this one. */
  helper?: { depth: number; parentId: string }
  id: string
  /** The child's own session id, when it reported one — opens its watch window. */
  sessionId?: string
  status: WorkTaskStatus
  /** The answer or error itself, when `activity` ends with a notice after it. */
  result?: string
  /** A subagent at work that takes instructions and a stop, by its `id`. */
  steerable?: boolean
  /** The latest tool call, as a line of text. */
  step?: string
  /** Its tool calls over time; without it the row has no line. */
  trace?: AgentTrace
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

/** The first line of an answer, without its Markdown marks: what a finished task's row says. Names and signs stay. */
export function headline(text: string | undefined): string {
  const line = text?.split('\n').find(candidate => /[\p{L}\p{N}]/u.test(candidate) && !/^\s*(```|~~~)/.test(candidate))

  return (line ?? '')
    .replace(/^\s*(?:(?:#{1,6}|[>*+-])\s+)+/, '')
    .replace(/`([^`]+)`|\*\*(\S(?:.*?\S)?)\*\*/g, (_, code, strong) => code ?? strong)
    .trim()
}

/** Minutes of silence of a working task, 0 while it is being heard from. */
function useQuietMs(heardAt: null | number): number {
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    if (heardAt === null) {
      return
    }

    const wait = Math.max(0, heardAt + QUIET_AFTER_MS - Date.now())
    let interval: ReturnType<typeof setInterval> | undefined

    const timeout = setTimeout(() => {
      setNow(Date.now())
      interval = setInterval(() => setNow(Date.now()), 60_000)
    }, wait)

    return () => {
      clearTimeout(timeout)
      clearInterval(interval)
    }
  }, [heardAt])

  const quiet = heardAt === null ? 0 : now - heardAt

  return quiet >= QUIET_AFTER_MS ? quiet : 0
}

/** What an opened row offers: an instruction or a stop while its agent works, and the agent's own chat. */
function TaskActions({ openSession, task }: { openSession?: () => void; task: WorkTaskRowModel }): ReactNode {
  const { t } = useI18n()
  const [draft, setDraft] = useState('')
  const runtimeId = useStore(useSessionView().$runtimeId)
  const controls = task.steerable && runtimeId

  if (!controls && !openSession) {
    return null
  }

  return (
    <div className="work-task-actions" data-slot="aui_work-task-actions">
      {controls && <SubagentControls sessionId={controls} setText={setDraft} subagentId={task.id} text={draft} />}
      {openSession && (
        <Button onClick={openSession} size="xs" type="button" variant="secondary">
          {t.assistant.tool.delegateOpenChat}
          <ArrowUpRight aria-hidden />
        </Button>
      )}
    </div>
  )
}

interface HelperState {
  /** When the last of them finished. */
  endedAt: number
  working: boolean
}

/** What the row says on the right: the latest step, or how it ended. */
function useTaskDetail(task: WorkTaskRowModel, helpers: HelperState | undefined, t: Translations) {
  const working = task.status === 'checking'
  const heardAt = working && !helpers?.working ? task.trace?.heardAt : undefined
  const quietMs = useQuietMs(heardAt === undefined ? null : Math.max(heardAt, helpers?.endedAt ?? 0))

  if (!working) {
    return { detail: headline(task.result ?? task.activity.at(-1)), quiet: false }
  }

  if (helpers?.working) {
    return { detail: t.assistant.tool.delegateHelpersWorking, quiet: false }
  }

  return quietMs
    ? { detail: t.assistant.tool.delegateQuiet(formatDurationSeconds(quietMs / 1000)), quiet: true }
    : { detail: task.step ?? '', quiet: false }
}

/** What all agents below each row are up to. A helper is listed after the agent that started it, so last to first. */
function helperStates(tasks: readonly WorkTaskRowModel[]): Map<string, HelperState> {
  const states = new Map<string, HelperState>()

  for (const task of tasks.toReversed()) {
    if (task.helper) {
      const below = states.get(task.id)
      const known = states.get(task.helper.parentId)
      const working = task.status === 'checking' || task.status === 'queued'

      states.set(task.helper.parentId, {
        endedAt: Math.max(known?.endedAt ?? 0, below?.endedAt ?? 0, task.trace?.endedAt ?? 0),
        working: working || (known?.working ?? false) || (below?.working ?? false)
      })
    }
  }

  return states
}

/** One named task: its name, its live line, and what it is doing or how it ended. Its activity folds underneath. */
export const WorkTaskRow = memo(function WorkTaskRow({
  helpers,
  task
}: {
  /** The agents below this one: while any works, its own silence is waiting. */
  helpers?: HelperState
  task: WorkTaskRowModel
}): ReactNode {
  const view = useSessionView()
  const { t } = useI18n()
  const copy = t.assistant.thread.work
  const [open, setOpen] = useState(false)
  const hasActivity = task.activity.length > 0
  const sessionId = task.sessionId
  const toggleOpen = useCallback(() => setOpen(current => !current), [])
  const openSession = useCallback(() => {
    if (sessionId) {
      void openSessionInNewWindow(sessionId, { watch: true, parentSessionId: view.$storedId.get() })
    }
  }, [sessionId, view])
  const { detail, quiet } = useTaskDetail(task, helpers, t)
  // The latest step or the result already says "working" or "done"; anything else is said in its own word.
  const wordShown = !detail || (task.status !== 'checking' && task.status !== 'complete')

  return (
    <li data-slot="aui_work-task" data-task-id={task.id}>
      <div
        className="work-task-row"
        data-conversation-scaffold=""
        data-helper={task.helper ? '' : undefined}
        style={task.helper ? ({ '--work-task-depth': task.helper.depth } as CSSProperties) : undefined}
      >
        <div className="work-task-name" title={task.goal}>
          <ScaffoldRow onToggle={hasActivity || task.steerable || sessionId ? toggleOpen : undefined} open={open}>
            <span className={cn(SCAFFOLD_LABEL_CLASS, 'truncate')}>{task.goal}</span>
          </ScaffoldRow>
        </div>
        <span aria-hidden className="work-task-lane" data-trace-lane={task.id} />
        <div className="work-task-detail">
          <span
            aria-live="polite"
            className={cn(SCAFFOLD_META_CLASS, STATUS_CLASS[task.status], !wordShown && 'sr-only')}
            data-slot="aui_work-task-status"
            data-status={task.status}
            role="status"
          >
            {STATUS_LABEL[task.status](t)}
          </span>
          {detail && (
            <span
              className="work-task-detail-text"
              data-quiet={quiet ? '' : undefined}
              data-slot="aui_work-task-detail"
              data-status={task.status}
              title={detail}
            >
              {detail}
            </span>
          )}
          {!hasActivity && task.durationSeconds !== undefined && (
            <span className={SCAFFOLD_META_CLASS}>{formatDurationSeconds(task.durationSeconds)}</span>
          )}
          {sessionId && (
            <button
              aria-label={copy.openTask(task.goal)}
              className="ms-auto inline-flex size-5 shrink-0 items-center justify-center rounded text-(--conversation-scaffold-meta) transition-colors hover:text-(--conversation-scaffold-text) focus-visible:text-(--conversation-scaffold-text) focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-(--ui-focus)"
              data-slot="aui_work-task-open"
              onClick={openSession}
              type="button"
            >
              <ArrowUpRight aria-hidden className="size-3" />
            </button>
          )}
        </div>
      </div>
      {open && <TaskActions openSession={sessionId ? openSession : undefined} task={task} />}
      {open && hasActivity && (
        <div className="grid min-w-0 gap-0.5" data-slot="aui_work-task-activity">
          {task.activity.map((text, index) => (
            <p
              className={cn(SCAFFOLD_LABEL_CLASS, 'text-(--conversation-scaffold-meta)')}
              key={`${task.id}:activity:${index}`}
            >
              {text}
              {index === task.activity.length - 1 && task.durationSeconds !== undefined
                ? ` · ${formatDurationSeconds(task.durationSeconds)}`
                : ''}
            </p>
          ))}
        </div>
      )}
    </li>
  )
})

/** A run of delegated children, in dispatch order. A settled row keeps its place, its line and its result. */
export const WorkTaskList = memo(function WorkTaskList({ tasks }: { tasks: readonly WorkTaskRowModel[] }): ReactNode {
  const traced = tasks.some(task => task.trace)

  const rows = useMemo(
    () =>
      tasks.map(task => ({
        failed: task.status === 'failed',
        id: task.id,
        parentId: task.helper?.parentId,
        trace: task.trace
      })),
    [tasks]
  )

  const helpers = useMemo(() => helperStates(tasks), [tasks])

  return (
    <div className="work-task-frame">
      <ul
        className="relative grid min-w-0 grid-cols-[minmax(0,1fr)]"
        data-slot="aui_work-task-list"
        data-traced={traced ? '' : undefined}
      >
        {tasks.map(task => (
          <WorkTaskRow helpers={helpers.get(task.id)} key={task.id} task={task} />
        ))}
        {traced && <AgentTraceCanvas rows={rows} />}
      </ul>
    </div>
  )
})
