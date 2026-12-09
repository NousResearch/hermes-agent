import { type ReactNode, useMemo, useState } from 'react'

import { DisclosureCaret } from '@/components/ui/disclosure-caret'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { useI18n } from '@/i18n'
import { useSessionSlice } from '@/lib/use-session-slice'
import type { StatusGroup } from '@/store/composer-status'
import { $subagentsBySession } from '@/store/subagents'

export interface SimpleTasks {
  /** Hidden work running right now; 0 outside Simple, so the line is absent there. */
  count: number
  /** The line was pressed: the background/subagent groups show inline for this chat. */
  expanded: boolean
  /** A group's default fold: the line opening them means the user asked to see their rows. */
  groupCollapsed: (type: StatusGroup['type']) => boolean
  /** Subagent polling: while the group is on the shelf, or while the line counts subagents a
   *  missed completion event could otherwise strand. */
  pollSubagents: boolean
  runningBackground: number
  /** The shelf's visibility: the mode's answer, plus the execution groups while expanded. */
  showGroup: (type: StatusGroup['type']) => boolean
  toggle: () => void
}

interface SimpleTasksInput {
  actionSessionId: null | string
  allGroups: StatusGroup[]
  /** The stored conversation (else the runtime id) owns the expansion; see `sameChat`. */
  durableId: null | string
  /** The mode's answer for a group; Simple hides the background and subagent groups. */
  groupShown: (type: StatusGroup['type']) => boolean
  seededSubagents: boolean
  sessionId: null | string
  subagentSummary?: { activeCount: number }
}

interface ChatIdentity {
  durableId: null | string
  sessionId: null | string
}

/** The stored id decides once both sides have one; until then the runtime id does, so a new
 *  chat's first send (the stored id arriving under the same runtime) is still the same chat,
 *  while the rebind gap of a switch (old runtime, new stored id) is not. */
function sameChat(a: ChatIdentity, b: ChatIdentity) {
  if (a.durableId !== null && b.durableId !== null) {
    return a.durableId === b.durableId
  }

  return a.sessionId !== null && a.sessionId === b.sessionId
}

/** Simple keeps how Hermes executes off the shelf; while any of it runs, one line says so, and
 *  pressing it opens those groups in this stack (it never switches the window to Advanced). */
export function useSimpleTasks(input: SimpleTasksInput): SimpleTasks {
  const { actionSessionId, allGroups, durableId, groupShown, seededSubagents, sessionId, subagentSummary } = input
  const executionHidden = !groupShown('background')
  const liveSubagents = useSessionSlice($subagentsBySession, actionSessionId)
  const [expandedFor, setExpandedFor] = useState<ChatIdentity | null>(null)

  const runningBackground = allGroups
    .filter(group => group.type === 'background')
    .flatMap(group => group.items)
    .filter(item => item.state === 'running' && !item.placeholder).length

  // Counted the way the subagent group counts its rows: the live roster first, the stored
  // summary while the runtime slice is still empty after a switch.
  const liveSubagentCount = liveSubagents.filter(item => item.status === 'running' || item.status === 'queued').length
  const runningSubagents = liveSubagentCount || (seededSubagents ? (subagentSummary?.activeCount ?? 0) : 0)
  const count = executionHidden ? runningBackground + runningSubagents : 0
  const here = { durableId, sessionId }
  const expanded = count > 0 && expandedFor !== null && sameChat(expandedFor, here)

  // Open state belongs to one visit: leaving the chat or the work ending folds it, so a return
  // or the next run starts collapsed. The stored id arriving mid-run is recorded, not a leave.
  if (expandedFor !== null) {
    if (!expanded) {
      setExpandedFor(null)
    } else if (expandedFor.durableId !== durableId) {
      setExpandedFor(here)
    }
  }

  const showGroup = useMemo(() => (type: StatusGroup['type']) => groupShown(type) || expanded, [expanded, groupShown])

  return {
    count,
    expanded,
    groupCollapsed: type => type !== 'todo' && !expanded,
    pollSubagents: groupShown('subagent') || expanded || (executionHidden && runningSubagents > 0),
    runningBackground,
    showGroup,
    toggle: () => setExpandedFor(expanded ? null : here)
  }
}

/** The line sits where the execution groups sit (above them once expanded), else after the plan. */
export function insertTasksLine(sections: { key: string; node: ReactNode }[], tasks: SimpleTasks) {
  if (tasks.count === 0) {
    return
  }

  const line = {
    key: 'tasks-running',
    node: <TasksRunningLine count={tasks.count} expanded={tasks.expanded} onToggle={tasks.toggle} />
  }

  const at = sections.findIndex(section => section.key === 'subagent' || section.key === 'background')
  sections.splice(at === -1 ? sections.length : at, 0, line)
}

interface TasksRunningLineProps {
  count: number
  expanded: boolean
  onToggle: () => void
}

/** "2 tasks running": one quiet row styled like a status-section header. */
export function TasksRunningLine({ count, expanded, onToggle }: TasksRunningLineProps) {
  const { t } = useI18n()

  return (
    <div className="status-section-header flex items-center gap-1 pr-1" data-slot="status-tasks-running">
      <button
        aria-expanded={expanded}
        className="status-section-trigger flex min-w-0 flex-1 items-center gap-1.5 px-2 py-1 text-left text-xs font-normal text-muted-foreground/92 transition-colors hover:text-foreground/90"
        onClick={onToggle}
        type="button"
      >
        <DisclosureCaret className="shrink-0" open={expanded} size="1em" />
        {/* The count is the button's whole name; a "Running" status inside would read twice. */}
        <span aria-hidden="true" className="inline-flex">
          <GlyphSpinner className="text-[0.8rem] leading-none text-muted-foreground/80" spinner="braille" />
        </span>
        <span className="min-w-0 truncate">{t.statusStack.tasksRunning(count)}</span>
      </button>
    </div>
  )
}
