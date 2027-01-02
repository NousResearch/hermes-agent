/** What the board says about a ready card nobody is assigned to: the next free agent of the board's pool takes
 *  it, none of them fits it, it never runs (no pool), or an older gateway that does not say which. */

import { cn, Codicon, Tip } from '@hermes/plugin-sdk'
import { useContext } from 'react'

import { type KanbanTask, SEVERITY_TONE } from './types'
import { BoardPool, Callout, useDefaultAssignee, useKanban } from './ui'

/** What happens to a ready card nobody is named on; null when that is not this card's situation. */
function useOpenCard(task?: KanbanTask): 'never' | 'noFit' | 'pool' | 'unknown' | null {
  const pool = useContext(BoardPool)
  const fallback = useDefaultAssignee()

  if (!task || task.status !== 'ready' || task.assignee || fallback) {
    return null
  }

  if (pool) {
    return pool.no_fit.includes(task.id) ? 'noFit' : 'pool'
  }

  return pool === null ? 'never' : 'unknown'
}

const useAgents = () => useContext(BoardPool)?.members.join(', ') ?? ''

export function OpenCardChip({ task }: { task: KanbanTask }) {
  const k = useKanban()
  const agents = useAgents()
  const open = useOpenCard(task)

  if (!open) {
    return null
  }

  return (
    <Tip label={k.openCard[open].tip(agents)}>
      <span
        className={cn(
          'inline-flex shrink-0 cursor-help items-center gap-1',
          (open === 'never' || open === 'noFit') && 'text-ds-warning'
        )}
      >
        <Codicon name={open === 'pool' ? 'organization' : 'debug-disconnect'} size="0.7rem" />
        {k.openCard[open].chip}
      </span>
    </Tip>
  )
}

export function OpenCardCallout({ task }: { task: KanbanTask }) {
  const k = useKanban()
  const agents = useAgents()
  const open = useOpenCard(task)

  if (!open) {
    return null
  }

  return (
    <Callout
      icon={open === 'pool' ? 'organization' : 'warning'}
      title={k.openCard[open].title}
      tone={open === 'pool' ? 'var(--ui-text-secondary)' : SEVERITY_TONE.warning}
    >
      <p className="text-[0.6875rem] leading-relaxed text-(--ui-text-secondary)">{k.openCard[open].body(agents)}</p>
    </Callout>
  )
}

/** The "no assignee" choice of the new-task dialog. */
export function UnassignedOption() {
  const k = useKanban()
  const pool = useContext(BoardPool)

  return pool ? k.poolOption : pool === null ? k.parkedOption : k.unassigned
}
