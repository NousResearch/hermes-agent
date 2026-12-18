import { closestCenter, DndContext, type DragEndEvent, PointerSensor, useSensor, useSensors } from '@dnd-kit/core'
import { SortableContext, useSortable, verticalListSortingStrategy } from '@dnd-kit/sortable'
import { type KeyboardEvent, useCallback, useEffect, useRef, useState } from 'react'

import { StatusSection } from '@/components/chat/status-section'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $gatewayState } from '@/store/session'

import {
  conflictView,
  moveRank,
  moveVisible,
  type RankedGoal,
  type RankView,
  readRank,
  visibleGoals,
  withOrder
} from './goal-priority'

type Notice = 'failed' | 'reloaded' | null

/** The sibling group of `goalId`, with an optimistic `move`. A move sends the order it was made
 *  from; a refusal paints the fresh group the store returned (titles edited elsewhere included),
 *  any other failure reloads, and only when that reload fails too is the old ORDER put back over
 *  the rows held now. One move at a time; focus, reconnect and a new goal re-read. */
export function useGoalPriority(storedSessionId: string, goalId: null | string) {
  const [view, setView] = useState<null | RankView>(null)
  const [notice, setNotice] = useState<Notice>(null)
  const pending = useRef(false)
  const generation = useRef(0)

  useEffect(() => {
    if (!goalId) {
      return
    }

    let live = true
    const generations = generation

    const load = () => {
      if (pending.current) {
        return
      }

      const token = ++generation.current

      readRank(storedSessionId, goalId).then(
        next => live && token === generation.current && setView(next),
        () => undefined
      )
    }

    load()
    window.addEventListener('focus', load)

    const unlisten = $gatewayState.listen((next, previous) => {
      if (next === 'open' && previous !== 'open') {
        load()
      }
    })

    return () => {
      live = false
      generations.current++
      window.removeEventListener('focus', load)
      unlisten()
    }
  }, [goalId, storedSessionId])

  const move = useCallback(
    (id: string, to: number) => {
      if (!view || !goalId || pending.current) {
        return
      }

      const planned = moveVisible(view, id, to)

      if (!planned) {
        return
      }

      const loadedOrder = view.goals.map(goal => goal.id)
      const token = ++generation.current
      pending.current = true
      setNotice(null)
      setView(planned.next)

      const settle = (next: (current: null | RankView) => null | RankView, why: Notice) => {
        pending.current = false

        if (token === generation.current) {
          setView(next)
          setNotice(why)
        }
      }

      moveRank(storedSessionId, id, planned.position, loadedOrder).then(
        saved => settle(() => saved, null),
        error => {
          const fresh = conflictView(error)

          if (fresh) {
            settle(() => fresh, 'reloaded')

            return
          }

          readRank(storedSessionId, goalId).then(
            reloaded => settle(() => reloaded, 'failed'),
            () => settle(current => (current ? withOrder(current, loadedOrder) : current), 'failed')
          )
        }
      )
    },
    [goalId, storedSessionId, view]
  )

  return { move, notice, view }
}

interface GoalPrioritySectionProps {
  /** Goals this chat is linked to: marked in the list. */
  linkedGoalIds: string[]
  storedSessionId: string
}

export function GoalPrioritySection({ linkedGoalIds, storedSessionId }: GoalPrioritySectionProps) {
  const { t } = useI18n()
  const copy = t.relatedChats
  const { move, notice, view } = useGoalPriority(storedSessionId, linkedGoalIds[0] ?? null)
  const sensors = useSensors(useSensor(PointerSensor, { activationConstraint: { distance: 4 } }))
  const shown = view ? visibleGoals(view) : []

  if (!view || shown.length < 2) {
    return null
  }

  const moveBy = (id: string, to: number) => {
    move(id, to)
    // Keyboard focus follows the moved row to its new place once React has painted it.
    requestAnimationFrame(() => document.querySelector<HTMLElement>(`[data-goal-rank="${CSS.escape(id)}"]`)?.focus())
  }

  const onKeyDown = (event: KeyboardEvent, index: number, id: string) => {
    if (!event.altKey) {
      return
    }

    const to = { ArrowDown: index + 1, ArrowUp: index - 1, End: shown.length - 1, Home: 0 }[event.key]

    if (to !== undefined) {
      event.preventDefault()
      moveBy(id, to)
    }
  }

  const onDragEnd = ({ active, over }: DragEndEvent) => {
    const to = over ? shown.findIndex(goal => goal.id === over.id) : -1

    if (to >= 0) {
      moveBy(String(active.id), to)
    }
  }

  return (
    <StatusSection
      defaultCollapsed={false}
      icon={<Codicon name="list-ordered" size="0.85rem" />}
      label={copy.priorityLabel(view.parent_title || copy.priorityTopLevel)}
    >
      <DndContext collisionDetection={closestCenter} onDragEnd={onDragEnd} sensors={sensors}>
        <SortableContext items={shown.map(goal => goal.id)} strategy={verticalListSortingStrategy}>
          <div aria-label={copy.priorityHint} data-goal-priority="" role="list">
            {shown.map((goal, index) => (
              <PriorityRow
                count={shown.length}
                goal={goal}
                index={index}
                key={goal.id}
                linked={linkedGoalIds.includes(goal.id)}
                onKeyDown={onKeyDown}
              />
            ))}
          </div>
        </SortableContext>
      </DndContext>
      {notice && (
        <div className="px-1.5 py-1 text-muted-foreground" data-goal-priority-notice={notice} role="status">
          {notice === 'reloaded' ? copy.priorityReloaded : copy.priorityFailed}
        </div>
      )}
    </StatusSection>
  )
}

interface PriorityRowProps {
  count: number
  goal: RankedGoal
  index: number
  linked: boolean
  onKeyDown: (event: KeyboardEvent, index: number, id: string) => void
}

function PriorityRow({ count, goal, index, linked, onKeyDown }: PriorityRowProps) {
  const { t } = useI18n()
  const copy = t.relatedChats
  const { attributes, isDragging, listeners, setNodeRef, transform, transition } = useSortable({ id: goal.id })

  return (
    <div
      {...attributes}
      {...listeners}
      aria-label={copy.priorityRow(goal.title, index + 1, count)}
      className={cn(
        'status-row flex min-h-6 cursor-grab items-center gap-2 rounded-md px-1.5 py-1 outline-none hover:bg-(--ui-row-hover-background) focus-visible:bg-(--ui-row-hover-background)',
        isDragging && 'z-10 cursor-grabbing bg-(--ui-row-hover-background)'
      )}
      data-goal-rank={goal.id}
      onKeyDown={event => onKeyDown(event, index, goal.id)}
      ref={setNodeRef}
      role="listitem"
      style={{ transform: transform ? `translateY(${transform.y}px)` : undefined, transition }}
      tabIndex={0}
    >
      {/* The stack's rows are a 4-column grid (action, icon, content, actions): each part takes its slot,
          or the title lands in the narrow icon column and truncates to a letter. */}
      <span className="status-row-icon flex shrink-0 items-center justify-center text-muted-foreground tabular-nums">
        {index + 1}
      </span>
      <div className="status-row-content flex min-w-0 flex-1 items-center">
        <span className={cn('truncate', goal.status !== 'active' && 'text-muted-foreground')} data-goal-title="">
          {goal.title}
        </span>
        {linked && <span className="ml-1.5 shrink-0 text-muted-foreground/70">· {copy.thisChat}</span>}
      </div>
      <span className="status-row-actions flex shrink-0 items-center">
        <Codicon className="text-muted-foreground/50" name="gripper" size="0.8rem" />
      </span>
    </div>
  )
}
