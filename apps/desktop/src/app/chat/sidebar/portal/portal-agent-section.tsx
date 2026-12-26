import type { Dispatch, DragEvent, ReactNode, SetStateAction } from 'react'

import { ContextMenu, ContextMenuContent, ContextMenuItem, ContextMenuTrigger } from '@/components/ui/context-menu'
import { cn } from '@/lib/utils'
import { useBots } from '@/plugins/hermes-bots/i18n'
import { BOT_SECTION_DRAG_MIME, moveBotSection, reorderBotSection } from '@/plugins/hermes-bots/user-sections'
import { reorderDropEdge } from '@/store/portal-agent-order'

import { PortalSectionHeader } from './portal-section-header'

/** The section heading in flight and the section it would land on, shared by every section the
 *  list draws so a drag can leave one and drop on another. */
export interface SectionDragState {
  dragging: null | string
  dropTarget: null | string
  setDragging: Dispatch<SetStateAction<null | string>>
  setDropTarget: Dispatch<SetStateAction<null | string>>
}

interface PortalAgentSectionProps {
  children: ReactNode
  count: number
  /** The list's own lifted-row class, so a dragged section reads like a dragged card. */
  draggingClassName: string
  label: string
  onToggle?: () => void
  open: boolean
  /** Every section id, in the one stored order (shared with the classic Bots pane). */
  order: readonly string[]
  /** False while a search narrows the list: reordering waits for the whole list. */
  reorderable: boolean
  /** Null for Unassigned, which is whatever is left over: no record, never moved. */
  sectionId: null | string
  state: SectionDragState
}

/** A Bot Mode section inside a machine: its caption, then its agents. A named section's heading is a
 *  drag handle (drop it on another section to take that slot) with a right-click Move up / down. */
export function PortalAgentSection({
  children,
  count,
  draggingClassName,
  label,
  onToggle,
  open,
  order,
  reorderable,
  sectionId,
  state
}: PortalAgentSectionProps) {
  const b = useBots()
  const movable = reorderable && sectionId !== null && order.length > 1
  const dragging = movable && state.dragging === sectionId
  // The insertion line: the edge of this section the dragged one would land on (never an outline,
  // which reads as dropping INTO the section).
  const dropEdge =
    movable && sectionId && state.dragging && state.dropTarget === sectionId && !dragging
      ? reorderDropEdge(order, state.dragging, sectionId)
      : undefined
  const takes = (event: DragEvent<HTMLDivElement>) =>
    movable && Boolean(state.dragging) && !dragging && event.dataTransfer.types.includes(BOT_SECTION_DRAG_MIME)

  const endDrag = () => {
    state.setDragging(null)
    state.setDropTarget(null)
  }

  const header = (
    <PortalSectionHeader
      count={count}
      {...(movable && sectionId
        ? {
            draggable: true,
            onDragEnd: endDrag,
            onDragStart: (event: DragEvent<HTMLDivElement>) => {
              event.stopPropagation()
              event.dataTransfer.effectAllowed = 'move'
              event.dataTransfer.setData(BOT_SECTION_DRAG_MIME, sectionId)
              state.setDragging(sectionId)
            }
          }
        : {})}
      label={label}
      onToggle={onToggle}
      open={open}
    />
  )

  return (
    <div
      aria-label={label}
      className={cn('portal-agent-section', dragging && draggingClassName)}
      data-drop-edge={dropEdge}
      data-open={open}
      onDragLeave={event => {
        if (movable && !event.currentTarget.contains(event.relatedTarget as Node | null)) {
          state.setDropTarget(current => (current === sectionId ? null : current))
        }
      }}
      onDragOver={event => {
        if (!takes(event)) {
          return
        }

        event.preventDefault()
        event.stopPropagation()
        event.dataTransfer.dropEffect = 'move'
        state.setDropTarget(sectionId)
      }}
      onDrop={event => {
        if (!takes(event) || !state.dragging || !sectionId) {
          return
        }

        event.preventDefault()
        event.stopPropagation()
        reorderBotSection(state.dragging, sectionId)
        endDrag()
      }}
      role="group"
    >
      {movable && sectionId ? (
        <ContextMenu>
          <ContextMenuTrigger asChild>{header}</ContextMenuTrigger>
          <ContextMenuContent className="portal-agent-menu">
            <ContextMenuItem disabled={order.indexOf(sectionId) <= 0} onSelect={() => moveBotSection(sectionId, -1)}>
              {b.sections.moveUp}
            </ContextMenuItem>
            <ContextMenuItem
              disabled={order.indexOf(sectionId) >= order.length - 1}
              onSelect={() => moveBotSection(sectionId, 1)}
            >
              {b.sections.moveDown}
            </ContextMenuItem>
          </ContextMenuContent>
        </ContextMenu>
      ) : (
        header
      )}
      {children}
    </div>
  )
}
