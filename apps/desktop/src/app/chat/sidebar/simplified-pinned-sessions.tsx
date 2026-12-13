import { useStore } from '@nanostores/react'
import { type ComponentProps, useState } from 'react'

import { FadeScroll } from '@/components/ui/fade-scroll'
import { useI18n } from '@/i18n'
import { $portalPinnedSectionOpen } from '@/store/agent-sidebar-preferences'
import { recordIaAction } from '@/store/ia-metrics'
import { $sidebarOrdering } from '@/store/layout'
import { $sessionDotStateById } from '@/store/session-dot-state'

import { FocusedSessionList } from './focused-session-list'
import { usePortalAttentionCopy } from './portal/portal-attention-copy'
import { PortalSectionHeader } from './portal/portal-section-header'
import { sortPortalSessions } from './portal/portal-session-filter'

type ListProps = ComponentProps<typeof FocusedSessionList>

/** Keep the backlog out of sorting, selection subscriptions and row rendering until requested. */
function EarlierChats(props: ListProps) {
  const { earlier } = usePortalAttentionCopy()
  const [open, setOpen] = useState(false)

  return (
    <>
      <PortalSectionHeader count={props.sessions.length} label={earlier} onToggle={() => setOpen(!open)} open={open} />
      {open && <EarlierList {...props} />}
    </>
  )
}

function EarlierList(props: ListProps) {
  const ordering = useStore($sidebarOrdering)
  const dotStates = useStore($sessionDotStateById)

  return <FocusedSessionList {...props} sessions={sortPortalSessions(props.sessions, ordering, dotStates)} />
}

/** Pinned is drawn only while it holds rows (HADESK-132); an empty one is the sidebar's own drop
 *  shelf (see PortalPinnedShelf). */
export function SimplifiedPinnedSessions(props: ListProps) {
  const { t } = useI18n()

  return (
    <SimplifiedSessionSection {...props} label={t.sidebar.pinned} open={$portalPinnedSectionOpen} slot="pinned-section" />
  )
}

export function SimplifiedSessionSection({
  earlier,
  emptyLabel,
  label,
  open,
  slot,
  ...props
}: ListProps & {
  earlier?: ListProps['sessions']
  emptyLabel?: string
  label: string
  open: typeof $portalPinnedSectionOpen
  slot: 'active-section' | 'working-section' | 'pinned-section'
}) {
  const isOpen = useStore(open)
  const pinned = slot === 'pinned-section'

  const count = props.sessions.length + (earlier?.length ?? 0)
  if (!pinned && count === 0) {
    return emptyLabel ? (
      <p className="portal-sidebar-empty" role="status">
        {emptyLabel}
      </p>
    ) : null
  }

  return (
    <section
      aria-label={label}
      className="portal-section"
      data-open={isOpen}
      data-session-pin-drop={pinned ? '' : undefined}
      data-slot={slot}
    >
      <PortalSectionHeader
        count={isOpen || pinned ? undefined : count}
        label={label}
        onToggle={() => {
          if (pinned) {
            recordIaAction(isOpen ? 'ia.section.pinned_collapsed' : 'ia.section.pinned_expanded')
          }

          open.set(!isOpen)
        }}
        open={isOpen}
      />
      {isOpen && (
        <FadeScroll className="portal-section-scroll" maxHeight="none">
          {props.sessions.length > 0 && <FocusedSessionList {...props} showAgent={pinned} />}
          {earlier && earlier.length > 0 && <EarlierChats {...props} sessions={earlier} />}
        </FadeScroll>
      )}
    </section>
  )
}
