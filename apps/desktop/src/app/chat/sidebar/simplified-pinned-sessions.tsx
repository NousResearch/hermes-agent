import { useStore } from '@nanostores/react'
import type { ComponentProps } from 'react'

import { FadeScroll } from '@/components/ui/fade-scroll'
import { useI18n } from '@/i18n'
import { $portalPinnedSectionOpen } from '@/store/agent-sidebar-preferences'
import { recordIaAction } from '@/store/ia-metrics'

import { FocusedSessionList } from './focused-session-list'
import { PortalSectionHeader } from './portal/portal-section-header'

/** Pinned is drawn only while it holds rows (HADESK-132); an empty one is the sidebar's own drop
 *  shelf (see PortalPinnedShelf). */
export function SimplifiedPinnedSessions(props: ComponentProps<typeof FocusedSessionList>) {
  const { t } = useI18n()

  return (
    <SimplifiedSessionSection {...props} label={t.sidebar.pinned} open={$portalPinnedSectionOpen} slot="pinned-section" />
  )
}

export function SimplifiedSessionSection({
  label,
  open,
  slot,
  ...props
}: ComponentProps<typeof FocusedSessionList> & {
  label: string
  open: typeof $portalPinnedSectionOpen
  slot: 'active-section' | 'working-section' | 'pinned-section'
}) {
  const isOpen = useStore(open)
  const pinned = slot === 'pinned-section'

  if (!pinned && props.sessions.length === 0) {
    return null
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
        count={isOpen || pinned ? undefined : props.sessions.length}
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
          <FocusedSessionList {...props} showAgent={pinned} />
        </FadeScroll>
      )}
    </section>
  )
}
