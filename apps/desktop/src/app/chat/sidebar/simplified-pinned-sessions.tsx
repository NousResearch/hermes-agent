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
  const pinsOpen = useStore($portalPinnedSectionOpen)

  return (
    <section
      aria-label={t.sidebar.pinned}
      className="portal-section"
      data-open={pinsOpen}
      data-session-pin-drop=""
      data-slot="pinned-section"
    >
      <PortalSectionHeader
        label={t.sidebar.pinned}
        onToggle={() => {
          recordIaAction(pinsOpen ? 'ia.section.pinned_collapsed' : 'ia.section.pinned_expanded')
          $portalPinnedSectionOpen.set(!pinsOpen)
        }}
        open={pinsOpen}
      />
      {pinsOpen && (
        <FadeScroll className="portal-section-scroll" maxHeight="none">
          <FocusedSessionList {...props} showAgent />
        </FadeScroll>
      )}
    </section>
  )
}

/** Active and Working (the attention-first sidebar): Pinned's two-line list without its drop target
 *  or hand order, under a caption that folds it away and then counts what it holds. Drawn only
 *  while it holds rows. */
export function SimplifiedSessionSection({
  label,
  open,
  slot,
  ...props
}: ComponentProps<typeof FocusedSessionList> & {
  label: string
  open: typeof $portalPinnedSectionOpen
  slot: string
}) {
  const isOpen = useStore(open)

  if (props.sessions.length === 0) {
    return null
  }

  return (
    <section aria-label={label} className="portal-section" data-open={isOpen} data-slot={slot}>
      <PortalSectionHeader
        count={isOpen ? undefined : props.sessions.length}
        label={label}
        onToggle={() => open.set(!isOpen)}
        open={isOpen}
      />
      {isOpen && (
        <FadeScroll className="portal-section-scroll" maxHeight="none">
          <FocusedSessionList {...props} showAgent />
        </FadeScroll>
      )}
    </section>
  )
}
