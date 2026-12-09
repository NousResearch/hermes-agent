import { useStore } from '@nanostores/react'
import { type ComponentProps, useState } from 'react'

import { FadeScroll } from '@/components/ui/fade-scroll'
import { useI18n } from '@/i18n'
import { $portalRecentSectionOpen } from '@/store/agent-sidebar-preferences'

import { PortalSectionHeader } from './portal/portal-section-header'
import { SimplifiedSessionList } from './simplified-session-list'

/** Shown chats before "Show more". */
const RECENT_CAP = 5

/** The selected agent's unpinned chats in one flat list, so they need no card expanded to be found.
 *  Drawn only while it holds rows (null otherwise); also the unpin target, like the Agents section. */
export function SimplifiedRecentSessions(props: Omit<ComponentProps<typeof SimplifiedSessionList>, 'cap'>) {
  const { t } = useI18n()
  const open = useStore($portalRecentSectionOpen)
  const [showAll, setShowAll] = useState(false)

  if (props.sessions.length === 0) {
    return null
  }

  return (
    <section
      aria-label={t.simplifiedAgents.recent}
      className="portal-section"
      data-open={open}
      data-session-unpin-drop=""
      data-slot="recent-section"
    >
      <PortalSectionHeader
        label={t.simplifiedAgents.recent}
        onToggle={() => $portalRecentSectionOpen.set(!open)}
        open={open}
      />
      {open && (
        <FadeScroll className="portal-section-scroll" maxHeight="none">
          <SimplifiedSessionList
            {...props}
            cap={{ limit: RECENT_CAP, showAll, onToggle: () => setShowAll(current => !current) }}
          />
        </FadeScroll>
      )}
    </section>
  )
}
