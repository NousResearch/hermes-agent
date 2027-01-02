/**
 * The sidebar's real Pinned section, its list and its drag strip, between a Group chats and an Agents
 * section of plain rows (webapp-portal-sidebar-agents-floor.spec.ts).
 *
 * `window.setPins(count)` sets the number of pinned chats; 0 takes the section away. `?groups` swaps
 * the plain Group chats rows for the real section, its own sash included.
 */

import '@/app/redesign/tokens/index.css'
import '@/styles.css'
import '@/app/chat/sidebar/portal/portal-sidebar.css'

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { PortalGroupChats } from '@/app/chat/sidebar/portal/portal-group-chats'
import { SimplifiedPinnedSessions } from '@/app/chat/sidebar/simplified-pinned-sessions'
import { sessionRowKey } from '@/app/chat/sidebar/simplified-session-identity'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { FadeScroll } from '@/components/ui/fade-scroll'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n'
import { $portalPinnedSectionHeight } from '@/store/agent-sidebar-preferences'

import { makeSessionInfo } from './session-info'

const noop = () => {}

/** The real Group chats section reads its rooms through the gateway query cache: nothing here fetches. */
const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Number.POSITIVE_INFINITY } } })
const REAL_GROUPS = new URLSearchParams(location.search).has('groups')
const GROUPS = { names: Array.from({ length: 12 }, (_, index) => `Team ${index}`), rooms: [] }

const chats = Array.from({ length: 80 }, (_, index) =>
  makeSessionInfo({ id: `chat-${index}`, profile: 'default', title: `Chat ${index}` })
)

const pinnedIds = new Set(chats.map(row => sessionRowKey(row)))

function Rows({ count, maxHeight, slot }: { count: number; maxHeight: string; slot: string }) {
  return (
    <section className="portal-section" data-open="true" data-slot={slot}>
      <div style={{ flex: 'none', height: 34 }} />
      <FadeScroll className="portal-section-scroll" maxHeight={maxHeight}>
        {Array.from({ length: count }, (_, index) => (
          <div className="portal-session-item" key={index} style={{ height: 36 }}>
            Chat
          </div>
        ))}
      </FadeScroll>
    </section>
  )
}

function Harness() {
  const [pins, setPins] = useState(0)

  Object.assign(window, { savedPinnedHeight: () => $portalPinnedSectionHeight.get(), setPins })

  return (
    <MemoryRouter>
      <StableNavigateProvider>
        <I18nProvider configClient={null} initialLocale="en">
          <RootTooltipProvider>
            <div className="portal-sidebar-sections" id="column">
              {pins > 0 && (
                <SimplifiedPinnedSessions
                  ambiguousIds={new Set()}
                  onArchiveSession={noop}
                  onBranchSession={noop}
                  onDeleteSession={noop}
                  onReorder={noop}
                  onResumeSession={noop}
                  onUpdate={noop}
                  pinnedIds={pinnedIds}
                  sessions={chats.slice(0, pins)}
                />
              )}
              {REAL_GROUPS ? (
                <PortalGroupChats matches={GROUPS} />
              ) : (
                <Rows count={7} maxHeight="12rem" slot="group-chats-section" />
              )}
              <Rows count={40} maxHeight="none" slot="agent-section" />
            </div>
          </RootTooltipProvider>
        </I18nProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

createRoot(document.getElementById('root')!).render(
  <QueryClientProvider client={client}>
    <Harness />
  </QueryClientProvider>
)
document.body.dataset.ready = ''
