/**
 * The sidebar's real Pinned section, its list and its drag strip, between a Group chats and an Agents
 * section of plain rows (webapp-portal-sidebar-agents-floor.spec.ts).
 *
 * `window.setPins(count)` sets the number of pinned chats; 0 takes the section away.
 */

import '@/app/redesign/tokens/index.css'
import '@/styles.css'
import '@/app/chat/sidebar/portal/portal-sidebar.css'

import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { SimplifiedPinnedSessions } from '@/app/chat/sidebar/simplified-pinned-sessions'
import { sessionRowKey } from '@/app/chat/sidebar/simplified-session-identity'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { FadeScroll } from '@/components/ui/fade-scroll'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n'
import { $portalPinnedSectionHeight } from '@/store/agent-sidebar-preferences'

import { makeSessionInfo } from './session-info'

const noop = () => {}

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
              <Rows count={7} maxHeight="12rem" slot="group-chats-section" />
              <Rows count={40} maxHeight="none" slot="agent-section" />
            </div>
          </RootTooltipProvider>
        </I18nProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

createRoot(document.getElementById('root')!).render(<Harness />)
document.body.dataset.ready = ''
