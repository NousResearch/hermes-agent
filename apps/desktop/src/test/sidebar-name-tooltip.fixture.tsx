import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/redesign/portal-floating.css'
import '@/app/redesign/portal-shell.css'
import '@/app/chat/sidebar/portal/portal-sidebar.css'

import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { SimplifiedBotChatRow } from '@/app/chat/sidebar/simplified-bot-chat-row'
import { SimplifiedSessionList } from '@/app/chat/sidebar/simplified-session-list'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { Button } from '@/components/ui/button'
import { RootTooltipProvider, Tip } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n/context'
import { $sessions } from '@/store/session'
import { $shellChoice, installShellAttribute } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'

import { makeCwdSession } from './session-info'

// The real sidebar rows and stylesheets around made-up chats. The address picks the text direction (`dir`)
// and the window edge the sidebar stands at (`edge`).
const query = new URLSearchParams(window.location.search)
const noop = () => undefined

const agent = {
  connectionId: 'local',
  connectionKind: 'local' as const,
  gateway: 'This computer',
  id: 'garden',
  label: 'Garden planner for the allotment by the river',
  profile: 'garden',
  targetProfile: 'garden'
}

const sessions = [
  'Refactor the nightly export job so it streams rows',
  'Compare the two quotes for the new kitchen floor'
].map((title, index) =>
  makeCwdSession('/www/app', { connection_id: 'local', id: `chat-${index}`, profile: 'default', title })
)

$shellChoice.set(true)
installShellAttribute()
document.documentElement.dataset.portalSidebar = 'slim'
$sessions.set(sessions)

createRoot(document.getElementById('root')!).render(
  <I18nProvider>
    <ThemeProvider>
      <RootTooltipProvider>
        <MemoryRouter>
          <StableNavigateProvider>
            <div
              className="absolute top-20 w-[260px]"
              dir={query.get('dir') ?? 'ltr'}
              style={query.get('edge') === 'right' ? { right: 0 } : { left: 0 }}
            >
              <div className="portal-sidebar">
                <div className="portal-agent-heading" data-slot="agent-heading">
                  <SimplifiedBotChatRow agent={agent} />
                  <Tip label="New chat">
                    <Button aria-label="New chat" className="portal-agent-new" size="icon-xs" variant="ghost">
                      +
                    </Button>
                  </Tip>
                </div>
                <SimplifiedSessionList
                  activeSessionId={null}
                  ambiguousIds={new Set()}
                  onArchiveSession={noop}
                  onBranchSession={noop}
                  onDeleteSession={noop}
                  onResumeSession={noop}
                  onUpdate={noop}
                  pinnedIds={new Set()}
                  sessions={sessions}
                />
              </div>
            </div>
          </StableNavigateProvider>
        </MemoryRouter>
      </RootTooltipProvider>
    </ThemeProvider>
  </I18nProvider>
)
