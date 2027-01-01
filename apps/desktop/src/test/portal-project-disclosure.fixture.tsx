import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/chat/sidebar/portal/portal-sidebar.css'

import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { PortalAgentProjects } from '@/app/chat/sidebar/portal/portal-agent-projects'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n'

import { makeSessionInfo } from './session-info'

const owner = { connectionId: 'fixture', profile: 'default' }
const agent = { ...owner, id: 'fixture-agent', gateway: 'fixture', label: 'Fixture agent' }
const project = { id: 'release-planning', name: 'Release planning', createdAt: 1 }
const chat = makeSessionInfo({ id: 'release-checklist', title: 'Release checklist' })

createRoot(document.getElementById('root')!).render(
  <I18nProvider configClient={null} initialLocale="en">
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <main className="portal-sidebar" style={{ width: '20rem', margin: '1rem', padding: '0.5rem' }}>
            <PortalAgentProjects
              agent={agent}
              allAgentSessionIds={[chat.id]}
              gatewayOpen={false}
              owner={owner}
              projects={[project]}
              renderChats={rows => rows.map(row => <div key={row.id}>{row.title}</div>)}
              searching={false}
              sessionsByProject={new Map([[project.id, [chat]]])}
            />
          </main>
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  </I18nProvider>
)
