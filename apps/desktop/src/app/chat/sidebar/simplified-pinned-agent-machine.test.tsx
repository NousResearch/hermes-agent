// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $portalPinnedSectionOpen } from '@/store/agent-sidebar-preferences'
import { makeSessionInfo } from '@/test/session-info'

import { SimplifiedPinnedSessions } from './simplified-pinned-sessions'
import { sessionRowKey } from './simplified-session-identity'
import type { PinnedRowIdentity } from './simplified-session-list'
import { sessionAgentIdentity, type SimplifiedAgent } from './use-simplified-agents'

const noop = () => {}

const agent = (connectionId: string, gateway: string, label = 'Hermes'): SimplifiedAgent => ({
  connectionId,
  gateway,
  id: JSON.stringify([connectionId, 'default']),
  label,
  profile: 'default'
})

const chat = (id: string, connectionId: string) =>
  makeSessionInfo({ connection_id: connectionId, id, profile: 'default', title: `Chat ${id}` })

function pinnedSublines(
  agents: SimplifiedAgent[],
  sessions: ReturnType<typeof chat>[],
  project: PinnedRowIdentity['project'] = null
) {
  const agentOf = sessionAgentIdentity(agents, 'laptop')

  render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedPinnedSessions
            activeSessionId={null}
            ambiguousIds={new Set()}
            identity={row => ({ agent: agentOf(row), project })}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set(sessions.map(row => sessionRowKey(row)))}
            sessions={sessions}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )

  return [...window.document.querySelectorAll('[data-slot="pinned-section"] [data-slot="session-subline"]')].map(
    line => ({
      agent: line.querySelector('.portal-session-agent')?.getAttribute('aria-label'),
      project: line.querySelector('.portal-session-project')?.textContent ?? null,
      tag: line.querySelector('.new-session-tag')?.textContent
    })
  )
}

beforeEach(() => $portalPinnedSectionOpen.set(true))
afterEach(cleanup)

// HADESK-313: the same profile on two machines read "Hermes" on both pinned rows, so which agent a
// pinned chat belongs to could not be told apart.
it('names the machine of each pinned chat once the agents span several machines', () => {
  const agents = [agent('laptop', 'Laptop'), agent('server', 'Build server')]

  expect(pinnedSublines(agents, [chat('a', 'laptop'), chat('b', 'server')]).map(line => line.agent)).toEqual([
    'Agents: Hermes · Laptop',
    'Agents: Hermes · Build server'
  ])
})

// A pinned chat's second line names its project and tags its agent the way New chat does ("LOC").
it('puts the project and the New chat agent tag under the title, without the machine on one', () => {
  const project = { color: '#e05a4f', icon: 'globe', name: 'nous-account-service' }

  expect(pinnedSublines([agent('laptop', 'Laptop', 'Local Hermes')], [chat('a', 'laptop')], project)).toEqual([
    { agent: 'Agents: Local Hermes', project: 'nous-account-service', tag: 'LOC' }
  ])
})
