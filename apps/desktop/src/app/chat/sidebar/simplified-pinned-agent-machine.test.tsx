// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $portalPinnedSectionOpen } from '@/store/agent-sidebar-preferences'
import { makeSessionInfo } from '@/test/session-info'

import { SimplifiedPinnedSessions } from './simplified-pinned-sessions'
import { sessionRowKey } from './simplified-session-identity'
import { sessionAgentLabeler, type SimplifiedAgent } from './use-simplified-agents'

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

function pinnedAgentText(
  agents: SimplifiedAgent[],
  sessions: ReturnType<typeof chat>[],
  ambiguousIds: ReadonlySet<string> = new Set()
) {
  render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedPinnedSessions
            agentLabel={sessionAgentLabeler(agents, 'laptop')}
            ambiguousIds={ambiguousIds}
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

  return [...window.document.querySelectorAll('[data-slot="pinned-section"] .portal-session-meta-agent')].map(
    node => node.textContent
  )
}

beforeEach(() => $portalPinnedSectionOpen.set(true))
afterEach(cleanup)

// HADESK-313: the same profile on two machines read "Hermes" on both pinned rows, so which agent a
// pinned chat belongs to could not be told apart.
it('names the machine of each pinned chat once the agents span several machines', () => {
  const agents = [agent('laptop', 'Laptop'), agent('server', 'Build server')]

  expect(pinnedAgentText(agents, [chat('a', 'laptop'), chat('b', 'server')])).toEqual([
    'Hermes · Laptop',
    'Hermes · Build server'
  ])
})

it('names a single machine’s agent as its card does, without the machine', () => {
  expect(pinnedAgentText([agent('laptop', 'Laptop', 'Coder')], [chat('a', 'laptop')])).toEqual(['Coder'])
})

it('keeps a single Cloud machine’s default agent named after its machine', () => {
  expect(pinnedAgentText([agent('spark', 'Spark', 'Spark')], [chat('a', 'spark')])).toEqual(['Spark'])
})

it('deduplicates when a machine’s default agent shares its machine name across multiple machines', () => {
  const agents = [agent('spark', 'Spark', 'Spark'), agent('atlas', 'Atlas', 'Atlas')]

  expect(pinnedAgentText(agents, [chat('a', 'spark'), chat('b', 'atlas')])).toEqual(['Spark', 'Atlas'])
})

it('describes each row by its agent and machine', () => {
  pinnedAgentText([agent('laptop', 'Laptop'), agent('server', 'Build server')], [chat('a', 'server')])

  const row = window.document.querySelector('.portal-session-open')!

  expect(window.document.getElementById(row.getAttribute('aria-describedby')!)?.textContent).toBe(
    'Hermes · Build server'
  )
})

// Hover clips the name on the row, so the menu is where a pointer reads it in full.
it.each([
  ['a full menu', new Set<string>()],
  ['a twin’s Unpin-only menu', new Set(['a'])]
])('names the agent and machine at the top of %s', async (_menu, ambiguousIds) => {
  pinnedAgentText([agent('laptop', 'Laptop'), agent('server', 'Build server')], [chat('a', 'server')], ambiguousIds)

  fireEvent.pointerDown(window.document.querySelector('.portal-row-action')!, { button: 0, pointerType: 'mouse' })

  expect((await screen.findByRole('menu')).firstElementChild?.textContent).toBe('Hermes · Build server')
})
