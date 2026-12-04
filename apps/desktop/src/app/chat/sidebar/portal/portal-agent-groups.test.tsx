import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { newAgentTarget } from '@/app/agent-settings/new-agent-button'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { $botMeta, $lastRoster } from '@/plugins/hermes-bots/data'
import { botsText } from '@/plugins/hermes-bots/i18n'
import { rosterSectionRenderers } from '@/plugins/hermes-bots/roster-pane-sections'
import { $botSections } from '@/plugins/hermes-bots/user-sections'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'
import { stubMenuDomApis } from '@/test/jsdom'

import type * as BotChatRow from '../simplified-bot-chat-row'
import { agentKey, type SimplifiedAgent } from '../use-simplified-agents'

import { useNewAgentOffers } from './new-agent-offers'
import { PortalAgentGroups } from './portal-agent-groups'

// Bot Mode loaded; its Screen row stands in as a marker, so mounting it (which reads a status) shows.
vi.mock('../simplified-bot-chat-row', async original => ({
  ...(await original<typeof BotChatRow>()),
  useBotModeLoaded: () => true
}))
vi.mock('./portal-agent-screen', () => ({
  AgentScreenRow: ({ agent }: { agent: SimplifiedAgent }) => <i data-agent={agent.profile} data-testid="screen-row" />
}))

const agent = (connectionId: string, profile: string, gateway: string): SimplifiedAgent => ({
  connectionId,
  gateway,
  id: JSON.stringify([connectionId, profile]),
  label: profile,
  profile
})

const source = (connectionId: string) => ({ connectionId, reachable: true })
const installed = (connectionId: string, profile: string) => ({ connectionId, profile })
const onNewAgent = vi.fn()

/** Studio is this window's machine; Lab box is another. */
function Groups(props: Omit<Parameters<typeof PortalAgentGroups>[0], 'newAgent'>) {
  return <PortalAgentGroups {...props} newAgent={useNewAgentOffers(props.agents)} />
}

function mount(agents: SimplifiedAgent[], expanded: Record<string, boolean> = {}, onToggle = () => {}) {
  return render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <Groups
            agents={{ agents, owner: 'studio', sessionsByAgent: new Map() }}
            allSessions={[]}
            expanded={expanded}
            onNewAgent={onNewAgent}
            onOpenAgent={() => {}}
            onResumeSession={() => {}}
            onToggle={onToggle}
            pending={null}
            query=""
            renderSessions={() => null}
            scrollRef={{ current: null }}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

const newAgentOn = (machine: string) =>
  screen.getByRole('button', { name: new RegExp(`^${en.profiles.newProfile}.*: ${machine}$`) })

beforeEach(() => {
  stubMenuDomApis()
  onNewAgent.mockReset()
  $gatewayState.set('open')
  $connection.set({ connectionId: 'studio' } as never)
  $fleetRoster.set({
    agents: [installed('studio', 'default'), installed('lab', 'ops')],
    sources: [source('studio'), source('lab')]
  } as never)
})

afterEach(() => {
  cleanup()
  $fleetRoster.set(null)
  $profiles.set([])
  $connection.set(null)
  $gatewayState.set('idle')
  $apiRequestScope.set({ connectionId: null, profile: null })
})

it('gives every machine its own New agent, each for its own machine', () => {
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])

  fireEvent.click(newAgentOn('Lab box'))
  expect(onNewAgent).toHaveBeenLastCalledWith({ connectionId: 'lab', profile: 'ops' })

  fireEvent.click(newAgentOn('Studio'))
  expect(onNewAgent).toHaveBeenLastCalledWith({ connectionId: 'studio', profile: 'default' })
})

it('makes the agent on the row’s machine while another machine’s agent is in front', () => {
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])
  // An agent of Lab box in front: requests are scoped to it.
  $apiRequestScope.set({ connectionId: 'lab', profile: 'ops' })

  fireEvent.click(newAgentOn('Studio'))

  expect(newAgentTarget(onNewAgent.mock.lastCall?.[0]).owner).toEqual({ connectionId: 'studio', profile: 'default' })
})

it('borrows only an installed agent of the machine, and waits where it knows none', () => {
  // Lab box is listed for a chat of a profile it no longer has; its roster names another.
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'aaa-gone', 'Lab box')])
  fireEvent.click(newAgentOn('Lab box'))
  expect(onNewAgent).toHaveBeenLastCalledWith({ connectionId: 'lab', profile: 'ops' })

  cleanup()
  onNewAgent.mockReset()
  $fleetRoster.set({ agents: [installed('studio', 'default')], sources: [source('studio'), source('lab')] } as never)
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'aaa-gone', 'Lab box')])
  fireEvent.click(newAgentOn('Lab box'))

  expect(newAgentOn('Lab box').getAttribute('aria-disabled')).toBe('true')
  expect(onNewAgent).not.toHaveBeenCalled()
})

it('passes over an agent the machine lists but does not serve', () => {
  $fleetRoster.set({
    agents: [{ ...installed('lab', 'default'), reachable: false }, installed('lab', 'ops'), installed('studio', 'default')],
    sources: [source('studio'), source('lab')]
  } as never)
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])

  fireEvent.click(newAgentOn('Lab box'))

  expect(onNewAgent).toHaveBeenLastCalledWith({ connectionId: 'lab', profile: 'ops' })
})

it('reads this window’s own machine from its profile list where there is no roster', () => {
  $fleetRoster.set(null)
  $profiles.set([{ name: 'default' }] as never)
  mount([agent('studio', 'default', 'Studio')])

  fireEvent.click(newAgentOn('Studio'))

  expect(onNewAgent).toHaveBeenLastCalledWith({ connectionId: 'studio', profile: 'default' })
})

it('reads a live Screen only for the agents of this window’s machine', () => {
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])

  expect(screen.getAllByTestId('screen-row').map(row => row.dataset.agent)).toEqual(['default'])
})

it('keeps that to the machine the list was read from while another machine’s agent is in front', () => {
  // Lab box is the active connection; the list's owner, Studio, is still whose agents are listed here.
  $connection.set({ connectionId: 'lab' } as never)
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])

  expect(screen.getAllByTestId('screen-row').map(row => row.dataset.agent)).toEqual(['default'])
})

it('reads no Screen for an agent whose card is folded', () => {
  const studio = agent('studio', 'default', 'Studio')
  mount([studio], { [agentKey(studio)]: false })

  expect(screen.queryByTestId('screen-row')).toBeNull()
})

it('HADESK-234: shows Loading… instead of No chats yet while a secondary gateway is hydrating its sessions', async () => {
  const { clearSecondaryConnectionsHydrating, markSecondaryConnectionsHydrating } = await import(
    '@/store/gateway-kept-routes'
  )
  markSecondaryConnectionsHydrating(['lab'])

  try {
    mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])
    expect(screen.getByText('Loading…')).toBeTruthy()
    expect(screen.getAllByText('No chats yet')).toHaveLength(1)
  } finally {
    clearSecondaryConnectionsHydrating()
  }
})

describe('Bot Mode roster sections', () => {
  const filed = (connectionId: string, profile: string, sectionId: string) => ({
    [`${connectionId}::${profile}`]: { sectionId }
  })

  /** Each section heading inside a machine with the agents under it, in render order. */
  const sectionsShown = () =>
    [...document.querySelectorAll<HTMLElement>('.portal-agent-section')].map(section => [
      section.getAttribute('aria-label'),
      ...[...section.querySelectorAll('[data-slot="agent-group"]')].map(card => card.getAttribute('aria-label'))
    ])

  afterEach(() => {
    $botSections.set([])
    $botMeta.set({})
  })

  it('groups a machine’s agents under its sections in their stored order, unfiled last, and folds one', () => {
    $botSections.set([
      { id: 'w', name: 'Writing' },
      { id: 'r', name: 'Research' }
    ])
    $botMeta.set({ ...filed('studio', 'research', 'r'), ...filed('studio', 'drafts', 'w') })
    const agents = [
      agent('studio', 'default', 'Studio'),
      agent('studio', 'drafts', 'Studio'),
      agent('studio', 'research', 'Studio'),
      agent('lab', 'ops', 'Lab box')
    ]
    const onToggle = vi.fn()

    mount(agents, { [JSON.stringify(['section', 'studio', 'r'])]: false }, onToggle)

    expect(sectionsShown()).toEqual([
      ['Writing', 'drafts · Studio'],
      ['Research'],
      // The Bots plugin's own "Unassigned" label (its locale bundle is not registered here).
      [expect.stringMatching(/unassigned/i), 'default · Studio']
    ])
    // Lab box files nothing: its agents stay a plain list, with no lone Unassigned heading.
    expect(screen.getByRole('group', { name: 'ops · Lab box' }).closest('.portal-agent-section')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Research' }))
    expect(onToggle).toHaveBeenCalledWith(JSON.stringify(['section', 'studio', 'r']), false)
  })

  it('files the window machine’s agents by its own unscoped roster rows when there is no fleet union', () => {
    // A single named connection: the profile list and the roster rows come from `studio`, unscoped.
    $apiRequestScope.set({ connectionId: 'studio', profile: 'default' })
    $lastRoster.set([{ name: 'drafts' }, { name: 'default' }])
    $botMeta.set({ drafts: { sectionId: 'w' } })
    $botSections.set([{ id: 'w', name: 'Writing' }])

    // The classic pane, rendered, files the same rows the same way.
    const { renderUserSections } = rosterSectionRenderers({
      allMeta: $botMeta.get(),
      b: botsText(),
      dragging: null,
      groupRooms: {},
      renderBotRow: bot => <i key={bot.name}>{bot.name}</i>,
      renderGroupRow: () => null,
      roster: $lastRoster.get(),
      rosterSectionCollapsed: () => false,
      setSectionDialog: () => {},
      sortedGroupRows: [],
      toggleRosterSection: () => {},
      userSections: $botSections.get()
    })
    const classic = render(
      <RootTooltipProvider>{renderUserSections($lastRoster.get().map(bot => ({ bot })))}</RootTooltipProvider>
    )
    expect(
      [...classic.container.querySelectorAll('[data-slot="bots-section"]')].map(block =>
        [...block.querySelectorAll('i')].map(row => row.textContent)
      )
    ).toEqual([['drafts'], ['default']])
    classic.unmount()
    mount([agent('studio', 'default', 'Studio'), agent('studio', 'drafts', 'Studio'), agent('lab', 'drafts', 'Lab box')])

    expect(sectionsShown()).toEqual([
      ['Writing', 'drafts · Studio'],
      [expect.stringMatching(/unassigned/i), 'default · Studio']
    ])
    // Lab box's same-named agent never borrows Studio's row: nothing filed there, a plain list.
    expect(screen.getByRole('group', { name: 'drafts · Lab box' }).closest('.portal-agent-section')).toBeNull()
    $lastRoster.set([])
  })

  it('renders the flat list, as before sections, while no section exists', () => {
    $botMeta.set(filed('studio', 'drafts', 'w'))
    mount([agent('studio', 'default', 'Studio'), agent('studio', 'drafts', 'Studio')])

    expect(document.querySelector('.portal-agent-section')).toBeNull()
    expect(screen.getAllByRole('group', { name: / · Studio$/ })).toHaveLength(2)
  })
})
