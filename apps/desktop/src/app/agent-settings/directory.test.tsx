import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, type RenderOptions, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { queryClient } from '@/lib/query-client'
import { $botMeta, $lastRoster } from '@/plugins/hermes-bots/data'
import { botsText } from '@/plugins/hermes-bots/i18n'
import { rosterSectionRenderers } from '@/plugins/hermes-bots/roster-pane-sections'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { $botSections } from '@/plugins/hermes-bots/user-sections'
import { $sidebarAgentExpanded } from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $defaultProfileRoute } from '@/store/default-profile'
import type * as FleetRosterStore from '@/store/fleet-roster'
import { refreshFleetRoster } from '@/store/fleet-roster'
import { $notifications } from '@/store/notifications'
import type * as ProfileStore from '@/store/profile'
import { $profiles, $unfinishedProfileDeletes, refreshProfiles } from '@/store/profile'
import { stubMenuDomApis } from '@/test/jsdom'

import type * as SimplifiedAgents from '../chat/sidebar/use-simplified-agents'
import type { SimplifiedAgent } from '../chat/sidebar/use-simplified-agents'

import { AgentDirectory, AgentNavigation } from './directory'
import { agentDirectoryCopy } from './directory-copy'
import { $lastViewedAgent } from './landing'

const directoryCopy = agentDirectoryCopy('en')

let narrow = false
let botMode = false

vi.mock('@/hooks/use-media-query', () => ({ matchesQuery: () => false, useMediaQuery: () => narrow }))
vi.mock('../chat/sidebar/use-fleet-roster', () => ({ useFleetRoster: () => {} }))
vi.mock('../chat/sidebar/simplified-bot-chat-row', () => ({ useBotModeLoaded: () => botMode }))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)
const roster: { agents: SimplifiedAgent[]; owner: string | null } = { agents: [], owner: 'alpha' }

const twoAgents: SimplifiedAgent[] = [
  { id: 'a', label: 'Research', profile: 'research', connectionId: 'alpha', gateway: 'Laptop' },
  { id: 'b', label: 'Research', profile: 'research', connectionId: 'beta', gateway: 'Studio' }
]

vi.mock('../chat/sidebar/use-simplified-agents', async importOriginal => ({
  ...(await importOriginal<typeof SimplifiedAgents>()),
  useSimplifiedAgents: () => ({ owner: roster.owner, agents: roster.agents })
}))
vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<typeof ProfileStore>()),
  refreshProfiles: vi.fn(async () => [])
}))
vi.mock('@/store/fleet-roster', async importOriginal => ({
  ...(await importOriginal<typeof FleetRosterStore>()),
  refreshFleetRoster: vi.fn(async () => undefined)
}))
beforeEach(() => {
  roster.agents = twoAgents
  roster.owner = 'alpha'
})
afterEach(() => {
  cleanup()
  queryClient.clear()
  vi.clearAllMocks()
  $profiles.set([])
  $defaultProfileRoute.set(null)
  $connectionsRegistry.set(null)
  $lastViewedAgent.set(null)
})

const withQueries: RenderOptions['wrapper'] = ({ children }: { children: ReactNode }) => (
  <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
)

function Route() {
  const location = useLocation()

  return (
    <output aria-label="route">
      {location.pathname}
      {location.search}
    </output>
  )
}

it('lands on the full-page Agents directory instead of auto-redirecting (HADESK-265)', () => {
  narrow = false
  render(
    <MemoryRouter>
      <AgentDirectory onClose={vi.fn()} />
      <Route />
    </MemoryRouter>,
    { wrapper: withQueries }
  )
  expect(screen.getByLabelText('route').textContent).toBe('/')
  expect(screen.getByRole('button', { name: 'Research · Studio' })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Research · Studio' }))
  expect(screen.getByLabelText('route').textContent).toBe('/settings?agentProfile=research&connection=beta')
})

it('opens the shared AI accounts & keys row on Providers & Keys, not Account & Plan (HADESK-893)', () => {
  narrow = false
  render(
    <MemoryRouter>
      <AgentDirectory onClose={vi.fn()} />
      <Route />
    </MemoryRouter>,
    { wrapper: withQueries }
  )
  fireEvent.click(screen.getByRole('button', { name: 'Open in Settings' }))
  expect(screen.getByLabelText('route').textContent).toBe('/settings?tab=providers')
})

it('lists agents in a narrow window and opens the chosen gateway/profile identity', () => {
  narrow = true
  render(
    <MemoryRouter>
      <AgentDirectory onClose={vi.fn()} />
      <Route />
    </MemoryRouter>,
    { wrapper: withQueries }
  )
  // A two-agent roster is scanned, not searched.
  expect(screen.queryByRole('textbox')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Research · Studio' }))
  expect(screen.getByLabelText('route').textContent).toBe('/settings?agentProfile=research&connection=beta')
})

it('opens agent creation from the narrow list without navigating', () => {
  narrow = true
  render(
    <MemoryRouter>
      <AgentDirectory onClose={vi.fn()} />
      <Route />
    </MemoryRouter>,
    { wrapper: withQueries }
  )
  fireEvent.click(screen.getByRole('button', { name: directoryCopy.createAgent }))
  expect(screen.getByRole('dialog', { name: en.profiles.newProfile })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: en.common.cancel }))
  expect(screen.queryByRole('dialog')).toBeNull()
  expect(screen.getByLabelText('route').textContent).toBe('/')
})

it.each(['panel=settings&tab=agent:instructions&page=main', 'panel=history'])(
  'keeps the current tab (%s) when the sidebar opens another agent',
  current => {
    narrow = false
    roster.agents = [
      { id: 'a', label: 'Research', profile: 'research', connectionId: 'alpha', gateway: 'Laptop' },
      { id: 'b', label: 'Ops', profile: 'ops', connectionId: 'beta', gateway: 'Studio' }
    ]
    render(
      <MemoryRouter initialEntries={[`/settings?agentProfile=research&connection=alpha&${current}`]}>
        <AgentNavigation connectionId="alpha" profile="research" />
        <Route />
      </MemoryRouter>,
      { wrapper: withQueries }
    )

    fireEvent.click(screen.getByRole('button', { name: 'Ops · Studio' }))
    // The sidebar moves between agents; the tab (and its section) is the page's own business.
    const expected = new URLSearchParams(`agentProfile=research&connection=alpha&${current}`)
    expected.set('agentProfile', 'ops')
    expected.set('connection', 'beta')
    expect(screen.getByLabelText('route').textContent).toBe(`/settings?${expected}`)
  }
)

it.each([true, false])('keeps default identity attached to its machine (is_default=%s)', isDefault => {
  $profiles.set([
    {
      name: 'research',
      path: '/alpha/research',
      has_env: false,
      is_default: isDefault,
      model: null,
      provider: null,
      skill_count: 0
    }
  ])
  render(
    <MemoryRouter>
      <AgentNavigation connectionId="alpha" profile="research" />
    </MemoryRouter>,
    { wrapper: withQueries }
  )
  const local = screen.getByRole('button', { name: 'Research · Laptop' })
  const remote = screen.getByRole('button', { name: 'Research · Studio' })

  expect(Boolean(within(local).queryByText(en.profiles.defaultBadge))).toBe(isDefault)
  expect(within(remote).queryByText(en.profiles.defaultBadge)).toBeNull()
})

it.each(['directory', 'navigation'])(
  'ends an empty roster that failed to load in a Retry, not a loader (%s)',
  async at => {
    narrow = false
    roster.agents = []
    vi.mocked(refreshProfiles).mockRejectedValueOnce(new Error('gateway unreachable'))
    render(
      <MemoryRouter>
        {at === 'directory' ? (
          <AgentDirectory onClose={vi.fn()} />
        ) : (
          <AgentNavigation connectionId="alpha" profile="research" />
        )}
      </MemoryRouter>,
      { wrapper: withQueries }
    )

    expect(await screen.findByText('gateway unreachable')).toBeTruthy()
    expect(refreshFleetRoster).toHaveBeenCalledWith({ force: true })
    roster.agents = twoAgents
    fireEvent.click(screen.getByRole('button', { name: en.common.retry }))
    await waitFor(() => expect(screen.queryByText('gateway unreachable')).toBeNull())
    expect(refreshProfiles).toHaveBeenCalledTimes(2)
  }
)

it('keeps the unfinished-delete notice when the roster loads empty', async () => {
  narrow = false
  roster.agents = []
  const message = "Deletion of profile 'worker' did not finish. Finish it with `hermes profile delete worker`."
  $unfinishedProfileDeletes.set([{ message, name: 'worker', path: '/home/user/.hermes/profiles/worker' }])

  try {
    render(
      <MemoryRouter>
        <AgentDirectory onClose={vi.fn()} />
      </MemoryRouter>,
      { wrapper: withQueries }
    )

    expect(await screen.findByText(`worker · ${en.profiles.unfinishedDelete}`)).toBeTruthy()
    expect(screen.getByText(message)).toBeTruthy()
  } finally {
    $unfinishedProfileDeletes.set([])
  }
})

it.each(['local', null] as const)(
  'moves the DEFAULT badge and Agents landing target to the saved default agent (connectionId=%s)',
  connectionId => {
    narrow = false
    roster.owner = 'local'
    roster.agents = [
      { id: 'def', label: 'default', profile: 'default', connectionId: 'local', gateway: 'This device' },
      { id: 'an', label: 'analyst', profile: 'analyst', connectionId: 'local', gateway: 'This device' }
    ]
    $profiles.set([
      {
        name: 'default',
        path: '/home/user/.hermes',
        has_env: false,
        is_default: true,
        model: null,
        provider: null,
        skill_count: 0
      },
      {
        name: 'analyst',
        path: '/home/user/.hermes/profiles/analyst',
        has_env: false,
        is_default: false,
        model: null,
        provider: null,
        skill_count: 0
      }
    ])
    $defaultProfileRoute.set({ connectionId, profile: 'analyst' })

    const nav = render(
      <MemoryRouter>
        <AgentNavigation connectionId="local" profile="analyst" />
      </MemoryRouter>,
      { wrapper: withQueries }
    )

    expect(
      within(screen.getByRole('button', { name: 'default · This device' })).queryByText(en.profiles.defaultBadge)
    ).toBeNull()
    expect(
      within(screen.getByRole('button', { name: 'analyst · This device' })).getByText(en.profiles.defaultBadge)
    ).toBeTruthy()
    nav.unmount()

    render(
      <MemoryRouter>
        <AgentDirectory onClose={vi.fn()} />
        <Route />
      </MemoryRouter>,
      { wrapper: withQueries }
    )
    expect(screen.getByLabelText('route').textContent).toBe('/')
    expect(
      within(screen.getByRole('button', { name: 'analyst · This device' })).getByText(
        new RegExp(`^${en.profiles.defaultBadge} · `)
      )
    ).toBeTruthy()
  }
)

it('moves the DEFAULT badge to a remote saved default agent and restores fallback when cleared', () => {
  $profiles.set([
    {
      name: 'research',
      path: '/alpha/research',
      has_env: false,
      is_default: true,
      model: null,
      provider: null,
      skill_count: 0
    }
  ])
  $defaultProfileRoute.set({ connectionId: 'beta', profile: 'research' })

  const view = render(
    <MemoryRouter>
      <AgentNavigation connectionId="alpha" profile="research" />
    </MemoryRouter>,
    { wrapper: withQueries }
  )

  const laptop = screen.getByRole('button', { name: 'Research · Laptop' })
  const studio = screen.getByRole('button', { name: 'Research · Studio' })

  expect(within(laptop).queryByText(en.profiles.defaultBadge)).toBeNull()
  expect(within(studio).getByText(en.profiles.defaultBadge)).toBeTruthy()

  $defaultProfileRoute.set(null)
  view.rerender(
    <MemoryRouter>
      <AgentNavigation connectionId="alpha" profile="research" />
    </MemoryRouter>
  )
  expect(within(laptop).getByText(en.profiles.defaultBadge)).toBeTruthy()
  expect(within(studio).queryByText(en.profiles.defaultBadge)).toBeNull()
})

it('keeps the fallback DEFAULT badge on the primary machine while viewing a secondary machine', () => {
  roster.owner = 'alpha'
  roster.agents = [
    { id: 'loc', label: 'default', profile: 'default', connectionId: 'local', gateway: 'This device' },
    { id: 'rem', label: 'default', profile: 'default', connectionId: 'alpha', gateway: 'Laptop' }
  ]
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'alpha', kind: 'remote', label: 'Laptop' }
    ],
    launchMode: 'primary',
    lastUsed: 'alpha',
    primary: 'local',
    version: 1
  } as never)
  $profiles.set([
    {
      name: 'default',
      path: '/alpha',
      has_env: false,
      is_default: true,
      model: null,
      provider: null,
      skill_count: 0
    }
  ])

  render(
    <MemoryRouter>
      <AgentNavigation connectionId="alpha" profile="default" />
    </MemoryRouter>,
    { wrapper: withQueries }
  )
  expect(
    within(screen.getByRole('button', { name: 'default · This device' })).getByText(en.profiles.defaultBadge)
  ).toBeTruthy()
  expect(
    within(screen.getByRole('button', { name: 'default · Laptop' })).queryByText(en.profiles.defaultBadge)
  ).toBeNull()
})

describe('Bot Mode roster sections on the Agents page', () => {
  const agents: SimplifiedAgent[] = [
    { id: 'd', label: 'Drafts', profile: 'drafts', connectionId: 'alpha', gateway: 'Laptop' },
    { id: 'n', label: 'Notes', profile: 'notes', connectionId: 'alpha', gateway: 'Laptop' },
    { id: 'r', label: 'Literature', profile: 'literature', connectionId: 'alpha', gateway: 'Laptop' }
  ]

  /** Each section with the agents its grid shows, in render order. */
  const sectionsShown = () =>
    [...window.document.querySelectorAll<HTMLElement>('.agent-directory-group')].map(group => [
      group.getAttribute('aria-label'),
      ...[...group.querySelectorAll('.agent-directory-card')].map(card => card.getAttribute('aria-label'))
    ])

  /** The classic Bots pane's own section blocks for these rows: each block's member names. */
  const classicSections = (rows: RosterRow[]) => {
    const { renderUserSections } = rosterSectionRenderers({
      allMeta: $botMeta.get(),
      b: botsText(),
      dragging: null,
      groupRooms: {},
      renderBotRow: bot => <i key={bot.name}>{bot.name}</i>,
      renderGroupRow: () => null,
      roster: rows,
      rosterSectionCollapsed: () => false,
      setSectionDialog: () => {},
      sortedGroupRows: [],
      toggleRosterSection: () => {},
      userSections: $botSections.get()
    })
    const view = render(<RootTooltipProvider>{renderUserSections(rows.map(bot => ({ bot })))}</RootTooltipProvider>)
    const blocks = [...view.container.querySelectorAll('[data-slot="bots-section"]')].map(block =>
      [...block.querySelectorAll('i')].map(row => row.textContent)
    )
    view.unmount()

    return blocks
  }

  const mountDirectory = () =>
    render(
      <MemoryRouter>
        <AgentDirectory onClose={vi.fn()} />
      </MemoryRouter>,
      { wrapper: withQueries }
    )

  beforeEach(() => {
    botMode = true
    roster.agents = agents
    $botMeta.set({ 'alpha::literature': { sectionId: 'r' }, 'alpha::drafts': { sectionId: 'w' } })
  })

  afterEach(() => {
    botMode = false
    $botSections.set([])
    $botMeta.set({})
    $sidebarAgentExpanded.set({})
  })

  it('lists agents under their sections in stored order, unfiled last, and keeps a fold', () => {
    $botSections.set([
      { id: 'r', name: 'Research' },
      { id: 'w', name: 'Writing' },
      { id: 'o', name: 'Ops' }
    ])
    const view = mountDirectory()

    expect(sectionsShown()).toEqual([
      ['Research', 'Literature · Laptop'],
      ['Writing', 'Drafts · Laptop'],
      // An empty section keeps its heading: it is somewhere the user made.
      ['Ops'],
      [expect.stringMatching(/unassigned/i), 'Notes · Laptop']
    ])
    // The page's own count is still every agent.
    expect(
      window.document.querySelector('[data-slot="portal-section"] > [data-slot="portal-section-head"]')?.textContent
    ).toBe('Your agents3')

    fireEvent.click(screen.getByRole('button', { name: `${en.common.collapse}: Research` }))
    expect(screen.queryByRole('button', { name: 'Literature · Laptop' })).toBeNull()

    // The fold survives leaving the page and coming back.
    view.unmount()
    mountDirectory()
    expect(screen.getByRole('button', { name: `${en.common.expand}: Research` }).getAttribute('aria-expanded')).toBe(
      'false'
    )
    expect(screen.queryByRole('button', { name: 'Literature · Laptop' })).toBeNull()
  })

  it('holds a folded section open while searching, so the agents in it are still found', () => {
    // Enough agents for the page to offer its search.
    roster.agents = [
      ...agents,
      ...Array.from({ length: 6 }, (_, index) => ({
        id: `s${index}`,
        label: `Spare ${index}`,
        profile: `spare-${index}`,
        connectionId: 'alpha',
        gateway: 'Laptop'
      }))
    ]
    $botSections.set([{ id: 'r', name: 'Research' }])
    $sidebarAgentExpanded.set({ [JSON.stringify(['agents-page-section', 'r'])]: false })
    mountDirectory()
    expect(screen.queryByRole('button', { name: 'Literature · Laptop' })).toBeNull()

    fireEvent.change(screen.getByRole('textbox', { name: en.profiles.title }), { target: { value: 'liter' } })

    expect(sectionsShown()).toEqual([['Research', 'Literature · Laptop']])
  })

  it('files the window machine’s agents by its own unscoped roster rows when there is no fleet union', () => {
    // A single named connection: the profile list and the roster rows come from `alpha`, unscoped.
    $apiRequestScope.set({ connectionId: 'alpha', profile: 'default' })
    roster.agents = [
      ...agents,
      { id: 'x', label: 'Drafts', profile: 'drafts', connectionId: 'beta', gateway: 'Studio' }
    ]
    $lastRoster.set([{ name: 'drafts' }, { name: 'notes' }, { name: 'literature' }])
    $botMeta.set({ drafts: { sectionId: 'w' } })
    $botSections.set([{ id: 'w', name: 'Writing' }])

    expect(classicSections($lastRoster.get())).toEqual([['drafts'], ['notes', 'literature']])
    mountDirectory()

    expect(sectionsShown()).toEqual([
      ['Writing', 'Drafts · Laptop'],
      // Another machine's same-named agent never borrows alpha's row.
      [expect.stringMatching(/unassigned/i), 'Notes · Laptop', 'Literature · Laptop', 'Drafts · Studio']
    ])
    $apiRequestScope.set({ connectionId: null, profile: null })
    $lastRoster.set([])
  })

  /** The whole rendered page with generated ids normalised; `without` drops one named button first. */
  const surfaceOf = (without?: string) => {
    const view = mountDirectory()
    const page = view.container.cloneNode(true) as HTMLElement

    if (without) {
      const button = within(page).getByRole('button', { name: without })
      button.remove()
    }

    view.unmount()

    return page.innerHTML.replace(/_r_[a-z0-9]+_/g, '_id_').replace(/radix-[^" ]+/g, 'radix-id')
  }

  it('changes nothing but the Add section button while Bot Mode is on and no section exists', () => {
    botMode = false
    const off = surfaceOf()

    botMode = true
    // Membership is filed (beforeEach) but no section exists: the one difference from Bot Mode off is
    // Add section, the way a first section gets made; take it out and the page is the same, byte for byte.
    expect(surfaceOf(directoryCopy.addSection)).toBe(off)
    expect(window.document.querySelector('.agent-directory-group')).toBeNull()
  })

  it('shows nothing new with Bot Mode off, even with stale section data', () => {
    botMode = false
    $botMeta.set({})
    const clean = surfaceOf()

    $botSections.set([{ id: 'w', name: 'Writing' }])
    $botMeta.set({ 'alpha::drafts': { sectionId: 'w' } })
    const stale = surfaceOf()

    expect(stale).toBe(clean)
    expect(stale).not.toContain('agent-directory-group')
    expect(stale).not.toContain(directoryCopy.addSection)
  })

  const card = (name: string) => screen.getByRole('button', { name })

  it('files an agent into a section, and back out, from its card’s Move to section', async () => {
    stubMenuDomApis()
    $botSections.set([
      { id: 'r', name: 'Research' },
      { id: 'w', name: 'Writing' }
    ])
    mountDirectory()

    const moveTo = async (agent: string, target: string) => {
      fireEvent.contextMenu(card(agent))
      fireEvent.click(await screen.findByRole('menuitem', { name: botsText().sections.moveTo }))
      fireEvent.click(await screen.findByRole('menuitem', { name: target }))
    }

    await moveTo('Notes · Laptop', 'Writing')
    await waitFor(() =>
      expect(sectionsShown()).toEqual([
        ['Research', 'Literature · Laptop'],
        ['Writing', 'Drafts · Laptop', 'Notes · Laptop']
      ])
    )
    expect($botMeta.get()['alpha::notes']).toMatchObject({ sectionId: 'w', sectionName: 'Writing' })

    await moveTo('Notes · Laptop', botsText().sections.removeFromSection)
    await waitFor(() =>
      expect(sectionsShown()).toEqual([
        ['Research', 'Literature · Laptop'],
        ['Writing', 'Drafts · Laptop'],
        [expect.stringMatching(/unassigned/i), 'Notes · Laptop']
      ])
    )
  })

  it('files an agent dragged onto a section, an empty one included', async () => {
    $botSections.set([
      { id: 'r', name: 'Research' },
      { id: 'o', name: 'Ops' }
    ])
    mountDirectory()
    const data = new Map<string, string>()

    const dataTransfer = {
      dropEffect: 'none',
      effectAllowed: 'all',
      getData: (type: string) => data.get(type) ?? '',
      setData: (type: string, value: string) => void data.set(type, value),
      get types() {
        return [...data.keys()]
      }
    }

    fireEvent.dragStart(card('Notes · Laptop'), { dataTransfer })
    const ops = screen.getByRole('group', { name: 'Ops' })
    fireEvent.dragOver(ops, { dataTransfer })
    expect(ops.getAttribute('data-drop-hover')).toBe('true')
    fireEvent.drop(ops, { dataTransfer })

    await waitFor(() =>
      expect(sectionsShown()).toEqual([
        ['Research', 'Literature · Laptop'],
        ['Ops', 'Notes · Laptop'],
        [expect.stringMatching(/unassigned/i), 'Drafts · Laptop']
      ])
    )
    expect(ops.getAttribute('data-drop-hover')).toBeNull()
  })

  it('deletes an empty section from its heading’s ⋯ menu, and Undo brings it back', async () => {
    stubMenuDomApis()
    $notifications.set([])
    $botSections.set([
      { id: 'r', name: 'Research' },
      { id: 'w', name: 'Writing' },
      { id: 'o', name: 'Ops' }
    ])
    mountDirectory()
    const b = botsText()

    fireEvent.pointerDown(screen.getByRole('button', { name: b.sections.options('Ops') }), {
      button: 0,
      ctrlKey: false
    })
    // Ops is last: it can go up, not down.
    expect((await screen.findByRole('menuitem', { name: b.sections.moveDown })).hasAttribute('data-disabled')).toBe(
      true
    )
    fireEvent.click(screen.getByRole('menuitem', { name: en.common.delete }))

    expect($botSections.get().map(section => section.id)).toEqual(['r', 'w'])
    await waitFor(() => expect(screen.queryByRole('group', { name: 'Ops' })).toBeNull())
    const toast = $notifications.get()[0]!
    expect(toast.message).toBe(b.sections.deleted('Ops', 0))

    act(() => toast.action!.onClick())
    expect($botSections.get().map(section => section.id)).toEqual(['r', 'w', 'o'])
    expect(await screen.findByRole('group', { name: 'Ops' })).toBeTruthy()
  })

  it('renames and reorders a section from its heading’s right-click menu', async () => {
    stubMenuDomApis()
    $botSections.set([
      { id: 'w', name: 'Writing' },
      { id: 'r', name: 'Research' }
    ])
    mountDirectory()
    const b = botsText()

    // Research is last: Move up puts it before Writing.
    fireEvent.contextMenu(screen.getByRole('button', { name: `${en.common.collapse}: Research` }))
    fireEvent.click(await screen.findByRole('menuitem', { name: b.sections.moveUp }))
    expect($botSections.get().map(section => section.id)).toEqual(['r', 'w'])

    fireEvent.contextMenu(screen.getByRole('button', { name: `${en.common.collapse}: Research` }))
    fireEvent.click(await screen.findByRole('menuitem', { name: b.sections.rename }))
    const input = await screen.findByRole('textbox', { name: b.sections.nameLabel })
    fireEvent.change(input, { target: { value: 'Papers' } })
    fireEvent.click(screen.getByRole('button', { name: en.common.save }))

    expect($botSections.get()).toEqual([
      { id: 'r', name: 'Papers' },
      { id: 'w', name: 'Writing' }
    ])
    // The rename re-stamps the members, so the new name reaches other desktops.
    await waitFor(() => expect($botMeta.get()['alpha::literature']).toMatchObject({ sectionName: 'Papers' }))
  })

  it('deletes a filed section while searching, reaching members the search hides', async () => {
    stubMenuDomApis()
    roster.agents = [
      ...agents,
      ...Array.from({ length: 6 }, (_, index) => ({
        id: `s${index}`,
        label: `Spare ${index}`,
        profile: `spare-${index}`,
        connectionId: 'alpha',
        gateway: 'Laptop'
      }))
    ]
    $botMeta.set({ 'alpha::literature': { sectionId: 'r' }, 'alpha::spare-0': { sectionId: 'r' } })
    $botSections.set([{ id: 'r', name: 'Research' }])
    mountDirectory()
    fireEvent.change(screen.getByRole('textbox', { name: en.profiles.title }), { target: { value: 'liter' } })

    fireEvent.contextMenu(screen.getByRole('button', { name: `${en.common.collapse}: Research` }))
    fireEvent.click(await screen.findByRole('menuitem', { name: en.common.delete }))

    await waitFor(() => expect($botMeta.get()['alpha::spare-0']?.sectionId).toBeNull())
    expect($botMeta.get()['alpha::literature']?.sectionId).toBeNull()
    expect($botSections.get()).toEqual([])
  })
})

it('lays the Agents header out as title, description, then one wrapping actions group', () => {
  botMode = true
  const { container } = render(
    <MemoryRouter>
      <AgentDirectory onClose={vi.fn()} />
    </MemoryRouter>,
    { wrapper: withQueries }
  )

  const header = container.querySelector<HTMLElement>('.portal-page-header')!
  const heading = within(header).getByRole('heading', { level: 1 })
  const description = header.querySelector<HTMLElement>('.portal-page-header-description')!
  const actions = header.querySelector<HTMLElement>('.portal-page-header-actions')!
  const group = actions.firstElementChild as HTMLElement

  expect(heading.textContent).toBeTruthy()
  expect(description.textContent).toBe(
    'Every agent on this device and the machines you connect. Open one to see and change its settings.'
  )

  // Three actions opt this header into the wider 760px stack (portal-page-header.css); every other
  // page header stacks only below 520px so Settings Home and Command Center stay inline on desktop.
  expect(header.className).toContain('agent-directory-header')

  // Source order is the compact stack's paint order (portal-page-header.css, `portal-header` query):
  // the H1 takes its own full-width row, the description follows, and the actions come last.
  expect(heading.compareDocumentPosition(description) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect(description.compareDocumentPosition(actions) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

  // The three actions are one wrappable group, so a very narrow pane breaks them across rows
  // instead of holding them on the H1's line and crushing the title.
  expect(group.className).toContain('flex-wrap')
  expect(within(group).getByRole('button', { name: directoryCopy.addSection })).toBeTruthy()
  expect(within(group).getByRole('button', { name: directoryCopy.importAgent })).toBeTruthy()
  expect(within(group).getByRole('button', { name: directoryCopy.createAgent })).toBeTruthy()
  botMode = false
})

it('uses the Agents directory’s own wording for its three actions', () => {
  botMode = true
  render(
    <MemoryRouter>
      <AgentDirectory onClose={vi.fn()} />
    </MemoryRouter>,
    { wrapper: withQueries }
  )

  expect(screen.getByRole('button', { name: directoryCopy.addSection })).toBeTruthy()
  expect(screen.getByRole('button', { name: directoryCopy.importAgent })).toBeTruthy()
  expect(screen.getByRole('button', { name: directoryCopy.createAgent })).toBeTruthy()
  botMode = false
})

it('makes an empty section from the Agents page with Add section', async () => {
  botMode = true
  render(
    <MemoryRouter>
      <AgentDirectory onClose={vi.fn()} />
    </MemoryRouter>,
    { wrapper: withQueries }
  )

  fireEvent.click(screen.getByRole('button', { name: directoryCopy.addSection }))
  const dialog = await screen.findByRole('dialog', { name: directoryCopy.sectionDialog.title })
  const input = within(dialog).getByLabelText(directoryCopy.sectionDialog.name)
  const label = within(dialog).getByText(directoryCopy.sectionDialog.name, { selector: 'label' })
  expect(label.getAttribute('for')).toBe(input.id)
  expect(within(dialog).getByText(directoryCopy.sectionDialog.helper)).toBeTruthy()

  fireEvent.change(input, { target: { value: 'Clients' } })
  fireEvent.click(within(dialog).getByRole('button', { name: directoryCopy.sectionDialog.create }))

  expect($botSections.get().map(section => section.name)).toEqual(['Clients'])
  // The new section is a heading of its own straight away, ready for the agents' Move to.
  expect(await screen.findByRole('group', { name: 'Clients' })).toBeTruthy()
  botMode = false
  $botSections.set([])
})

it('creates no section when Add section is cancelled', async () => {
  botMode = true
  render(
    <MemoryRouter>
      <AgentDirectory onClose={vi.fn()} />
    </MemoryRouter>,
    { wrapper: withQueries }
  )

  fireEvent.click(screen.getByRole('button', { name: directoryCopy.addSection }))
  const dialog = await screen.findByRole('dialog', { name: directoryCopy.sectionDialog.title })
  fireEvent.change(within(dialog).getByLabelText(directoryCopy.sectionDialog.name), {
    target: { value: 'Cancelled section' }
  })
  fireEvent.click(within(dialog).getByRole('button', { name: en.common.cancel }))

  expect(screen.queryByRole('dialog')).toBeNull()
  expect($botSections.get()).toEqual([])
  botMode = false
})
