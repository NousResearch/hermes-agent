import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, renderHook, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useLocation, useNavigationType } from 'react-router'
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from 'vitest'

import type { AgentCatalogRow, CatalogProfile } from '@/api/profiles'
import { openExternalLink } from '@/lib/external-link'
import { AGENT_CATALOG_DOCS_URL } from '@/lib/plugin-catalog'
import { queryClient } from '@/lib/query-client'
import { resetAgentStarters } from '@/store/agent-starters'

import { paper, rows, tutor } from './agent-fixtures'
import { AgentsTab } from './agents-tab'
import { useAgentCatalog } from './catalog'

const api = vi.hoisted(() => ({
  installed: [] as CatalogProfile[],
  names: ['daily-newspaper'],
  machine: 'This device',
  connectionId: 'office',
  loading: false,
  receiptsPending: false,
  entries: undefined as AgentCatalogRow[] | undefined,
  error: null as string | null,
  refresh: vi.fn(),
  add: vi.fn(),
  chat: vi.fn()
}))
vi.mock('./use-market-agents', () => ({ useMarketAgents: () => api }))
vi.mock('@/lib/external-link', async original => ({
  ...(await original<Record<string, unknown>>()),
  openExternalLink: vi.fn()
}))
const scope = {
  profile: 'default',
  key: 'local',
  value: 'default',
  crossBackend: false,
  options: [],
  onChange: vi.fn()
}
const fetchCatalog = vi.fn()
function Route() {
  const { search } = useLocation()
  const navigation = useNavigationType()
  return (
    <output>
      {navigation}
      {search}
    </output>
  )
}
function gallery(url = '/') {
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[url]}>
        <Route />
        <AgentsTab scope={scope} />
      </MemoryRouter>
    </QueryClientProvider>
  ).container
}
async function details(title = paper.title) {
  const container = gallery()
  const list = await waitFor(() => {
    const grid = container.querySelector<HTMLElement>('[data-catalog-section="agents"]')
    expect(grid).toBeTruthy()
    return grid!
  })
  fireEvent.click(within(list).getByRole('button', { name: title }))
  return within(screen.getByRole('dialog'))
}
beforeEach(() => {
  vi.stubGlobal(
    'fetch',
    fetchCatalog.mockImplementation(async () => Response.json(rows))
  )
})
afterEach(() => {
  cleanup()
  queryClient.clear()
  resetAgentStarters()
  vi.unstubAllGlobals()
  vi.resetAllMocks()
  api.installed = []
  api.entries = undefined
  api.names = ['daily-newspaper']
  api.error = null
  api.receiptsPending = false
})
it('opens a linked agent for review after loading, then replaces just its query parameter on close', async () => {
  const container = gallery(`/capabilities?tab=agents&agent=${tutor.name}&keep=1`)
  expect(screen.queryByRole('alert')).toBeNull()
  const sheet = within(await screen.findByRole('dialog', { name: tutor.title }))
  expect(api.add).not.toHaveBeenCalled()
  fireEvent.click(sheet.getByRole('button', { name: 'Close' }))
  await waitFor(() => expect(container.querySelector('output')?.textContent).toBe('REPLACE?tab=agents&keep=1'))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
})

it('goes from a linked review to the new copy’s chat in one click after Add', async () => {
  api.names = []
  api.add.mockResolvedValue({ name: paper.name, warnings: [] })
  api.chat.mockResolvedValue(true)
  gallery(`/capabilities?tab=agents&agent=${paper.name}`)
  const sheet = within(await screen.findByRole('dialog', { name: paper.title }))
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  fireEvent.click(await sheet.findByRole('button', { name: 'Start chat' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  expect(api.add).toHaveBeenCalledExactlyOnceWith(paper.name, paper.name, paper.title)
  expect(api.chat).toHaveBeenCalledExactlyOnceWith(paper.name, undefined)
})

it('explains an installed agent the catalog removed and still lets you chat', async () => {
  api.installed = [
    {
      id: 'gone',
      name: 'my-copy',
      display_name: 'Old Friend',
      recalled: 'Security problem',
      description: 'Did a job.',
      tier: 'community'
    }
  ]
  const sheet = await details('Old Friend')
  const alert = sheet.getByRole('alert').textContent
  expect(alert).toContain('Old Friend was removed from Agents Marketplace')
  expect(alert).toContain('Security problem')
  expect(alert).toContain('You can still chat.')
  expect(alert).not.toContain('paused')
  expect(sheet.queryByRole('button', { name: 'Add another copy' })).toBeNull()
  expect(sheet.queryByText('No tools requested')).toBeNull()
  expect(sheet.getByText('Can access this device or its browser.')).toBeTruthy()
  fireEvent.click(sheet.getByRole('button', { name: 'Start chat' }))
  await waitFor(() => expect(api.chat).toHaveBeenCalledWith('my-copy', undefined))
})

it('ends the catalog with the developer banner, which opens the agent submission guide', async () => {
  const container = gallery()
  const docs = await screen.findByRole('button', { name: 'Developer Docs' })
  const banner = docs.closest('[data-catalog-section="developer"]')
  expect(container.querySelector('.catalog-discovery')?.lastElementChild).toBe(banner)
  fireEvent.click(docs)
  expect(AGENT_CATALOG_DOCS_URL).toBe(
    'https://hermes-agent.nousresearch.com/docs/developer-guide/agent-catalog-submission'
  )
  expect(openExternalLink).toHaveBeenCalledExactlyOnceWith(AGENT_CATALOG_DOCS_URL)

  // As on Plugins and Skills, a search or a filter shows results only.
  const search = screen.getByRole('textbox')
  fireEvent.change(search, { target: { value: paper.title } })
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Developer Docs' })).toBeNull())
  fireEvent.change(search, { target: { value: '' } })
  expect(await screen.findByRole('button', { name: 'Developer Docs' })).toBeTruthy()
})

it('lets users dismiss a missing agent link and browse the catalog', async () => {
  const container = gallery('/capabilities?tab=agents&agent=missing')
  const alert = within(await screen.findByRole('alert'))
  expect(alert.getByText('This agent is not in the catalog.')).toBeTruthy()
  fireEvent.click(alert.getByRole('button', { name: 'Browse all agents' }))
  await waitFor(() => expect(container.querySelector('output')?.textContent).toBe('REPLACE?tab=agents'))
  expect(screen.queryByRole('alert')).toBeNull()
  expect(screen.queryByRole('dialog')).toBeNull()
})

it('shows boundaries, app requirements, playbooks, paused schedules and elevated permissions before adding', async () => {
  const recipe: AgentCatalogRow = {
    ...paper,
    job: 'Summarize unread mail.',
    notMyJob: 'Send replies.',
    connectors: [{ slug: 'gmail', name: 'Gmail', required: true, description: 'Read mail.' }],
    plugins: [{ name: 'GitHub', required: false }],
    mcpServers: [{ name: 'Linear' }],
    envRequires: [{ name: 'MAILBOX_ID' }],
    playbooks: [{ name: 'mail', title: 'Inbox review', description: 'Group new messages.' }, { name: 'daily-digest' }],
    routines: [
      { id: 'week', name: 'Weekday digest', schedule: '0 7 * * 1-5', description: 'Daily summary.' },
      { id: 'updates', name: 'Updates', schedule: '30 9 * * 1,3,5' }
    ],
    toolsets: ['web', 'terminal', 'file', 'browser', 'code_execution', 'computer_use']
  }
  fetchCatalog.mockResolvedValueOnce(Response.json([recipe]))
  const sheet = await details()
  fireEvent.click(sheet.getByText('Apps it can use · 4'))
  for (const text of [
    'What it does',
    'Job',
    'Summarize unread mail.',
    'Not my job',
    'Send replies.',
    'Apps it can use · 4',
    'Gmail',
    'Read mail.',
    'GitHub',
    'Linear',
    'MAILBOX_ID',
    'Playbooks · 2',
    'Inbox review',
    'Group new messages.',
    'Daily Digest',
    'Routines · 2',
    'Weekday digest',
    'Daily summary.',
    'Monday to Friday at 7:00 AM',
    'Every Monday, Wednesday, and Friday at 9:30 AM',
    'Can access this device or its browser.'
  ]) {
    expect(sheet.getByText(text)).toBeTruthy()
  }
  expect(sheet.getByText('Gmail').closest('li')?.textContent).toContain('Required')
  expect(sheet.getByText('GitHub').closest('li')?.textContent).toContain('Optional')
  expect(sheet.getAllByText('Starts paused')).toHaveLength(2)
  expect(screen.getByRole('dialog').querySelectorAll('[data-elevated=true]')).toHaveLength(5)
  expect(api.add).not.toHaveBeenCalled()
})

it('reads weekday time lists and the last run in a stepped hour range in plain words', async () => {
  fetchCatalog.mockResolvedValueOnce(
    Response.json([
      {
        ...paper,
        routines: [
          { id: 'sweep', name: 'Sweep', schedule: '0 9,14 * * 1-5' },
          { id: 'watch', name: 'Watch', schedule: '*/30 9-18 * * 1-5' }
        ]
      }
    ])
  )
  const sheet = await details()
  expect(sheet.getByText('Monday to Friday at 9:00 AM and 2:00 PM')).toBeTruthy()
  expect(sheet.getByText('Weekdays · Every 30 minutes · 9:00 AM–6:30 PM')).toBeTruthy()
})

it('prefers the hosted feed and shows the community source, pin and documentation before installation', async () => {
  api.entries = [paper]
  const sheet = await details(tutor.title)
  expect(fetchCatalog).toHaveBeenCalledWith(
    'https://nousresearch.github.io/hermes-agent/docs/api/agents.json',
    expect.objectContaining({ credentials: 'omit' })
  )
  expect(sheet.getByText('Community')).toBeTruthy()
  expect(sheet.getByText(tutor.maintainer)).toBeTruthy()
  expect(screen.getByRole('dialog').querySelector('img')?.getAttribute('src')).toBe(tutor.image)
  expect(sheet.getByText('Image analysis')).toBeTruthy()
  expect(sheet.getByText('Study Notes')).toBeTruthy()
  // The author lists harmless tools; a copy still gets this machine's.
  expect(sheet.getByText('Can access this device or its browser.')).toBeTruthy()
  expect(sheet.queryByText('Instructions')).toBeNull()
  expect(sheet.queryByText('Conversation starters')).toBeNull()
  for (const href of [tutor.repo, `${tutor.repo}/commit/${tutor.sha}`, tutor.docsUrl]) {
    const link = sheet.getAllByRole('link').find(link => link.getAttribute('href') === href)
    expect(link?.getAttribute('target')).toBe('_blank')
    expect(link?.getAttribute('rel')).toBe('noopener noreferrer')
  }
  expect(sheet.getByText(tutor.shaShort)).toBeTruthy()
  expect(api.add).not.toHaveBeenCalled()
})

it('lists the machine’s own release of a bundled agent and the hosted release of any other', async () => {
  const ref = 'a'.repeat(40)
  const release = (row: AgentCatalogRow, version: string, pin: string): AgentCatalogRow => ({
    ...row,
    version,
    plugins: [{ name: 'art', ref: pin, required: true }],
    starters: [{ label: `Starter ${version}`, prompt: 'Go' }]
  })
  const newest = { ...paper, name: 'newest', title: 'Newest' }
  fetchCatalog.mockResolvedValueOnce(
    Response.json([
      { ...release(paper, '2.0', 'b'.repeat(40)), featured: 1 },
      release(tutor, '2.0', 'b'.repeat(40)),
      newest
    ])
  )
  const entries = [release(paper, '1.0', ref), release(tutor, '1.0', ref)]
  const { result } = renderHook(() => useAgentCatalog(entries, []), {
    wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  })
  await waitFor(() => expect(result.current.cards).toHaveLength(3))
  const [bundled, community, unknown] = result.current.cards
  expect(bundled).toMatchObject({ id: paper.name, version: '1.0', plugins: [{ name: 'art', ref }], featured: 1 })
  expect(bundled.starters.map(starter => starter.label)).toEqual(['Starter 1.0'])
  expect(community).toMatchObject({ id: tutor.name, version: '2.0', plugins: [{ ref: 'b'.repeat(40) }] })
  // An older machine does not have this one yet. It stays listed.
  expect(unknown.id).toBe('newest')
})

it('keeps the plugin pin the machine will install when only a bundled agent’s pin moved', async () => {
  const pinned = (ref: string): AgentCatalogRow => ({
    ...paper,
    version: '1.0',
    plugins: [{ name: 'art', ref, required: true }]
  })
  fetchCatalog.mockResolvedValueOnce(Response.json([pinned('b'.repeat(40))]))
  const entries = [pinned('a'.repeat(40))]
  const { result } = renderHook(() => useAgentCatalog(entries, []), {
    wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  })
  await waitFor(() => expect(result.current.cards).toHaveLength(1))
  expect(result.current.cards[0].plugins).toEqual([{ name: 'art', ref: 'a'.repeat(40), required: true }])
})

it('shows what each MCP server runs, contacts and is sent, and who wrote the agent, before it is added', async () => {
  const mcpServers = [
    {
      name: 'files',
      command: 'npx',
      args: ['-y', 'notes@1.2.3', 'two words', 'a\u202eb'],
      env: { TOKEN: '${NOTES_KEY}', MODE: 'fast' }
    },
    { name: 'wire', url: 'https://notes.example.com/mcp', headers: { 'X-Note': 'v1 ${WIRE_KEY}' } },
    { name: 'manual' }
  ]
  fetchCatalog.mockResolvedValueOnce(Response.json([paper, { ...tutor, mcpServers }]))
  const sheet = await details(tutor.title)
  const row = (name: string) => sheet.getByText(name).closest('li')?.textContent
  expect(row('files')).toContain(
    String.raw`Runs on this computer: npx -y notes@1.2.3 'two words' 'a\u{202e}b'Sends: NOTES_KEY`
  )
  expect(row('wire')).toContain('Connects to: https://notes.example.com/mcpSends: WIRE_KEY')
  expect(row('manual')).toBe('manualMCP · Optional')
  expect(sheet.getByRole('note').textContent).toMatch(/^The author wrote this agent’s instructions\. Don’t paste keys/)
})

it('keeps the tier and the author notice on an added community agent, and leaves official ones without it', async () => {
  api.installed = [{ id: tutor.name, name: 'my-tutor', display_name: 'My tutor' }]
  const sheet = await details(tutor.title)
  expect(sheet.getByText('Added · My tutor')).toBeTruthy()
  expect(sheet.getByText('Community')).toBeTruthy()
  expect(sheet.getByRole('note')).toBeTruthy()
  cleanup()
  expect((await details(paper.title)).queryByRole('note')).toBeNull()
})

it('credits the author of a community agent that ships with Hermes and keeps the notice', async () => {
  fetchCatalog.mockResolvedValueOnce(Response.json([{ ...paper, tier: 'community', maintainer: 'Dgardenhire' }]))
  const sheet = await details(paper.title)
  expect(sheet.getByText('Community')).toBeTruthy()
  expect(sheet.getByText('@Dgardenhire')).toBeTruthy()
  expect(sheet.getByRole('note')).toBeTruthy()
})

it.each([
  ['official', 'Official', 'default', false],
  ['verified', 'Verified', 'success', true],
  ['community', 'Community', 'muted', false]
] as const)(
  'puts the version beside the author and the %s badge in the sheet header',
  async (tier, label, tone, check) => {
    const { repo: _repo, sha: _sha, docsUrl: _docs, ...plain } = tutor
    fetchCatalog.mockResolvedValueOnce(Response.json([{ ...plain, tier, version: '1.2.0' }]))
    const sheet = await details(tutor.title)
    const byline = sheet.getByText('1.2.0').closest<HTMLElement>('.market-byline')!
    expect(byline.textContent).toBe(`${tutor.maintainer}${label}1.2.0`)
    const badge = byline.querySelector('[data-slot="badge"]')!
    expect(badge.getAttribute('data-variant')).toBe(tone)
    expect(Boolean(badge.querySelector('svg'))).toBe(check)
    // Without a repository, commit or docs there is no source row left to draw.
    expect(screen.getByRole('dialog').querySelector('.market-source')).toBeNull()
  }
)

it('falls back on a 404 without a warning and omits non-HTTPS links and invalid artwork', async () => {
  fetchCatalog.mockResolvedValueOnce(new Response(null, { status: 404 }))
  api.entries = [
    {
      ...tutor,
      repo: 'http://github.com/learnlab/tutor',
      docsUrl: 'file:///docs',
      image: 'https://example.org/art.webp'
    }
  ]
  const sheet = await details(tutor.title)
  expect(screen.queryByRole('alert')).toBeNull()
  expect(sheet.queryAllByRole('link')).toHaveLength(0)
  expect(screen.getByRole('dialog').querySelector('img')).toBeNull()
  expect(screen.queryByText(paper.title)).toBeNull()
})
it('shows a skeleton while pending and retries both sources when neither supplied entries', async () => {
  api.error = 'offline'
  api.refresh.mockImplementation(() => {
    api.error = null
  })
  fetchCatalog.mockRejectedValueOnce(new Error('offline'))
  const container = gallery()
  expect(container.querySelector('[data-catalog-skeleton]')).toBeTruthy()
  fireEvent.click(await screen.findByRole('button', { name: 'Try again' }))
  expect(api.refresh).toHaveBeenCalledOnce()
  await screen.findAllByText(paper.description)
  expect(fetchCatalog).toHaveBeenCalledTimes(2)
})
it('uses the first three unranked entries and lets a category narrow the gallery', async () => {
  const unranked = [...rows, { ...paper, name: 'evening', title: 'Evening News' }].map(row => ({
    ...row,
    featured: undefined
  }))
  fetchCatalog.mockResolvedValueOnce(Response.json(unranked))
  const container = gallery()
  await screen.findByText('Evening News')
  const hero = container.querySelector('[data-catalog-section="featured"]')!
  expect(Array.from(hero.querySelectorAll('article'), card => card.dataset.entryId)).toEqual(rows.map(row => row.name))
  const grid = within(container.querySelector<HTMLElement>('[data-catalog-section="agents"]')!)
  expect(grid.queryByRole('button', { name: 'Learning' })).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Filters' }))
  fireEvent.click(await screen.findByRole('button', { name: /^Learning/ }))
  expect(grid.getAllByRole('article')).toHaveLength(1)
  expect(grid.getByText(tutor.title)).toBeTruthy()
})
it('offers a distinct name without treating a name collision as an installation', async () => {
  api.add.mockResolvedValue({ name: 'daily-newspaper-2', warnings: [] })
  const sheet = await details()
  const input = sheet.getByRole<HTMLInputElement>('textbox', { name: 'Agent name' })
  expect(input.value).toBe('Daily Newspaper 2')
  fireEvent.change(input, { target: { value: 'Daily Newspaper' } })
  expect(sheet.getByRole<HTMLButtonElement>('button', { name: 'Add agent' }).disabled).toBe(true)
  // Cancel closes the field too, but the name it will add stays in view.
  fireEvent.click(sheet.getByRole('button', { name: 'Cancel' }))
  expect(sheet.queryByRole('textbox', { name: 'Agent name' })).toBeNull()
  expect(sheet.getByText('Daily Newspaper 2')).toBeTruthy()
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  await sheet.findByRole('button', { name: 'Start chat' })
  expect(api.add).toHaveBeenCalledWith(paper.name, 'daily-newspaper-2', 'Daily Newspaper 2')
  expect(api.chat).not.toHaveBeenCalled()
})
it('keeps an installation after a chat failure and retries only the unsent draft', async () => {
  api.add.mockResolvedValue({ name: 'daily-newspaper-2', warnings: [] })
  api.chat.mockRejectedValueOnce(new Error('Unavailable')).mockResolvedValueOnce(undefined)
  const sheet = await details()
  fireEvent.click(sheet.getByText(paper.starters[0].label))
  expect(api.add).not.toHaveBeenCalled()
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent and open draft' }))
  await sheet.findByRole('alert')
  fireEvent.click(sheet.getByRole('button', { name: 'Open draft' }))
  await waitFor(() => expect(api.chat).toHaveBeenCalledTimes(2))
  expect(api.chat).toHaveBeenLastCalledWith('daily-newspaper-2', paper.starters[0].prompt)
  expect(api.add).toHaveBeenCalledTimes(1)
})
it('uses persisted receipt identity after a rename', async () => {
  api.installed = [{ id: paper.name, name: 'breakfast' }]
  const sheet = await details()
  fireEvent.click(sheet.getByRole('button', { name: 'Start chat' }))
  await waitFor(() => expect(api.chat).toHaveBeenCalledWith('breakfast', undefined))
  expect(api.add).not.toHaveBeenCalled()
})
it('orders featured agents by rank and filters by the actual tier without opening details', async () => {
  const container = gallery()
  await screen.findAllByText('Verified')
  const hero = container.querySelector('[data-catalog-section="featured"]')!
  expect(Array.from(hero.querySelectorAll('article'), card => card.dataset.entryId)).toEqual([tutor.name, paper.name])
  const grid = within(container.querySelector<HTMLElement>('[data-catalog-section="agents"]')!)
  expect(grid.getByText('Official')).toBeTruthy()
  expect(grid.getByText('Verified')).toBeTruthy()
  const tier = grid.getByRole('button', { name: 'Community' })
  expect(tier.closest('.catalog-card-footer')).toBeTruthy()
  fireEvent.click(tier)
  expect(screen.queryByRole('dialog')).toBeNull()
  expect(grid.getAllByRole('article')).toHaveLength(1)
  expect(grid.getByText(tutor.title)).toBeTruthy()
})
it('puts the author, action, tier and version of an agent where plugin cards have them', async () => {
  fetchCatalog.mockResolvedValueOnce(Response.json([{ ...paper, version: '1.0.0' }]))
  api.names = []
  const container = gallery()
  await screen.findAllByText(paper.title)
  const slot = (section: string, name: string) =>
    within(container.querySelector<HTMLElement>(`[data-catalog-section="${section}"] article .${name}`)!)
  const check = (action: string) => {
    for (const section of ['featured', 'agents']) {
      expect(slot(section, 'catalog-card-topline').getByText('@NousResearch')).toBeTruthy()
      const footer = slot(section, 'catalog-card-footer')
      expect(footer.getByRole('button', { name: 'Official' }).getAttribute('data-variant')).toBe('default')
      expect(footer.getByText('v1.0.0')).toBeTruthy()
    }
    const name = `${action}: ${paper.title}`
    expect(slot('agents', 'catalog-card-topline').getByRole('button', { name })).toBeTruthy()
    expect(slot('agents', 'catalog-card-footer').queryByRole('button', { name })).toBeNull()
    expect(slot('featured', 'catalog-hero-action').getByRole('button', { name })).toBeTruthy()
    expect(slot('featured', 'catalog-card-topline').queryByRole('button', { name })).toBeNull()
  }
  check('Add agent')
  api.installed = [{ id: paper.name, name: 'morning' }]
  // Any filter change renders the gallery again with the new copy.
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'x' } })
  fireEvent.change(screen.getByRole('textbox'), { target: { value: '' } })
  await waitFor(() => check('Start chat'))
  expect(slot('agents', 'catalog-card-topline').getByText('Added')).toBeTruthy()
})
it('draws the card of a removed agent without an author or version', async () => {
  api.installed = [{ id: 'gone', name: 'my-copy', display_name: 'Old Friend', recalled: 'Security problem' }]
  gallery()
  const card = (await screen.findByRole('button', { name: 'Old Friend' })).closest('article')!
  const topline = card.querySelector<HTMLElement>('.catalog-card-topline')!
  expect(topline.firstElementChild?.textContent).toBe('')
  expect(within(topline).getByRole('button', { name: 'Start chat: Old Friend' })).toBeTruthy()
  expect(card.querySelector('.catalog-card-footer')?.textContent).toBe('Community')
})
it('uses a friendly name for a separate copy and routes chat and settings to that copy', async () => {
  api.installed = [{ id: paper.name, name: 'daily-newspaper', display_name: 'The Gazette' }]
  api.add.mockResolvedValue({ name: 'cafe-morning', warnings: [] })
  const sheet = await details()
  const settings = () => sheet.getByRole('link', { name: 'Agent settings' }).getAttribute('href')
  expect(settings()).toBe('/settings?agentProfile=daily-newspaper&connection=office')
  fireEvent.click(sheet.getByRole('button', { name: 'Add another copy' }))
  expect(sheet.getByText('This device')).toBeTruthy()
  fireEvent.change(sheet.getByLabelText('Agent name'), { target: { value: 'Café Morning' } })
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  await sheet.findByRole('button', { name: 'Start chat' })
  expect(api.add).toHaveBeenCalledWith(paper.name, 'cafe-morning', 'Café Morning')
  expect(settings()).toBe('/settings?agentProfile=cafe-morning&connection=office')
  fireEvent.click(sheet.getByRole('button', { name: 'Start chat' }))
  await waitFor(() => expect(api.chat).toHaveBeenCalledWith('cafe-morning', undefined))
})
it('offers Rename and discloses plain-language permissions and instructions below the starters', async () => {
  api.names = []
  const sheet = await details()
  expect(sheet.queryByRole('textbox', { name: 'Agent name' })).toBeNull()
  expect(sheet.getByText('@NousResearch')).toBeTruthy()
  expect(screen.getByRole('dialog').querySelector('img')?.getAttribute('src')).toContain('avatar.webp')
  expect(sheet.getByText('Intended tools')).toBeTruthy()
  expect(sheet.getByText('Web search and reading')).toBeTruthy()
  expect(sheet.getByText('Search past chats')).toBeTruthy()
  const disclosure = sheet.getByText('Instructions')
  expect(disclosure.closest('details')?.querySelector('p')?.textContent).toBe(paper.instructions)
  expect(
    sheet.getByText(paper.starters[0].label).compareDocumentPosition(disclosure) & Node.DOCUMENT_POSITION_FOLLOWING
  ).toBeTruthy()
  fireEvent.click(sheet.getByText('Rename'))
  expect(sheet.getByRole<HTMLInputElement>('textbox', { name: 'Agent name' }).value).toBe(paper.title)
})
it('does not carry a selected starter into a different copy', async () => {
  api.installed = [{ id: paper.name, name: 'daily-newspaper', display_name: 'Gazette', starters: [...paper.starters] }]
  const sheet = await details()
  fireEvent.click(sheet.getByText(paper.starters[0].label))
  await sheet.findByText('Open draft')
  fireEvent.click(sheet.getByText('Add another copy'))
  expect(sheet.getByRole('button', { name: 'Add agent' })).toBeTruthy()
  fireEvent.click(sheet.getByText('Cancel'))
  expect(sheet.getByRole('button', { name: 'Start chat' })).toBeTruthy()
})
it('offers an installed copy its own starters, not those of a release it has not applied', async () => {
  const own = { label: 'Weekly recap', prompt: 'Recap my week.' }
  fetchCatalog.mockResolvedValueOnce(Response.json([{ ...paper, version: '2.0' }]))
  api.installed = [{ id: paper.name, name: 'breakfast', version: '1.0', starters: [own] }]
  api.chat.mockResolvedValue(true)
  const sheet = await details()
  expect(sheet.queryByText(paper.starters[0].label)).toBeNull()
  fireEvent.click(sheet.getByRole('button', { name: own.label }))
  fireEvent.click(sheet.getByRole('button', { name: 'Open draft' }))
  await waitFor(() => expect(api.chat).toHaveBeenCalledExactlyOnceWith('breakfast', own.prompt))
})
it('offers no starters on a recalled copy and drops one selected on another copy', async () => {
  const scroll = Element.prototype.scrollIntoView
  Element.prototype.scrollIntoView = vi.fn()
  onTestFinished(() => {
    Element.prototype.scrollIntoView = scroll
  })
  const receipt = { id: paper.name, version: '1.0', starters: [...paper.starters] }
  api.installed = [
    { ...receipt, name: 'active', display_name: 'Active' },
    { ...receipt, name: 'gone', display_name: 'Gone', recalled: 'Security problem' }
  ]
  const sheet = await details()
  async function choose(name: string) {
    fireEvent.keyDown(sheet.getByRole('combobox', { name: 'Your copy' }), { key: 'ArrowDown' })
    fireEvent.click(await screen.findByRole('option', { name }))
  }
  fireEvent.click(sheet.getByRole('button', { name: paper.starters[0].label }))
  expect(sheet.getByRole('button', { name: 'Open draft' })).toBeTruthy()
  await choose('Gone')
  expect(await sheet.findByText('Security problem')).toBeTruthy()
  expect(sheet.queryByText('Conversation starters')).toBeNull()
  expect(sheet.queryByText(paper.starters[0].label)).toBeNull()
  expect(sheet.getByRole('button', { name: 'Start chat' })).toBeTruthy()
  await choose('Active')
  expect((await sheet.findByRole('button', { name: paper.starters[0].label })).getAttribute('aria-pressed')).toBe(
    'false'
  )
  expect(sheet.getByRole('button', { name: 'Start chat' })).toBeTruthy()
})
it('keeps the drawer open if the chat handoff is superseded', async () => {
  api.installed = [{ id: paper.name, name: 'breakfast', starters: [...paper.starters] }]
  api.chat.mockResolvedValue(false)
  const sheet = await details()
  fireEvent.click(sheet.getByText(paper.starters[0].label))
  fireEvent.click(sheet.getByText('Open draft'))
  await waitFor(() => expect(api.chat).toHaveBeenCalledOnce())
  await waitFor(() => expect(sheet.getByRole<HTMLButtonElement>('button', { name: 'Open draft' }).disabled).toBe(false))
  expect(sheet.getByRole('button', { name: paper.starters[0].label }).getAttribute('aria-pressed')).toBe('true')
})
