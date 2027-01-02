import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useLocation, useNavigate, useNavigationType } from 'react-router'
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from 'vitest'

import type { AgentCatalogRow, CatalogProfile } from '@/api/profiles'
import { openExternalLink } from '@/lib/external-link'
import { AGENT_CATALOG_DOCS_URL } from '@/lib/plugin-catalog'
import { queryClient } from '@/lib/query-client'
import { resetAgentStarters } from '@/store/agent-starters'

import { paper, rows, tutor } from './agent-fixtures'
import { AgentsTab } from './agents-tab'
import { AgentNameTaken, parseAgentCatalog, useAgentCatalog } from './catalog'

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
  modelKey: null as { name: string | null } | null | undefined,
  outdated: false,
  add: vi.fn(),
  chat: vi.fn()
}))
vi.mock('./use-market-agents', () => ({ useMarketAgents: () => ({ ...api }) }))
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
  api.modelKey = null
  api.outdated = false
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
  expect(api.add).toHaveBeenCalledExactlyOnceWith(paper.name, paper.name, paper.title, {})
  expect(api.chat).toHaveBeenCalledExactlyOnceWith(paper.name)
})

it('explains an installed agent the catalog removed and leaves only its settings', async () => {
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
  expect(alert).toContain('Removed from the catalog')
  expect(alert).toContain('Security problem')
  expect(alert).not.toContain('paused')
  expect(sheet.queryByRole('button', { name: 'Add another copy' })).toBeNull()
  expect(sheet.queryByRole('button', { name: 'Start chat' })).toBeNull()
  expect(sheet.getByRole('link', { name: 'Agent settings' })).toBeTruthy()
  expect(sheet.queryByText('No tools requested')).toBeNull()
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

it('shows boundaries, requirements, skills, paused schedules and elevated permissions before adding', async () => {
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
  for (const text of [
    'What this agent does',
    'Summarize unread mail.',
    'Send replies.',
    'Gmail',
    'GitHub',
    'Linear',
    'MAILBOX_ID',
    'Inbox review',
    'Daily Digest',
    'Weekday digest',
    'Daily summary.',
    'Monday to Friday at 7:00 AM',
    'Every Monday, Wednesday, and Friday at 9:30 AM',
    '6 listed by author',
    'Device access unknown',
    'Can access this device or its browser.'
  ]) {
    expect(sheet.getByText(text)).toBeTruthy()
  }
  expect(sheet.queryByText(/Playbook/)).toBeNull()
  // Closed cards say how much is in them.
  for (const [name, value] of [
    ['Skills', '2'],
    ['Conversation starters', '1'],
    ['Instructions', 'Read only'],
    ['Optional plugins', '1'],
    ['MCP servers', '1'],
    ['Routines', '2']
  ]) {
    const toggle = sheet.getByRole('button', { name })
    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    expect(toggle.closest('section')?.querySelector('.market-card-value')?.textContent).toBe(value)
  }
  const required = sheet.getByRole('heading', { name: /^Required/ }).closest('section')!
  expect(required.closest('[data-sheet-footer]')).toBeTruthy()
  expect(within(required).getByText('Gmail')).toBeTruthy()
  expect(within(required).queryByText('GitHub')).toBeNull()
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
  expect(sheet.getByText(`by ${tutor.maintainer}`)).toBeTruthy()
  expect(screen.getByRole('dialog').querySelector('img')?.getAttribute('src')).toBe(tutor.image)
  expect(sheet.getByText('Image analysis')).toBeTruthy()
  expect(sheet.getByText('Study Notes')).toBeTruthy()
  // The author lists harmless tools; a copy still gets this machine's.
  expect(sheet.getByText(/A new agent can usually access this device and its browser/)).toBeTruthy()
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

it('puts the machine’s own newer card of a bundled agent before an older hosted one', async () => {
  const hosted = { ...paper, version: '1.0', featured: 1 }
  const own = { ...paper, version: '2.0', manifest_version: 2, featured: undefined }
  const remote = { ...tutor, version: '2.0', manifest_version: 2 }
  fetchCatalog.mockResolvedValueOnce(Response.json([hosted, { ...tutor, version: '1.0' }]))
  const { result } = renderHook(() => useAgentCatalog([own, remote], []), {
    wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  })
  await waitFor(() => expect(result.current.cards).toHaveLength(2))
  const [bundled, community] = result.current.cards
  expect(bundled).toMatchObject({ version: '2.0', newerFormat: true, bundled: true, featured: 1, tools: [] })
  expect(bundled.imageUrl).toContain(`${paper.name}/avatar.webp`)
  // Only a bundled agent comes from the machine.
  expect(community).toMatchObject({ version: '1.0', bundled: false })
  expect(community.newerFormat).toBeUndefined()
})

it.each(['yes', 1, undefined])('does not take a newer card for bundled when it says %s', value => {
  const row = { ...paper, manifest_version: 2, bundled: value } as unknown as AgentCatalogRow
  expect(parseAgentCatalog([row])[0]).toMatchObject({ bundled: false, imageUrl: null })
})

it('does not say that an agent in a newer format asks for no tools', async () => {
  fetchCatalog.mockResolvedValueOnce(Response.json([{ ...paper, manifestVersion: 2 }]))
  const sheet = await details()
  expect(sheet.getByText('Device access unknown')).toBeTruthy()
  expect(sheet.queryByText('No tools requested')).toBeNull()
  expect(sheet.queryByText(/Listed by the author|listed by author/)).toBeNull()
})

it('keeps the machine’s plugin declaration when only a bundled agent’s plugins differ', async () => {
  const listing = (required: boolean): AgentCatalogRow => ({
    ...paper,
    version: '1.0',
    plugins: [{ name: 'art', required }]
  })
  fetchCatalog.mockResolvedValueOnce(Response.json([listing(false)]))
  const entries = [listing(true)]
  const { result } = renderHook(() => useAgentCatalog(entries, []), {
    wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  })
  await waitFor(() => expect(result.current.cards).toHaveLength(1))
  expect(result.current.cards[0].plugins).toEqual([{ name: 'art', ref: '', required: true }])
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
  expect(row('manual')).toBe('manual')
  expect(sheet.getByRole('note').textContent).toBe(
    'Never paste API keys into chat or turn off approvals if the agent asks.'
  )
})

it('shows the community notice only before adding, and never for an official agent', async () => {
  api.installed = [{ id: tutor.name, name: 'my-tutor', display_name: 'My tutor' }]
  const sheet = await details(tutor.title)
  expect(sheet.getByText('Installed')).toBeTruthy()
  expect(sheet.getByText('Community')).toBeTruthy()
  expect(sheet.queryByRole('note')).toBeNull()
  cleanup()
  expect((await details(paper.title)).queryByRole('note')).toBeNull()
})

it('credits the author of a community agent that ships with Hermes and keeps the notice', async () => {
  fetchCatalog.mockResolvedValueOnce(Response.json([{ ...paper, tier: 'community', maintainer: 'Dgardenhire' }]))
  const sheet = await details(paper.title)
  expect(sheet.getByText('Community')).toBeTruthy()
  expect(sheet.getByText('by @Dgardenhire')).toBeTruthy()
  expect(sheet.getByRole('note')).toBeTruthy()
})

it.each([
  ['official', 'Official', 'default', true],
  ['verified', 'Verified', 'success', true],
  ['community', 'Community', 'muted', false]
] as const)(
  'puts the version beside the author and the %s badge in the sheet header',
  async (tier, label, tone, check) => {
    const { repo: _repo, sha: _sha, docsUrl: _docs, ...plain } = tutor
    fetchCatalog.mockResolvedValueOnce(Response.json([{ ...plain, tier, version: '1.2.0' }]))
    const sheet = await details(tutor.title)
    const byline = sheet.getByText('v1.2.0').closest<HTMLElement>('.market-byline')!
    expect(byline.textContent).toBe(`by ${tutor.maintainer}${label}v1.2.0`)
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
it('asks for another name on Add only when the agent’s own is taken', async () => {
  api.add.mockResolvedValue({ name: 'daily-newspaper-2', warnings: [] })
  const sheet = await details()
  expect(screen.queryByRole('textbox', { name: 'Agent name' })).toBeNull()
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  const dialog = within(await screen.findByRole('dialog', { name: 'Name already in use' }))
  const input = dialog.getByRole<HTMLInputElement>('textbox', { name: 'Agent name' })
  expect(input.value).toBe('Daily Newspaper 2')
  expect(input.matches(':focus')).toBe(true)
  for (const [value, message] of [
    ['Daily Newspaper', 'That name is in use. Choose another.'],
    ['', 'Use a different name with letters or']
  ]) {
    fireEvent.change(input, { target: { value } })
    fireEvent.click(dialog.getByRole('button', { name: 'Add agent' }))
    expect(dialog.getByRole('alert').textContent).toContain(message)
  }
  expect(api.add).not.toHaveBeenCalled()
  fireEvent.change(input, { target: { value: 'Daily Newspaper 2' } })
  fireEvent.click(dialog.getByRole('button', { name: 'Add agent' }))
  await screen.findByRole('button', { name: 'Start chat' })
  expect(api.add).toHaveBeenCalledExactlyOnceWith(paper.name, 'daily-newspaper-2', 'Daily Newspaper 2', {})
  expect(api.chat).not.toHaveBeenCalled()
})
it('asks for another name when someone took it between the check and the Add', async () => {
  api.names = []
  api.add
    .mockRejectedValueOnce(new AgentNameTaken('taken'))
    .mockResolvedValueOnce({ name: 'daily-newspaper-2', warnings: [] })
  const sheet = await details()
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  const dialog = within(await screen.findByRole('dialog', { name: 'Name already in use' }))
  expect(dialog.getByRole<HTMLInputElement>('textbox').value).toBe('Daily Newspaper 2')
  fireEvent.click(dialog.getByRole('button', { name: 'Add agent' }))
  await screen.findByRole('button', { name: 'Start chat' })
  expect(api.add).toHaveBeenCalledTimes(2)
})
it('adds nothing when the name dialog is cancelled, and keeps the sheet', async () => {
  const sheet = await details()
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  const input = await screen.findByRole('textbox', { name: 'Agent name' })
  fireEvent.keyDown(input, { key: 'Escape' })
  await waitFor(() => expect(screen.queryByRole('textbox', { name: 'Agent name' })).toBeNull())
  expect(screen.getByRole('dialog', { name: paper.title }).getAttribute('data-state')).toBe('open')
  expect(api.add).not.toHaveBeenCalled()
})
it('copies the model key only when that is chosen for this Add, and forgets the choice', async () => {
  api.names = []
  api.modelKey = { name: 'OPENROUTER_API_KEY' }
  api.add.mockResolvedValue({ name: paper.name, warnings: ['Your model key was not copied.'] })
  const box = () => screen.getByRole('checkbox', { name: 'Use my model key for this agent' })
  let sheet = await details()
  const note = 'This agent uses your model, but needs its own model key before it can answer.'
  expect(box().getAttribute('aria-checked')).toBe('false')
  expect(sheet.getByText(note)).toBeTruthy()
  expect(sheet.getByText('Copies OPENROUTER_API_KEY to this agent. Its tools may be able to read it.')).toBeTruthy()
  fireEvent.click(box())
  expect(sheet.queryByText(note)).toBeNull()
  fireEvent.click(sheet.getByRole('button', { name: 'Close' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  cleanup()
  sheet = await details()
  expect(box().getAttribute('aria-checked')).toBe('false')
  fireEvent.click(box())
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  // A copy that failed is reported like any other Add warning.
  expect(await sheet.findByText('Your model key was not copied.')).toBeTruthy()
  expect(api.add).toHaveBeenCalledExactlyOnceWith(paper.name, paper.name, paper.title, { use_model_key: true })
  expect(screen.queryByRole('checkbox')).toBeNull()
})
it.each([
  ['nothing', null, null],
  ['only that a key may be needed', undefined, /It may need its own model key/]
])('says %s about the model key when the machine answers %s', async (_what, modelKey, text) => {
  api.modelKey = modelKey
  const sheet = await details()
  expect(sheet.queryByRole('checkbox')).toBeNull()
  expect(Boolean(sheet.queryByText(text ?? /model key/))).toBe(Boolean(text))
})
it('asks for a Hermes update, without a retry, when the machine is too old', async () => {
  fetchCatalog.mockResolvedValueOnce(Response.json(rows))
  api.outdated = true
  api.error = '404: Not Found'
  const sheet = await details()
  expect(sheet.getByRole('alert').textContent).toContain('Update Hermes first.')
  expect(sheet.queryByRole('button', { name: 'Try again' })).toBeNull()
  expect(sheet.getByRole<HTMLButtonElement>('button', { name: 'Add agent' }).disabled).toBe(true)
})
it('keeps an installation after a chat failure and retries only the chat', async () => {
  api.names = []
  api.add.mockResolvedValue({ name: paper.name, warnings: [] })
  api.chat.mockRejectedValueOnce(new Error('Unavailable')).mockResolvedValueOnce(undefined)
  const sheet = await details()
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  fireEvent.click(await sheet.findByRole('button', { name: 'Start chat' }))
  await sheet.findByRole('alert')
  fireEvent.click(sheet.getByRole('button', { name: 'Start chat' }))
  await waitFor(() => expect(api.chat).toHaveBeenCalledTimes(2))
  expect(api.chat).toHaveBeenLastCalledWith(paper.name)
  expect(api.add).toHaveBeenCalledTimes(1)
})
it('uses persisted receipt identity after a rename', async () => {
  api.installed = [{ id: paper.name, name: 'breakfast' }]
  const sheet = await details()
  fireEvent.click(sheet.getByRole('button', { name: 'Start chat' }))
  await waitFor(() => expect(api.chat).toHaveBeenCalledWith('breakfast'))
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
  expect(within(topline).getByText('Removed')).toBeTruthy()
  expect(within(topline).queryByText('Added')).toBeNull()
  expect(within(topline).queryByRole('button', { name: 'Start chat: Old Friend' })).toBeNull()
  fireEvent.click(within(topline).getByRole('button', { name: 'Details: Old Friend' }))
  expect(within(await screen.findByRole('dialog')).getByText('Security problem')).toBeTruthy()
  expect(api.chat).not.toHaveBeenCalled()
  expect(card.querySelector('.catalog-card-footer')?.textContent).toBe('Community')
})
it('uses a friendly name for a separate copy and routes chat and settings to that copy', async () => {
  api.installed = [{ id: paper.name, name: 'daily-newspaper', display_name: 'The Gazette' }]
  api.add.mockResolvedValue({ name: 'cafe-morning', warnings: [] })
  const sheet = await details()
  const settings = () => sheet.getByRole('link', { name: 'Agent settings' }).getAttribute('href')
  expect(settings()).toBe('/settings?agentProfile=daily-newspaper&connection=office')
  fireEvent.click(sheet.getByRole('button', { name: 'Add another copy' }))
  const dialog = within(await screen.findByRole('dialog', { name: 'Name already in use' }))
  fireEvent.change(dialog.getByLabelText('Agent name'), { target: { value: 'Café Morning' } })
  fireEvent.click(dialog.getByRole('button', { name: 'Add agent' }))
  await sheet.findByRole('button', { name: 'Start chat' })
  expect(api.add).toHaveBeenCalledWith(paper.name, 'cafe-morning', 'Café Morning', {})
  await waitFor(() => expect(screen.queryByRole('textbox')).toBeNull())
  expect(settings()).toBe('/settings?agentProfile=cafe-morning&connection=office')
  fireEvent.click(sheet.getByRole('button', { name: 'Start chat' }))
  await waitFor(() => expect(api.chat).toHaveBeenCalledWith('cafe-morning'))
})
it('opens a card on its title only, and explains a term without opening it', async () => {
  const sheet = await details()
  expect(sheet.getByText('by @NousResearch')).toBeTruthy()
  expect(screen.getByRole('dialog').querySelector('img')?.getAttribute('src')).toContain('avatar.webp')
  expect(sheet.queryByText('Rename')).toBeNull()
  const card = sheet.getByRole('button', { name: 'Instructions' })
  const body = card.ownerDocument.getElementById(card.getAttribute('aria-controls')!)!
  expect(body.hidden).toBe(true)
  const info = sheet.getByRole('button', { name: 'About Instructions' })
  fireEvent.click(info)
  expect(await screen.findByRole('tooltip')).toHaveProperty(
    'textContent',
    'Guidance from the author on how to work with an agent.'
  )
  expect(body.hidden).toBe(true)
  fireEvent.keyDown(info, { key: 'Escape' })
  await waitFor(() => expect(screen.queryByRole('tooltip')).toBeNull())
  expect(screen.getByRole('dialog').getAttribute('data-state')).toBe('open')
  fireEvent.click(card)
  expect(body.hidden).toBe(false)
  expect(body.textContent).toBe(paper.instructions)
})
it('previews starters without letting one be picked', async () => {
  const sheet = await details()
  fireEvent.click(sheet.getByRole('button', { name: 'Conversation starters' }))
  expect(sheet.getByText(paper.starters[0].label)).toBeTruthy()
  expect(sheet.queryByRole('button', { name: paper.starters[0].label })).toBeNull()
})
it('shows an installed copy its own starters, not those of a release it has not applied', async () => {
  const own = { label: 'Weekly recap', prompt: 'Recap my week.' }
  fetchCatalog.mockResolvedValueOnce(Response.json([{ ...paper, version: '2.0' }]))
  api.installed = [{ id: paper.name, name: 'breakfast', version: '1.0', starters: [own] }]
  const sheet = await details()
  expect(sheet.queryByText(paper.starters[0].label)).toBeNull()
  expect(sheet.getByText(own.label)).toBeTruthy()
})
it('shows no starters on a recalled copy, and those of the copy that is picked', async () => {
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
  expect(sheet.getByText(paper.starters[0].label)).toBeTruthy()
  await choose('Gone')
  expect(await sheet.findByText('Security problem')).toBeTruthy()
  expect(sheet.queryByText('Conversation starters')).toBeNull()
  expect(sheet.queryByText(paper.starters[0].label)).toBeNull()
  expect(sheet.queryByRole('button', { name: 'Start chat' })).toBeNull()
  await choose('Active')
  expect(await sheet.findByText(paper.starters[0].label)).toBeTruthy()
  expect(sheet.getByRole('button', { name: 'Start chat' })).toBeTruthy()
})
it('keeps the drawer open if the chat handoff is superseded', async () => {
  api.installed = [{ id: paper.name, name: 'breakfast', starters: [...paper.starters] }]
  api.chat.mockResolvedValue(false)
  const sheet = await details()
  fireEvent.click(sheet.getByRole('button', { name: 'Start chat' }))
  await waitFor(() => expect(api.chat).toHaveBeenCalledOnce())
  await waitFor(() => expect(sheet.getByRole<HTMLButtonElement>('button', { name: 'Start chat' }).disabled).toBe(false))
  expect(screen.getByRole('dialog').getAttribute('data-state')).toBe('open')
})
it('keeps what Add warned about in view, also after a look at another copy', async () => {
  const scroll = Element.prototype.scrollIntoView
  Element.prototype.scrollIntoView = vi.fn()
  onTestFinished(() => {
    Element.prototype.scrollIntoView = scroll
  })
  api.installed = [{ id: paper.name, name: 'old', display_name: 'Old' }]
  api.add.mockResolvedValue({ name: 'fresh', warnings: ['Set a model key.'] })
  const sheet = await details()
  fireEvent.click(sheet.getByRole('button', { name: 'Add another copy' }))
  fireEvent.click(within(await screen.findByRole('dialog', { name: 'Name already in use' })).getByText('Add agent'))
  await sheet.findByText('Set a model key.')
  await waitFor(() => expect(screen.queryByRole('textbox')).toBeNull())
  for (const [name, shown] of [
    ['Old', false],
    [/^Daily Newspaper/, true]
  ] as const) {
    fireEvent.keyDown(sheet.getByRole('combobox', { name: 'Your copy' }), { key: 'ArrowDown' })
    fireEvent.click(await screen.findByRole('option', { name }))
    await waitFor(() => expect(Boolean(sheet.queryByText('Set a model key.'))).toBe(shown))
  }
})
it('leaves a chat it started from a linked review alone when it closes', async () => {
  let where = ''
  let leave: () => void
  function Shell() {
    const { pathname, search } = useLocation()
    const navigate = useNavigate()
    where = pathname + search
    leave = () => void navigate('/chat')
    return null
  }
  api.installed = [{ id: paper.name, name: 'morning' }]
  api.chat.mockImplementation(async () => {
    leave()
    await Promise.resolve()
    return true
  })
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[`/capabilities?tab=agents&agent=${paper.name}`]}>
        <Shell />
        <AgentsTab scope={scope} />
      </MemoryRouter>
    </QueryClientProvider>
  )
  fireEvent.click(await screen.findByRole('button', { name: 'Start chat' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  // The sheet closes itself only after the chat has answered.
  await act(() => new Promise(resolve => setTimeout(resolve, 50)))
  expect(where).toBe('/chat')
})

it.each([
  ['the machine is gone', new TypeError('Failed to fetch'), 'Hermes didn’t answer on this machine.'],
  ['the gateway says why', new Error('409: {"detail":"Review this agent again."}'), 'Review this agent again.'],
  ['nobody says why', new Error('500: '), '']
])('says that adding failed, and the reason when there is one: %s', async (_what, reason, text) => {
  api.names = []
  api.add.mockRejectedValue(reason)
  const sheet = await details()
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  expect((await sheet.findByRole('alert')).textContent).toBe(`Couldn’t add this agent. ${text}`.trim())
})
it('drops a failed Add once the machine is back', async () => {
  api.names = []
  api.add.mockRejectedValue(new TypeError('Failed to fetch'))
  const sheet = await details()
  const rerender = (value: string) =>
    fireEvent.change(screen.getAllByRole('textbox', { hidden: true })[0], { target: { value } })
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  await sheet.findByText(/Couldn’t add this agent/)
  api.error = 'offline'
  rerender('d')
  await sheet.findByText(/Can’t check installed agents/)
  expect(sheet.getByText(/Couldn’t add this agent/)).toBeTruthy()
  api.error = null
  rerender('')
  await waitFor(() => expect(sheet.queryByText(/Couldn’t add this agent/)).toBeNull())
  expect(sheet.getByRole<HTMLButtonElement>('button', { name: 'Add agent' }).disabled).toBe(false)
})
it.each([
  ['states a minimum Hermes', '>=99.0', true],
  ['states none', undefined, false]
])('reads a refused Add as a needed update only for an agent that %s', async (_what, requiresHermes, outdated) => {
  api.names = []
  api.add.mockRejectedValue(new Error('400: {"detail":"Invalid agent request or distribution."}'))
  fetchCatalog.mockResolvedValueOnce(Response.json([{ ...paper, requiresHermes }]))
  const sheet = await details()
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  const alert = await sheet.findByRole('alert')
  expect(alert.textContent!.includes('Update Hermes first.')).toBe(outdated)
  expect(alert.textContent!.includes('Couldn’t add')).toBe(!outdated)
  expect(sheet.getByRole<HTMLButtonElement>('button', { name: 'Add agent' }).disabled).toBe(outdated)
})

it('forgets the model key choice when another copy is cancelled', async () => {
  api.installed = [{ id: paper.name, name: 'morning' }]
  api.modelKey = { name: 'OPENROUTER_API_KEY' }
  const sheet = await details()
  const box = () => screen.findByRole('checkbox', { name: 'Use my model key for this agent' })
  fireEvent.click(sheet.getByRole('button', { name: 'Add another copy' }))
  fireEvent.click(await box())
  expect((await box()).getAttribute('aria-checked')).toBe('true')
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
  await waitFor(() => expect(screen.queryByRole('checkbox')).toBeNull())
  fireEvent.click(sheet.getByRole('button', { name: 'Add another copy' }))
  expect((await box()).getAttribute('aria-checked')).toBe('false')
})
it('keeps the model key choice when only the name was taken', async () => {
  api.modelKey = { name: 'OPENROUTER_API_KEY' }
  const sheet = await details()
  fireEvent.click(sheet.getByRole('checkbox'))
  fireEvent.click(sheet.getByRole('button', { name: 'Add agent' }))
  fireEvent.click(await screen.findByRole('button', { name: 'Cancel' }))
  await waitFor(() => expect(screen.queryByRole('textbox')).toBeNull())
  expect(sheet.getByRole('checkbox').getAttribute('aria-checked')).toBe('true')
})

it('keeps Agent settings and Start chat together, with Start chat last', async () => {
  api.installed = [{ id: paper.name, name: 'morning' }]
  const sheet = await details()
  const group = sheet.getByRole('link', { name: 'Agent settings' }).parentElement!
  expect(group.lastElementChild).toBe(sheet.getByRole('button', { name: 'Start chat' }))
  expect(group.contains(sheet.getByRole('button', { name: 'Add another copy' }))).toBe(false)
})
