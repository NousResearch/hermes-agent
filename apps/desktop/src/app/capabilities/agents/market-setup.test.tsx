import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type { AgentPluginDecl, CatalogPluginReport, CatalogRequirement, CatalogSetup } from '@/api/profiles'
import * as hermes from '@/hermes'
import { queryClient } from '@/lib/query-client'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import * as gateway from '@/store/gateway'
import { pageStorage } from '@/test/page-storage'

import { paper, tutor } from './agent-fixtures'
import { AgentsTab } from './agents-tab'
import { parseAgentCatalog } from './catalog'

const original = { bridge: window.hermesDesktop, scope: $apiRequestScope.get(), registry: $connectionsRegistry.get() }
const catalog = '/api/profiles/catalog'
const ref = 'a'.repeat(40)
const entry = {
  ...paper,
  version: '2.0',
  bundled: false,
  repo: tutor.repo,
  sha: tutor.sha,
  plugins: [{ name: 'art', ref, required: false }] as AgentPluginDecl[],
  skills: [{ name: 'draw', title: 'Draw scenes' }]
}
const id = entry.name
const connectionId = 'studio'
const scope = {
  profile: { connectionId, profile: 'work' },
  key: 'studio::work',
  value: 'work',
  crossBackend: true,
  options: [],
  onChange: vi.fn()
}
const plugin = (profile: string): CatalogPluginReport => ({
  profile,
  name: 'art',
  ref,
  catalog_ref: ref,
  required: false,
  identifier: 'org/art',
  title: 'Art tools',
  description: 'Uses credits per image.',
  installed: false,
  enabled: false,
  ready: false,
  status: profile === 'work' ? 'preview' : 'missing',
  action: profile === 'work' ? null : 'review_install'
})
const setup = (name: string | null): CatalogSetup => ({
  id,
  name,
  version: '2.0',
  plugins: [plugin(name ?? 'work')],
  requirements: [],
  update: null
})
const api = vi.fn()
const rpc = vi.fn()
const check = vi.fn()
const apply = vi.fn()
const posts = () => api.mock.calls.map(([call]) => call).filter(call => call.method === 'POST')
function mount(
  names: string[] = [],
  read: (name: string | null) => CatalogSetup | Promise<CatalogSetup> = setup,
  client = queryClient,
  machine = connectionId,
  extra?: (req: { path: string; method?: string; body?: unknown; connectionId?: string; profile?: string }) => unknown,
  item = entry,
  { url = `/?agent=${id}`, listed }: { url?: string; listed?: Promise<unknown> } = {}
) {
  if (item !== entry) {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => Response.json([item]))
    )
  }
  api.mockImplementation(async req => {
    const { path, method, body } = req
    if (path === '/api/profiles') {
      return { profiles: names.map(name => ({ name })) }
    }
    if (path === catalog && method === 'POST') {
      names.push(body.name)
      return { name: body.name, warnings: [] }
    }
    if (path === catalog) {
      await listed
      return { entries: [item], installed: names.map(name => ({ id, name, display_name: name })) }
    }
    if (path.startsWith(`${catalog}/setup?`)) {
      return read(new URLSearchParams(path.split('?')[1]).get('name'))
    }
    if (path === `${catalog}/setup` && method === 'POST') {
      return check(body)
    }
    if (path === `${catalog}/update` && method === 'POST') {
      return apply(body)
    }
    if (extra) {
      return extra(req)
    }
    throw new Error(`unexpected request: ${method ?? 'GET'} ${path}`)
  })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[url]}>
        <AgentsTab
          scope={{ ...scope, key: `${machine}::work`, profile: { ...scope.profile, connectionId: machine } }}
        />
      </MemoryRouter>
    </QueryClientProvider>
  )
}
const button = (name: string) => screen.findByRole<HTMLButtonElement>('button', { name })
async function click(name: string) {
  const target = await button(name)
  await waitFor(() => expect(target.disabled).toBe(false))
  fireEvent.click(target)
}
beforeEach(() => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => Response.json([entry]))
  )
  window.hermesDesktop = {
    api,
    getAgentRoster: async () => ({ agents: [], sources: [] })
  } as unknown as Window['hermesDesktop']
  $apiRequestScope.set({ connectionId: 'other', profile: 'default' })
  $connectionsRegistry.set({
    version: 2,
    primary: 'other',
    secureTokenStorage: true,
    connections: [connectionId, 'second'].map(id => ({
      id,
      kind: 'remote',
      label: 'Studio host',
      tokenSet: false,
      tokenPreview: null
    }))
  })
  vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(rpc)
})
afterEach(() => {
  cleanup()
  queryClient.clear()
  window.localStorage.clear()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  api.mockReset()
  rpc.mockReset()
  check.mockReset()
  apply.mockReset()
  window.hermesDesktop = original.bridge
  $apiRequestScope.set(original.scope)
  $connectionsRegistry.set(original.registry)
})

it('discloses cost before Add and installs nothing by itself', async () => {
  mount()
  const sheet = within(await screen.findByRole('dialog'))
  await sheet.findByText(/Paid service charges may apply\./)
  expect(sheet.getByText('Draw scenes')).toBeTruthy()
  expect(sheet.queryByRole('button', { name: 'Review plugin' })).toBeNull()
  expect(posts()).toEqual([])
  await click('Add agent')
  await button('Start chat')
  await click('Skip for now')
  await sheet.findByText('Skipped')
  expect(posts()).toEqual([
    expect.objectContaining({
      path: catalog,
      connectionId,
      profile: 'work',
      body: { id, name: id, display_name: paper.title, expected_version: '2.0', expected_sha: tutor.sha }
    })
  ])
  expect(api).toHaveBeenCalledWith(
    expect.objectContaining({ connectionId, profile: id, path: `${catalog}/setup?id=${id}&name=${id}` })
  )
  expect(rpc).not.toHaveBeenCalled()
  expect(await button('Review plugin')).toBeTruthy()
})

it('adds the machine’s bundled release while the hosted feed lists a newer one', async () => {
  const own = { ...entry, version: '1.0', bundled: true, repo: '', sha: '' }
  const hosted = { ...own, version: '2.0', plugins: [{ name: 'art', ref: 'b'.repeat(40), required: false }] }
  queryClient.setQueryData(['public-catalog', 'agents'], parseAgentCatalog([hosted]))
  mount([], name => ({ ...setup(name), version: '1.0' }), queryClient, connectionId, undefined, own)
  // The sheet starts again on the machine's release, so look the button up each time.
  await waitFor(() => expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Add agent' }).disabled).toBe(false))
  await click('Add agent')
  await waitFor(() => expect(posts()).toHaveLength(1))
  expect(posts()[0].body).toMatchObject({ id, expected_version: '1.0' })
})

it.each([
  ['version', '2.0', false],
  ['plugin requirement', '1.0', true]
])('moves a sheet opened early to the machine’s release when its %s differs', async (_what, version, required) => {
  const own = { ...entry, version: '1.0', bundled: true, repo: '', sha: '' }
  const hosted = { ...own, version, plugins: [{ name: 'art', required }] }
  queryClient.setQueryData(['public-catalog', 'agents'], parseAgentCatalog([hosted]))
  const listed = Promise.withResolvers<void>()
  const read = (name: string | null) => ({ ...setup(name), version: '1.0' })
  mount([], read, queryClient, connectionId, undefined, own, { url: '/', listed: listed.promise })
  // The same card is in the featured row and in the list.
  fireEvent.click(screen.getAllByRole('button', { name: paper.title })[0])
  const add = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Add agent' })
  expect(within(screen.getByRole('dialog')).getByText(`v${version}`)).toBeTruthy()
  expect(add().disabled).toBe(true)
  listed.resolve()
  await waitFor(() => expect(add().disabled).toBe(false))
  expect(within(screen.getByRole('dialog')).getByText('v1.0')).toBeTruthy()
  fireEvent.click(add())
  await waitFor(() => expect(posts()).toHaveLength(1))
  expect(posts()[0].body).toMatchObject({ id, expected_version: '1.0' })
  // Closing still works, and nothing reopens it.
  await click('Close')
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
})

const nameBox = () => screen.queryByRole<HTMLInputElement>('textbox', { name: 'Agent name' })

it.each(['Cancel', 'Escape'])('returns from another copy to the existing one with %s', async way => {
  mount(['copy-a'])
  await click('Add another copy')
  fireEvent.change(nameBox()!, { target: { value: 'Evening Digest' } })
  if (way === 'Cancel') {
    await click('Cancel')
  } else {
    fireEvent.keyDown(nameBox()!, { key: 'Escape' })
  }
  await waitFor(() => expect(nameBox()).toBeNull())
  expect(await button('Start chat')).toBeTruthy()
  expect(screen.getByText('Installed')).toBeTruthy()
  await click('Add another copy')
  expect(nameBox()?.value).toBe(paper.title)
})

function simulateReview(onInstall: () => void) {
  rpc.mockImplementation(async (_machine, _profile, method, params) => {
    if (method === 'plugins.catalog.lookup') {
      return { status: 'found', entry: { name: 'art', repo: 'org/art', sha: ref } }
    }
    if (params.action === 'inspect') {
      return {
        ok: true,
        agent: true,
        desktop: false,
        sha: ref,
        capabilities: {
          declared: ['conversation.cards'],
          descriptions: { 'conversation.cards': 'Post cards' },
          hash: 'f'.repeat(64)
        }
      }
    }
    if (params.action === 'install') {
      onInstall()
      return { ok: true, plugin_name: 'art', enabled: true }
    }
    return { plugins: [] }
  })
}

it('prepares and verifies a skipped plugin, including decline and retry, on the selected receipt', async () => {
  const profile = 'copy-a'
  const row = plugin(profile)
  mount([profile], name => ({ ...setup(name), plugins: [{ ...row }] }))
  simulateReview(() =>
    Object.assign(row, {
      status: 'needs_setup',
      action: 'configure',
      installed: true,
      enabled: true,
      missing_env: ['ART_KEY']
    })
  )
  check.mockImplementation(({ outcome }) => ({ plugin: { ...row, ...(outcome ? { attempt: outcome } : {}) } }))
  await click('Skip for now')
  await screen.findByText('Skipped')
  await click('Review plugin')
  await screen.findByText('Post cards')
  expect(rpc.mock.calls.some(call => call[3].action === 'install')).toBe(false)
  await click('Cancel')
  await screen.findByText('Declined')
  await click('Review plugin')
  await click('Install')
  await screen.findByText('Credentials needed')
  expect(screen.getByText('ART_KEY')).toBeTruthy()
  expect(screen.getByText('0 of 1 set up')).toBeTruthy()
  const request = { id, name: profile, plugin: 'art', ref }
  expect(posts().map(call => call.body)).toEqual([
    { ...request, phase: 'prepare' },
    { ...request, phase: 'verify', outcome: 'declined' },
    { ...request, phase: 'prepare' },
    { ...request, phase: 'verify', outcome: 'done' }
  ])
  expect(posts().every(call => call.connectionId === connectionId && call.profile === profile)).toBe(true)
  expect(rpc.mock.calls.every(([machine, name]) => machine === connectionId && name === profile)).toBe(true)
})

it('finishes install and approval when the plugin catalog moves in between', async () => {
  const profile = 'copy-a'
  const row = plugin(profile)
  const moved = (char: string) => ({ ref: char.repeat(40), catalog_ref: char.repeat(40) })
  mount([profile], name => ({ ...setup(name), plugins: [{ ...row }] }))
  simulateReview(() =>
    Object.assign(row, moved('b'), {
      status: 'needs_setup',
      action: 'configure',
      missing_env: ['ART_KEY'],
      installed: true,
      enabled: true,
      installed_ref: ref,
      plugin_key: 'scenes'
    })
  )
  check.mockImplementation(({ phase }) => {
    if (phase === 'approve') {
      Object.assign(row, moved('c'), { status: 'ready', action: null, ready: true, pending_capabilities: [] })
    }
    return { plugin: { ...row, ...(phase === 'prepare' ? {} : { attempt: 'restart_required' }) } }
  })
  await click('Review plugin')
  await click('Install')
  await screen.findByText('Restart required')
  Object.assign(row, {
    status: 'needs_consent',
    action: 'review_capabilities',
    missing_env: [],
    pending_capabilities: ['conversation.cards']
  })
  await click('Refresh')
  await click('Configure')
  await click('Approve & enable')
  await screen.findByText('Restart required')
  expect(posts().map(call => [call.body.phase, call.body.ref])).toEqual([
    ['prepare', ref],
    ['verify', ref],
    ['approve', 'b'.repeat(40)]
  ])
  expect(posts()[2].body.installed_ref).toBe(ref)
})

it.each([
  ['verify', ref, 'Restart required'],
  ['approve', ref, 'Restart required'],
  ['interrupted verify', ref, 'Check status before retrying'],
  ['verify', 'c'.repeat(40), '1 of 1 set up'],
  ['approve', 'c'.repeat(40), '1 of 1 set up']
])('carries the %s outcome past a catalog move only to the same install (%s)', async (step, installed, shown) => {
  const profile = 'copy-a'
  const row: CatalogPluginReport = { ...plugin(profile), installed_ref: '' }
  const ready = { status: 'ready', action: null, installed: true, enabled: true, ready: true, installed_ref: ref }
  if (step === 'approve') {
    Object.assign(row, ready, {
      status: 'needs_consent',
      action: 'review_capabilities',
      ready: false,
      plugin_key: 'scenes',
      pending_capabilities: ['conversation.cards']
    })
  }
  mount([profile], name => ({ ...setup(name), plugins: [{ ...row }] }))
  simulateReview(() => Object.assign(row, ready))
  check.mockImplementation(({ phase }) => {
    if (phase === 'prepare') {
      return { plugin: { ...row } }
    }
    Object.assign(row, ready, { pending_capabilities: [] })
    const reply = { ...row, attempt: 'restart_required' }
    Object.assign(row, { ref: 'b'.repeat(40), catalog_ref: 'b'.repeat(40), installed_ref: installed })
    if (step === 'interrupted verify') {
      throw new Error('Request timed out')
    }
    return { plugin: reply }
  })
  if (step === 'approve') {
    await click('Configure')
    await click('Approve & enable')
  } else {
    await click('Review plugin')
    await click('Install')
  }
  await screen.findByText(shown)
})

function reopen(row: CatalogPluginReport, machine = connectionId) {
  cleanup()
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  onTestFinished(() => client.clear())
  mount([row.profile], name => ({ ...setup(name), plugins: [row] }), client, machine)
}

it('restores an optional skip only for that machine, copy, plugin and pin, and clears it on retry', async () => {
  const row = plugin('copy-a')
  reopen(row)
  await click('Skip for now')
  await screen.findByText('Skipped')
  reopen(row)
  await screen.findByText('Skipped')
  const pin = 'b'.repeat(40)
  for (const other of [
    plugin('copy-b'),
    { ...row, ref: pin, catalog_ref: pin },
    { ...row, identifier: 'org/other' },
    { ...row, required: true },
    { ...row, requires_env: ['NEW_KEY'] }
  ]) {
    reopen(other)
    await button('Review plugin')
    expect(screen.queryByText('Skipped')).toBeNull()
  }
  reopen(row, 'second')
  await button('Skip for now')
  expect(posts()).toEqual([])
  expect(rpc).not.toHaveBeenCalled()
  reopen(row)
  await screen.findByText('Skipped')
  check.mockResolvedValue({ plugin: row })
  simulateReview(vi.fn())
  await click('Review plugin')
  await screen.findByText('Post cards')
  reopen(row)
  await button('Skip for now')
})

it('forgets the optional skip once ready, even if the same plugin goes missing again', async () => {
  const row = plugin('copy-a')
  reopen(row)
  await click('Skip for now')
  await screen.findByText('Skipped')
  const ready = { ...row, status: 'ready', action: null, installed: true, enabled: true, ready: true }
  let current = row
  cleanup()
  mount([row.profile], name => ({ ...setup(name), plugins: [current] }))
  await screen.findByText('Skipped')
  current = ready
  await click('Refresh')
  await screen.findByText('1 of 1 set up')
  current = row
  await click('Refresh')
  await button('Skip for now')
  reopen(row)
  await button('Skip for now')
})

it('keeps a skip usable in the sheet when local storage is unavailable', async () => {
  const unavailable = () => {
    throw new Error('storage disabled')
  }
  vi.spyOn(pageStorage(), 'getItem').mockImplementation(unavailable)
  vi.spyOn(pageStorage(), 'setItem').mockImplementation(unavailable)
  reopen(plugin('copy-a'))
  await click('Skip for now')
  await screen.findByText('Skipped')
  await button('Review plugin')
  expect(posts()).toEqual([])
})

it('does not transfer an old skip to a fresh Add reusing the deleted copy name', async () => {
  reopen(plugin(id))
  await click('Skip for now')
  await screen.findByText('Skipped')
  cleanup()
  mount([])
  await click('Add agent')
  await button('Review plugin')
  expect(screen.queryByText('Skipped')).toBeNull()
})

it('refuses changed review state before gateway inspection and retries with a fresh report', async () => {
  mount(['copy-a'])
  check
    .mockResolvedValueOnce({ plugin: { ...plugin('copy-a'), identifier: 'org/changed' } })
    .mockResolvedValue({ plugin: plugin('copy-a') })
  simulateReview(vi.fn())
  await click('Review plugin')
  await screen.findByText('Couldn’t verify this version. Refresh before trying again.')
  expect(rpc).not.toHaveBeenCalled()
  await click('Try again')
  await screen.findByText('Post cards')
  expect(check).toHaveBeenCalledTimes(2)
})

it('reviews pending plugin permissions in-app and approves strictly on the selected copy', async () => {
  const profile = 'copy-b'
  const row: CatalogPluginReport = {
    ...plugin(profile),
    installed: true,
    enabled: true,
    installed_ref: ref,
    status: 'needs_consent',
    action: 'review_capabilities',
    plugin_key: 'scenes',
    pending_capabilities: ['conversation.cards'],
    pending_capability_descriptions: { 'conversation.cards': 'Post display-only cards.' }
  }
  mount([profile], name => ({ ...setup(name), plugins: [{ ...row }] }))
  check.mockImplementation(() => {
    Object.assign(row, { status: 'ready', action: null, ready: true, pending_capabilities: [] })
    return { plugin: { ...row, attempt: 'done' } }
  })
  await click('Configure')
  await screen.findByText('Post display-only cards.')
  expect(screen.getByText('Applies only to copy-b.')).toBeTruthy()
  expect(screen.queryByText(/^hermes /)).toBeNull()
  expect(posts()).toEqual([])
  expect(rpc).not.toHaveBeenCalled()
  await click('Cancel')
  expect(screen.queryByRole('button', { name: 'Approve & enable' })).toBeNull()
  expect(posts()).toEqual([])
  await click('Configure')
  await click('Approve & enable')
  await screen.findByText('1 of 1 set up')
  expect(posts()).toEqual([
    expect.objectContaining({
      connectionId,
      profile,
      path: `${catalog}/setup`,
      body: {
        id,
        name: profile,
        plugin: 'art',
        ref,
        installed_ref: ref,
        phase: 'approve',
        capabilities: ['conversation.cards']
      }
    })
  ])
  expect(rpc).not.toHaveBeenCalled()
})

it('falls back to the scoped CLI when the backend rejects in-app permission approval', async () => {
  const profile = 'copy-b'
  mount([profile], name => ({
    ...setup(name),
    plugins: [
      {
        ...plugin(profile),
        installed: true,
        enabled: true,
        installed_ref: ref,
        status: 'needs_consent',
        action: 'review_capabilities',
        plugin_key: 'scenes',
        pending_capabilities: ['conversation.cards']
      }
    ]
  }))
  check.mockRejectedValueOnce(new Error('422: Unprocessable Entity'))
  await click('Configure')
  await click('Approve & enable')
  await screen.findByText('hermes profile setup copy-b')
  expect(screen.getByText(/review each permission/).textContent).toContain('Studio host')
  await click('Skip for now')
  await screen.findByText('Skipped')
  await click('Configure')
  await screen.findByText('hermes profile setup copy-b')
  await button('Skip for now')
  expect(rpc).not.toHaveBeenCalled()
})

it('discards a late read when switching copies and scopes skips to a single copy', async () => {
  // Radix scrolls the active option into view; jsdom has no layout engine.
  const scroll = Element.prototype.scrollIntoView
  Element.prototype.scrollIntoView = vi.fn()
  onTestFinished(() => {
    Element.prototype.scrollIntoView = scroll
  })
  const late = Promise.withResolvers<CatalogSetup>()
  let first = true
  mount(['copy-a', 'copy-b'], name => {
    if (name === 'copy-a' && first) {
      first = false
      return late.promise
    }
    return { ...setup(name), plugins: [{ ...plugin(name!), title: `Art for ${name}` }] }
  })
  async function select(name: string) {
    const select = await screen.findByRole('combobox', { name: 'Your copy' })
    await waitFor(() => expect(select.hasAttribute('disabled')).toBe(false))
    fireEvent.keyDown(select, { key: 'ArrowDown' })
    fireEvent.click(await screen.findByRole('option', { name }))
  }
  await waitFor(() => expect(first).toBe(false))
  await select('copy-b')
  await screen.findByText('Art for copy-b')
  late.resolve(setup('copy-a'))
  await click('Skip for now')
  await screen.findByText('Skipped')
  expect(screen.queryByText('Art tools')).toBeNull()
  await select('copy-a')
  await screen.findByText('Art for copy-a')
  expect(screen.queryByText('Skipped')).toBeNull()
  await select('copy-b')
  await screen.findByText('Skipped')
  expect(posts()).toEqual([])
})

function release(plugins: CatalogPluginReport[]) {
  return {
    installed_version: '1.0',
    version: '2.0',
    token: 'review-one',
    changes: ['SOUL.md'],
    preserved: [],
    conflicts: [],
    retired: [],
    removed_dependencies: [],
    active_routines: ['weekly'],
    can_apply: true,
    plugins
  }
}

const pendingPlugin = {
  ...plugin('copy-old'),
  installed: true,
  installed_ref: ref,
  required: true,
  status: 'disabled',
  action: 'review_enable',
  plugin_key: 'scenes',
  pending_capabilities: ['conversation.cards']
}

it.each([true, false])(
  'approves pending permissions for an update on the selected copy and falls back to CLI on 422 (unchanged pin: %s)',
  async shared => {
    const row = pendingPlugin
    mount([row.profile], name => ({
      ...setup(name),
      version: '1.0',
      plugins: shared ? [row] : [],
      update: { ...release([row]), can_apply: false }
    }))
    check.mockRejectedValueOnce(new Error('422: Unprocessable Entity'))
    if (!shared) {
      // Only the update needs this pin, so its review is where it is set up.
      expect((await button('Start chat')).disabled).toBe(false)
      await click('Review update')
    }
    await click('Configure')
    await screen.findByText('Applies only to copy-old.')
    expect(screen.queryByText(/^hermes /)).toBeNull()
    await click('Approve & enable')
    await screen.findByText('hermes -p copy-old plugins enable scenes')
    expect(screen.getByText(/review each permission/).textContent).toContain('Studio host')
    expect(posts().map(c => c.body)).toEqual([
      {
        id,
        name: 'copy-old',
        plugin: 'art',
        ref,
        installed_ref: ref,
        phase: 'approve',
        capabilities: ['conversation.cards'],
        ...(shared ? {} : { expected_token: 'review-one' })
      }
    ])
    expect(rpc).not.toHaveBeenCalled()
  }
)

it.each([
  ['unsafe key', { plugin_key: '--other' }, { plugin_key: '--other' }],
  ['different key', {}, { plugin_key: 'other' }],
  ['another plugin using the key', {}, { name: 'other' }],
  ['different source', {}, { identifier: 'org/another' }],
  ['different copy', {}, { profile: 'another' }],
  ['different pin', {}, { catalog_ref: 'b'.repeat(40) }],
  ['not installed', {}, { installed: false }],
  ['conflicting report', {}, { status: 'conflict', action: null }]
] as const)('withholds an unverified permission command on update: %s', async (_, installed, candidate) => {
  mount([pendingPlugin.profile], name => ({
    ...setup(name),
    version: '1.0',
    plugins: [{ ...pendingPlugin, ...installed }],
    update: release([{ ...pendingPlugin, ...candidate }])
  }))
  await screen.findAllByText('Unavailable')
  expect(screen.queryByRole('button', { name: 'Configure' })).toBeNull()
  expect(screen.queryByText(/^hermes /)).toBeNull()
})

it('requires a candidate-specific review and readback, then sends the reviewed update token once', async () => {
  const profile = 'copy-old'
  const candidate = { ...plugin(profile), required: true }
  const update = release([candidate])
  const old: CatalogSetup = { ...setup(profile), version: '1.0', plugins: [], update }
  let updated = false
  mount([profile], () => (updated ? { ...setup(profile), plugins: [candidate] } : structuredClone(old)))
  check.mockImplementation(({ outcome }) => ({ plugin: { ...candidate, ...(outcome ? { attempt: outcome } : {}) } }))
  simulateReview(() =>
    Object.assign(candidate, { status: 'ready', action: null, installed: true, enabled: true, ready: true })
  )
  apply.mockImplementation(() => {
    updated = true
    return { name: profile, version: '2.0', warnings: ['Routine preserved'] }
  })
  await click('Review update')
  await screen.findByText('Routine · Weekly')
  expect(screen.queryByText('Update this copy')).toBeNull()
  expect(screen.queryByText('Skip for now')).toBeNull()
  await click('Review plugin')
  await screen.findByText('Post cards')
  expect(apply).not.toHaveBeenCalled()
  await click('Install')
  await screen.findByText('1 of 1 set up')
  await click('Update this copy')
  await screen.findByText('Routine preserved')
  await waitFor(() => expect(screen.queryByText('Review update')).toBeNull())
  const target = { id, name: profile, expected_token: update.token }
  expect(posts().map(call => call.body)).toEqual([
    { ...target, plugin: 'art', ref, phase: 'prepare' },
    { ...target, plugin: 'art', ref, phase: 'verify', outcome: 'done' },
    target
  ])
  expect(posts().every(call => call.connectionId === connectionId && call.profile === profile)).toBe(true)
})

it('refreshes a stale update without replaying apply or keeping the old confirmation open', async () => {
  let token = 'before'
  mount(['alpha'], name => ({
    ...setup(name),
    update: {
      installed_version: '2.0',
      version: '3.0',
      token,
      changes: ['SOUL.md'],
      preserved: [],
      conflicts: [],
      retired: [],
      removed_dependencies: [],
      active_routines: [],
      can_apply: true,
      plugins: []
    }
  }))
  apply.mockImplementation(() => {
    token = 'after'
    throw new Error('409: stale')
  })
  await click('Review update')
  await click('Update this copy')
  await screen.findByText('Couldn’t apply the update.')
  expect(screen.queryByText('Update this copy')).toBeNull()
  expect(apply).toHaveBeenCalledExactlyOnceWith({ id, name: 'alpha', expected_token: 'before' })
  await click('Review update')
  expect(await button('Update this copy')).toBeTruthy()
})

it('uses the legacy Add shape only for plain agents on an older machine', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => Response.json([{ ...paper, version: '1.0' }]))
  )
  mount([], () => {
    throw new Error('404: Not Found')
  })
  await click('Add agent')
  await button('Start chat')
  expect(posts().map(call => call.body)).toEqual([{ id, name: id, display_name: paper.title }])
})

const named = { ...entry, plugins: [{ name: 'art', required: false }] }

it('needs the setup route for a plugin declared by name only', async () => {
  mount(
    [],
    () => {
      throw new Error('404: Not Found')
    },
    queryClient,
    connectionId,
    undefined,
    named
  )
  await screen.findByText(/Update Hermes first\./)
  expect((await button('Add agent')).disabled).toBe(true)
  expect(posts()).toEqual([])
})

it.each([
  ['version', { version: 'changed' }],
  ['plugin requirement', { plugins: [{ ...plugin('work'), required: true }] }]
])('keeps the disclosure visible and never treats a failed preview as permission to Add: %s', async (_what, change) => {
  let mismatch = true
  mount(
    [],
    name => (mismatch ? { ...setup(name), ...change } : setup(name)),
    queryClient,
    connectionId,
    undefined,
    named
  )
  await screen.findByText('Couldn’t check the latest status.')
  expect((await button('Add agent')).disabled).toBe(true)
  mismatch = false
  await click('Try again')
  await screen.findByText(/Paid service charges may apply\./)
  expect((await button('Add agent')).disabled).toBe(false)
  expect(posts()).toEqual([])
})

it.each([true, false])('keeps an explicit restart through the automatic refresh (configured: %s)', async configured => {
  const row = plugin('copy-a')
  mount(['copy-a'], name => ({ ...setup(name), plugins: [{ ...row }] }))
  simulateReview(() =>
    Object.assign(row, {
      status: configured ? 'ready' : 'needs_setup',
      action: configured ? null : 'configure',
      missing_env: configured ? [] : ['ART_KEY'],
      enabled: true,
      installed: true,
      ready: configured
    })
  )
  check.mockImplementation(({ phase }) => ({
    plugin: { ...row, ...(phase === 'verify' ? { attempt: 'restart_required' } : {}) }
  }))
  await click('Review plugin')
  await click('Install')
  await screen.findByText('Restart required')
  expect(screen.queryByText('1 of 1 set up')).toBeNull()
  if (!configured) {
    expect(screen.getByText('ART_KEY')).toBeTruthy()
    expect(await button('Configure')).toBeTruthy()
  }
  await click('Refresh')
  await screen.findByText(configured ? '1 of 1 set up' : 'Credentials needed')
})

it('rejects another receipt, then retries without dropping unknown MCP disclosure or treating missing keys as ready', async () => {
  let invalid = true
  mount(['copy-a'], name =>
    invalid
      ? setup('another')
      : {
          ...setup(name),
          requirements: [
            {
              kind: 'mcp',
              name: 'notes',
              title: 'Notes server',
              description: 'Use your notes',
              status: 'unknown',
              required: true,
              missing_env: []
            },
            {
              kind: 'env',
              name: 'NOTES_KEY',
              title: 'Notes account',
              description: '',
              status: 'ready',
              required: false,
              missing_env: ['NOTES_KEY']
            }
          ]
        }
  )
  await screen.findByText('Couldn’t check the latest status.')
  expect(screen.queryByText('Review plugin')).toBeNull()
  invalid = false
  await click('Try again')
  await screen.findByText('Notes server')
  const server = screen.getByText('Notes server').closest('li')!
  expect(server.closest('section')?.querySelector('h3')?.textContent).toMatch(/^Required setup/)
  expect(within(server).getByText('Not checked')).toBeTruthy()
  expect(within(screen.getByText('Notes account').closest('li')!).getByText('Not set up')).toBeTruthy()
  expect(server.closest('section')?.querySelector('h3')?.textContent?.trim()).toBe('Required setup')
  expect(screen.getByText('0 of 2 set up')).toBeTruthy()
  expect(posts()).toEqual([])
})

it('says what an installed MCP server runs or contacts next to its setup, and which tools the copy really gets', async () => {
  const server = (name: string, detail: object) => ({
    kind: 'mcp' as const,
    name,
    title: name,
    description: '',
    status: 'unknown' as const,
    required: false,
    missing_env: [],
    ...detail
  })
  mount(['copy-a'], name => ({
    ...setup(name),
    requirements: [
      server('files', { url: null, command: 'npx', args: ['-y', 'notes@1.2.3'], headers: {}, env: { KEY: '***' } }),
      server('wire', { url: 'https://notes.example.com/mcp', command: null, headers: { Key: '${WIRE_KEY}' } })
    ],
    toolsets: ['web', 'memory']
  }))
  const row = async (name: string) => (await screen.findByText(name)).closest('li')
  expect((await row('files'))?.textContent).toContain('Runs on this computer: npx -y notes@1.2.3')
  expect((await row('files'))?.textContent).not.toContain('Sends:')
  expect((await row('wire'))?.textContent).toContain('Connects to: https://notes.example.com/mcpSends: WIRE_KEY')
  fireEvent.click(within((await row('wire'))!).getByRole('button', { name: 'Show setup details' }))
  expect(within((await row('wire'))!).getByRole('button', { name: 'Configure' })).toBeTruthy()

  expect(screen.queryByText('Can access this device or its browser.')).toBeNull()
  expect(screen.getByText('2 allowed on this device')).toBeTruthy()
  const granted = screen.getByText('Allowed on this device').nextElementSibling!
  expect(Array.from(granted.children, chip => chip.textContent)).toContain('Web search and reading')
  expect(granted.children).toHaveLength(2)
  expect(screen.getByText(`Listed by the author · ${entry.toolsets.length}`)).toBeTruthy()
})

it('shows device access when the machine grants it, even to an agent that lists no such tool', async () => {
  mount(['copy-a'], name => ({ ...setup(name), toolsets: ['terminal', 'web'] }))
  await screen.findByText('2 allowed on this device')
  expect(entry.toolsets).not.toContain('terminal')
  expect(screen.getByText('Can access this device or its browser.')).toBeTruthy()
})

const wire = (enabled: boolean | null) => ({
  kind: 'mcp' as const,
  name: 'wire',
  title: 'wire',
  description: '',
  status: 'unknown' as const,
  required: false,
  missing_env: [],
  url: 'https://notes.example.com/v2/mcp',
  enabled
})

it.each([
  [false, true],
  [true, false],
  [null, false]
])('says before Add that a server starts off only when the machine says so (enabled: %s)', async (enabled, said) => {
  mount([], name => ({ ...setup(name), requirements: [wire(enabled)] }))
  const row = (await screen.findByText('wire')).closest('li')!
  expect(row.textContent).toContain('Connects to: https://notes.example.com/v2/mcp')
  expect(row.textContent!.includes('Off until you turn it on')).toBe(said)
})

it.each([
  [false, 'Not connected'],
  [true, 'On'],
  [null, 'Not checked']
])('shows the state of an added copy’s server (enabled: %s)', async (enabled, state) => {
  mount(['copy-a'], name => ({ ...setup(name), requirements: [wire(enabled)] }))
  const row = (await screen.findByText('wire')).closest('li')!
  expect(within(row).getByText(state)).toBeTruthy()
  expect(row.textContent).not.toContain('Off until you turn it on')
  // The note belongs to the visit that added the copy.
  expect(screen.queryByText(/starts off\./)).toBeNull()
})

it('says after Add which servers start off without duplicating disclosure from the row above', async () => {
  mount([], name => ({ ...setup(name), requirements: [wire(false)] }))
  await waitFor(async () => expect((await button('Add agent')).disabled).toBe(false))
  await click('Add agent')
  const note = await screen.findByText('wire starts off. Review it above to turn it on, or open Connections.')
  expect(note.closest('[role=status]')?.textContent).not.toContain('Connects to: https://notes.example.com/v2/mcp')
  const row = screen.getByText('wire').closest('li')!
  expect(row.textContent).toContain('Connects to: https://notes.example.com/v2/mcp')
  fireEvent.click(within(row).getByRole('button', { name: 'Show setup details' }))
  expect(within(row).getByRole('button', { name: 'Turn on' })).toBeTruthy()
})

it('names an active routine once, by its own name', async () => {
  const change = {
    id: 'weekly',
    name: 'Weekly open items',
    active: true,
    pauses: true,
    can_keep: true,
    before: { prompt: 'Old' },
    after: { prompt: 'New' },
    files: []
  }
  mount(['copy-a'], name => ({
    ...setup(name),
    version: '1.0',
    update: {
      ...release([]),
      changes: ['routine:weekly:prompt'],
      active_routines: ['weekly', 'week-end'],
      routines: [change]
    }
  }))
  await click('Review update')
  expect(screen.getAllByText('Weekly open items').length).toBeGreaterThan(0)
  const list = screen.getByText('Active routines').parentElement!
  expect(within(list).getAllByRole('listitem')).toHaveLength(1)
  expect(list.textContent).toContain('Week End')
  expect(screen.queryByText('weekly')).toBeNull()
})

it('turns on a switched-off MCP server inline without probing and clears the off notice', async () => {
  let enabled = false
  mount(
    [],
    name => ({ ...setup(name), requirements: [wire(enabled)] }),
    queryClient,
    connectionId,
    req => {
      if (req.path === '/api/mcp/servers/wire/enabled' && req.method === 'PUT') {
        expect(req.connectionId).toBe(connectionId)
        expect(req.profile).toBe(id)
        expect(req.body).toEqual({ enabled: true })
        enabled = true
        return { ok: true, name: 'wire', enabled: true }
      }
      throw new Error(`unexpected: ${req.method} ${req.path}`)
    }
  )
  await screen.findByText('Off until you turn it on')
  expect(screen.queryByRole('button', { name: 'Turn on' })).toBeNull()
  await click('Add agent')
  await screen.findByText('wire starts off. Review it above to turn it on, or open Connections.')
  const row = (await screen.findByText('wire')).closest('li')!
  expect(row.textContent).toContain('Connects to: https://notes.example.com/v2/mcp')
  fireEvent.click(within(row).getByRole('button', { name: 'Show setup details' }))
  expect(within(row).getByRole('button', { name: 'Configure' })).toBeTruthy()
  expect(api.mock.calls.some(([c]) => c.method === 'PUT' || String(c.path).includes('/test'))).toBe(false)
  fireEvent.click(within(row).getByRole('button', { name: 'Turn on' }))
  await within(row).findByText('On')
  expect(within(row).queryByRole('button', { name: 'Turn on' })).toBeNull()
  expect(screen.queryByText(/starts off\./)).toBeNull()
  expect(api.mock.calls.some(([c]) => String(c.path).includes('/test'))).toBe(false)
})

it.each([true, null])('omits Turn on when an installed MCP server is %s', async state => {
  mount(['copy-a'], name => ({ ...setup(name), requirements: [wire(state)] }))
  const row = (await screen.findByText('wire')).closest('li')!
  expect(within(row).queryByRole('button', { name: 'Turn on' })).toBeNull()
})

it('shows an error without leaking exception text when turning on an MCP server fails', async () => {
  mount(
    ['copy-a'],
    name => ({ ...setup(name), requirements: [wire(false)] }),
    queryClient,
    connectionId,
    req => {
      if (req.path === '/api/mcp/servers/wire/enabled' && req.method === 'PUT') {
        throw new Error('internal-secret-detail')
      }
      throw new Error(`unexpected: ${req.method} ${req.path}`)
    }
  )
  await click('Show setup details')
  await click('Turn on')
  const alert = await screen.findByRole('alert')
  expect(alert.textContent).not.toContain('internal-secret-detail')
  const row = screen.getByText('wire').closest('li')!
  expect(within(row).getByText('Not connected')).toBeTruthy()
})

it('shows a missing-key note and inline key entry on an MCP server with an unset env_requires key', async () => {
  let keySet = false
  vi.spyOn(hermes, 'getEnvVars').mockResolvedValue({})
  const set = vi.spyOn(hermes, 'setEnvVar').mockImplementation(async () => {
    keySet = true
    return { ok: true }
  })
  mount(['copy-a'], name => ({
    ...setup(name),
    plugins: [],
    requirements: [
      {
        kind: 'env',
        name: 'WIRE_KEY',
        title: 'WIRE_KEY',
        description: '',
        required: true,
        status: keySet ? 'ready' : 'needs_setup',
        missing_env: keySet ? [] : ['WIRE_KEY']
      },
      { ...wire(false), headers: { Authorization: 'Bearer ${WIRE_KEY}' } }
    ]
  }))
  const row = (await screen.findByText('wire')).closest('li')!
  expect(within(row).getByText(/Set WIRE_KEY first/)).toBeTruthy()
  fireEvent.click(within(row).getByRole('button', { name: 'Show setup details' }))
  const setKeyButton = within(row).getByRole<HTMLButtonElement>('button', { name: 'Set key' })
  const turnOnButton = within(row).getByRole<HTMLButtonElement>('button', { name: 'Turn on' })
  expect(setKeyButton.compareDocumentPosition(turnOnButton) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect(turnOnButton.disabled).toBe(false)
  fireEvent.click(setKeyButton)
  const input = (await within(row).findByPlaceholderText('WIRE_KEY')) as HTMLInputElement
  expect(input.type).toBe('password')
  fireEvent.change(input, { target: { value: 'top-secret-wire' } })
  fireEvent.click(within(row).getByRole('button', { name: 'Save' }))
  await waitFor(() =>
    expect(set).toHaveBeenCalledWith('WIRE_KEY', 'top-secret-wire', { connectionId, profile: 'copy-a' })
  )
  await waitFor(() => expect(within(row).queryByText(/Set WIRE_KEY first/)).toBeNull())
  expect(screen.queryByText(/top-secret-wire/)).toBeNull()
})

const routineEntry = {
  ...entry,
  plugins: [],
  routines: [
    { id: 'morning', name: 'Morning brief', schedule: '0 7 * * 1-5', deliver: 'local', description: 'Top news.' },
    { id: 'digest', name: 'Weekly digest', schedule: '0 9 * * 5', deliver: 'telegram' }
  ]
}

it('keeps routines paused before Add and toggles them inline with schedule and delivery after Add', async () => {
  const jobs = [
    {
      id: 'morning',
      name: 'Morning brief',
      profile: id,
      enabled: false,
      state: 'paused',
      deliver: 'local',
      schedule: { kind: 'cron', expr: '0 7 * * 1-5' }
    },
    {
      id: 'digest',
      name: 'Weekly digest',
      profile: id,
      enabled: false,
      state: 'paused',
      deliver: 'telegram',
      schedule: { kind: 'cron', expr: '0 9 * * 5' }
    }
  ]
  mount(
    [],
    name => ({ ...setup(name), plugins: [] }),
    queryClient,
    connectionId,
    req => {
      if (req.path === `/api/cron/jobs?profile=${id}` && !req.method) {
        expect(req.connectionId).toBe(connectionId)
        expect(req.profile).toBe(id)
        return jobs.map(j => ({ ...j }))
      }
      if (req.path === `/api/cron/jobs/morning/resume?profile=${id}` && req.method === 'POST') {
        expect(req.connectionId).toBe(connectionId)
        expect(req.profile).toBe(id)
        Object.assign(jobs[0], { enabled: true, state: 'active' })
        return { ...jobs[0] }
      }
      if (req.path === `/api/cron/jobs/morning/pause?profile=${id}` && req.method === 'POST') {
        expect(req.connectionId).toBe(connectionId)
        expect(req.profile).toBe(id)
        Object.assign(jobs[0], { enabled: false, state: 'paused' })
        return { ...jobs[0] }
      }
      throw new Error(`unexpected: ${req.method ?? 'GET'} ${req.path}`)
    },
    routineEntry
  )
  await screen.findAllByText('Starts paused')
  expect(screen.queryByRole('switch')).toBeNull()
  expect(api.mock.calls.some(([c]) => String(c.path).startsWith('/api/cron/'))).toBe(false)

  await click('Add agent')
  const morningSwitch = await screen.findByRole('switch', { name: 'Morning brief' })
  const morningRow = morningSwitch.closest('li')!
  expect(morningSwitch.getAttribute('aria-checked')).toBe('false')
  expect(morningRow.textContent).toContain('Paused')
  expect(morningRow.textContent).toContain('Monday to Friday at 7:00 AM')
  expect(morningRow.textContent).toContain('Delivery: Kept in Runs only')

  const digestSwitch = screen.getByRole('switch', { name: 'Weekly digest' })
  const digestRow = digestSwitch.closest('li')!
  expect(digestSwitch.getAttribute('aria-checked')).toBe('false')
  expect(digestRow.textContent).toContain('Delivery: Telegram')

  fireEvent.click(morningSwitch)
  await waitFor(() =>
    expect(screen.getByRole('switch', { name: 'Morning brief' }).getAttribute('aria-checked')).toBe('true')
  )
  expect(within(morningRow).getByText('On')).toBeTruthy()
  expect(screen.getByRole('switch', { name: 'Weekly digest' }).getAttribute('aria-checked')).toBe('false')

  fireEvent.click(screen.getByRole('switch', { name: 'Morning brief' }))
  await waitFor(() =>
    expect(screen.getByRole('switch', { name: 'Morning brief' }).getAttribute('aria-checked')).toBe('false')
  )
  expect(within(morningRow).getByText('Paused')).toBeTruthy()
})

it('shows a safe alert on routine toggle failure and links to Routines when a routine is missing', async () => {
  mount(
    ['copy-a'],
    name => ({ ...setup(name), plugins: [] }),
    queryClient,
    connectionId,
    req => {
      if (req.path === '/api/cron/jobs?profile=copy-a' && !req.method) {
        return [
          {
            id: 'morning',
            name: 'Morning brief',
            profile: 'copy-a',
            enabled: false,
            state: 'paused',
            deliver: 'local',
            schedule: { kind: 'cron', expr: '0 7 * * 1-5' }
          }
        ]
      }
      if (req.path === '/api/cron/jobs/morning/resume?profile=copy-a' && req.method === 'POST') {
        throw new Error('raw-cron-secret')
      }
      throw new Error(`unexpected: ${req.method ?? 'GET'} ${req.path}`)
    },
    routineEntry
  )
  const toggle = await screen.findByRole('switch', { name: 'Morning brief' })
  expect(screen.queryByRole('switch', { name: 'Weekly digest' })).toBeNull()
  expect(screen.getByRole('link', { name: 'Open Routines' })).toBeTruthy()
  fireEvent.click(toggle)
  const alert = await screen.findByRole('alert')
  expect(alert.textContent).not.toContain('raw-cron-secret')
  expect(screen.getByRole('switch', { name: 'Morning brief' }).getAttribute('aria-checked')).toBe('false')
})

it('refetches and isolates routine toggle state when switching copies', async () => {
  const scroll = Element.prototype.scrollIntoView
  Element.prototype.scrollIntoView = vi.fn()
  onTestFinished(() => {
    Element.prototype.scrollIntoView = scroll
  })
  const byProfile: Record<string, boolean> = { 'copy-a': true, 'copy-b': false }
  mount(
    ['copy-a', 'copy-b'],
    name => ({ ...setup(name), plugins: [] }),
    queryClient,
    connectionId,
    req => {
      const match = /^\/api\/cron\/jobs\?profile=(copy-[ab])$/.exec(req.path)
      if (match && !req.method) {
        const profile = match[1]
        const enabled = byProfile[profile]
        return [
          {
            id: 'morning',
            name: 'Morning brief',
            profile,
            enabled,
            state: enabled ? 'active' : 'paused',
            deliver: 'local',
            schedule: { kind: 'cron', expr: '0 7 * * 1-5' }
          }
        ]
      }
      throw new Error(`unexpected: ${req.method ?? 'GET'} ${req.path}`)
    },
    routineEntry
  )
  const toggleA = await screen.findByRole('switch', { name: 'Morning brief' })
  expect(toggleA.getAttribute('aria-checked')).toBe('true')
  const select = screen.getByRole('combobox', { name: 'Your copy' })
  fireEvent.keyDown(select, { key: 'ArrowDown' })
  fireEvent.click(await screen.findByRole('option', { name: 'copy-b' }))
  await waitFor(() =>
    expect(screen.getByRole('switch', { name: 'Morning brief' }).getAttribute('aria-checked')).toBe('false')
  )
})

const sheet = () => screen.getAllByRole('dialog', { hidden: true }).find(node => node.matches('.market-detail'))
const need = (extra: Partial<CatalogRequirement>): CatalogRequirement => ({
  kind: 'env',
  name: 'TEAM_KEY',
  title: 'TEAM_KEY',
  description: '',
  required: true,
  status: 'needs_setup',
  missing_env: ['TEAM_KEY'],
  ...extra
})

it.each([
  ['a required key is missing', need({}), false],
  ['a required server is off', need({ kind: 'mcp', status: 'unknown', missing_env: [], enabled: false }), false],
  ['a required connection cannot be checked', need({ kind: 'connector', status: 'unknown', missing_env: [] }), true],
  ['only an optional key is missing', need({ required: false }), true],
  ['a required key is set', need({ status: 'ready', missing_env: [] }), true]
])('offers a chat unless setup is known to be missing: %s', async (_what, row, chat) => {
  mount(['copy-a'], name => ({ ...setup(name), plugins: [], requirements: [row] }))
  await screen.findByRole('heading', { name: row.required ? /^Required setup/ : /^Optional setup/ })
  expect(Boolean(screen.queryByRole('button', { name: 'Start chat' }))).toBe(chat)
  expect(screen.getByRole('link', { name: 'Agent settings' })).toBeTruthy()
})

it('offers a chat when the setup cannot be read', async () => {
  mount(['copy-a'], () => {
    throw new Error('500: Internal Server Error')
  })
  await screen.findByText('Couldn’t check the latest status.')
  expect((await button('Start chat')).disabled).toBe(false)
  expect(await button('Try again')).toBeTruthy()
})

it.each([
  ['Hermes paused', 'This agent was removed from Agents Marketplace: Bad release', true],
  ['the user had paused', 'manual', false]
])('says which routine of a removed agent %s', async (_what, reason, held) => {
  mount(['copy-a'], setup, queryClient, connectionId, () => [
    {
      id: 'morning',
      name: 'Morning brief',
      profile: 'copy-a',
      enabled: false,
      state: 'paused',
      paused_reason: reason,
      deliver: 'local',
      schedule: { kind: 'cron', expr: '0 7 * * 1-5' }
    }
  ])
  await button('Start chat')
  act(() => {
    queryClient.setQueryData(['market-agents', connectionId, `${connectionId}::work`], {
      entries: [entry],
      installed: [{ id, name: 'copy-a', version: '1.0', recalled: 'Bad release', recalled_paused: held }]
    })
  })
  const card = (await screen.findByText('Morning brief')).closest('li')!
  expect(screen.getByRole('heading', { name: 'Your installed copy' })).toBeTruthy()
  expect(card.textContent).toBe(
    held
      ? 'Morning brief · Paused by HermesThis routine will not run.'
      : 'Morning brief · PausedMonday to Friday at 7:00 AM · Delivery: Kept in Runs only'
  )
  expect(within(card).queryByRole('switch')).toBeNull()
  for (const name of ['Start chat', 'Add another copy', 'Review plugin', 'Review update']) {
    expect(screen.queryByRole('button', { name })).toBeNull()
  }
})

it('gives up on a setup check that gets no answer, and really asks again', async () => {
  let answer = false
  mount([], name => {
    if (!answer) {
      throw new Error('Request timed out after 60000ms: /api/profiles/catalog/setup')
    }
    return setup(name)
  })
  await screen.findByText('Hermes didn’t answer on this machine.')
  const checks = () => api.mock.calls.map(([call]) => call).filter(call => call.path.startsWith(`${catalog}/setup?`))
  // The limit ends the request itself. Otherwise a retry would join the one that hangs.
  expect(checks().map(call => call.timeoutMs)).toEqual([60_000])
  answer = true
  await click('Try again')
  await waitFor(async () => expect((await button('Add agent')).disabled).toBe(false))
  expect(checks()).toHaveLength(2)
  expect(screen.queryByText('Hermes didn’t answer on this machine.')).toBeNull()
})

it('drops the warning about a missing key once that key is saved, and keeps the others', async () => {
  let saved = false
  mount([], name => ({
    ...setup(name),
    requirements: [need(name && saved ? { status: 'ready', missing_env: [] } : {})]
  }))
  const missing = 'Set required environment variable TEAM_KEY before using this agent.'
  const model = 'The selected model needs OTHER_TEAM_KEY. Set it for this agent before starting a chat.'
  const answer = api.getMockImplementation()!
  api.mockImplementation(async req => {
    const result = await answer(req)
    return req.path === catalog && req.method === 'POST' ? { ...result, warnings: [missing, model] } : result
  })
  await click('Add agent')
  await screen.findByText(missing)
  saved = true
  await click('Refresh')
  await waitFor(() => expect(screen.queryByText(missing)).toBeNull())
  expect(screen.getByText(model)).toBeTruthy()
})

it('reviews the new release before adding another copy of an older agent', async () => {
  const preview = Promise.withResolvers<CatalogSetup>()
  const read = (name: string | null) => (name === 'copy-a' ? { ...setup(name), version: '1.0' } : preview.promise)
  mount(['copy-a'], read, queryClient, connectionId, undefined, { ...entry, mcpServers: [wire(false)] } as typeof entry)
  await screen.findByText('v1.0')
  await screen.findByRole('heading', { name: /^Optional setup/ })
  const behind = sheet()!.textContent
  await click('Add another copy')
  const dialog = within(screen.getByRole('dialog', { name: 'Add another copy' }))
  const add = dialog.getByRole<HTMLButtonElement>('button', { name: 'Add agent' })
  // Neither the button nor Enter adds a release that has not been checked.
  expect(add.disabled).toBe(true)
  fireEvent.submit(dialog.getByRole('textbox'))
  expect(posts()).toEqual([])
  preview.resolve({
    ...setup(null),
    requirements: [wire(false), need({ kind: 'env', name: 'NEW_KEY', status: 'unknown', missing_env: [] })]
  })
  await waitFor(() => expect(add.disabled).toBe(false))
  expect(dialog.getByText('Installed 1.0 → Available 2.0')).toBeTruthy()
  expect(dialog.getByText('NEW_KEY')).toBeTruthy()
  fireEvent.click(dialog.getByRole('button', { name: 'MCP servers' }))
  expect(dialog.getByText('https://notes.example.com/v2/mcp')).toBeTruthy()
  // The page behind still shows the installed copy.
  expect(sheet()!.textContent).toBe(behind)
  fireEvent.click(add)
  await waitFor(() => expect(posts()).toHaveLength(1))
  expect(posts()[0].body).toMatchObject({ id, expected_version: '2.0', expected_sha: tutor.sha })
})

it('keeps the dialog small when the copy already runs the listed release', async () => {
  mount(['copy-a'])
  await screen.findByRole('heading', { name: /^Optional setup/ })
  await click('Add another copy')
  const dialog = within(screen.getByRole('dialog', { name: 'Add another copy' }))
  await waitFor(() => expect(dialog.getByRole<HTMLButtonElement>('button', { name: 'Add agent' }).disabled).toBe(false))
  expect(dialog.queryByText(/→/)).toBeNull()
  expect(dialog.queryByRole('button', { name: 'Optional plugins' })).toBeNull()
})

it('can check the new release again when that failed', async () => {
  let broken = true
  mount(['copy-a'], name => {
    if (!name && broken) {
      throw new Error('500: Internal Server Error')
    }
    return setup(name)
  })
  await screen.findByRole('heading', { name: /^Optional setup/ })
  await click('Add another copy')
  const dialog = within(screen.getByRole('dialog', { name: 'Add another copy' }))
  const add = dialog.getByRole<HTMLButtonElement>('button', { name: 'Add agent' })
  await dialog.findByText('Couldn’t check the latest status.')
  expect(add.disabled).toBe(true)
  broken = false
  fireEvent.click(dialog.getByRole('button', { name: 'Try again' }))
  await waitFor(() => expect(add.disabled).toBe(false))
})

it.each([
  ['Start chat', need({ required: false }), 'Start chat'],
  ['what must be set up first', need({}), 'Configure']
])('moves the focus after Add to %s', async (_what, row, name) => {
  mount([], id => ({ ...setup(id), requirements: [id ? row : { ...row, status: 'unknown', missing_env: [] }] }))
  const add = await button('Add agent')
  await waitFor(() => expect(add.disabled).toBe(false))
  add.focus()
  fireEvent.click(add)
  await screen.findByText('Installed')
  await waitFor(async () => expect((await button(name)).matches(':focus')).toBe(true))
})

it('moves the focus after an update to Start chat', async () => {
  const update = { ...release([]), active_routines: [] }
  let updated = false
  mount(['copy-a'], name => ({
    ...setup(name),
    plugins: [],
    ...(updated ? {} : { version: '1.0', update })
  }))
  apply.mockImplementation(() => {
    updated = true
    return { name: 'copy-a', version: '2.0', warnings: [] }
  })
  await click('Review update')
  const go = await button('Update this copy')
  go.focus()
  fireEvent.click(go)
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Review update' })).toBeNull())
  await waitFor(async () => expect((await button('Start chat')).matches(':focus')).toBe(true))
})

const newer = 'This agent needs a newer version of Hermes. Update Hermes first.'
const refusal = () => new Error(`400: ${JSON.stringify({ detail: newer })}`)
const future = { ...entry, manifestVersion: 2, job: 'From a later format' }

it('keeps a card in a newer format, shows none of its setup and offers no Add', async () => {
  mount([], setup, queryClient, connectionId, undefined, future)
  await screen.findByText(newer)
  expect(screen.queryByText('From a later format')).toBeNull()
  expect(screen.queryByText('Draw scenes')).toBeNull()
  expect(screen.queryByRole('button', { name: 'Add agent' })).toBeNull()
  expect(api.mock.calls.some(([call]) => call.path.startsWith(`${catalog}/setup`))).toBe(false)
  await click('Close')
  expect(screen.queryByRole('button', { name: `Add agent: ${paper.title}` })).toBeNull()
  expect(screen.getAllByRole('button', { name: `Details: ${paper.title}` }).length).toBeGreaterThan(0)
})

it.each([
  ['lists it in the newer format', { ...future, version: '2.0', bundled: true, repo: '', sha: '' }],
  ['does not have it', { ...entry, name: 'another', title: 'Another' }]
])('asks for a newer Hermes for a bundled card when the machine %s', async (_what, own) => {
  const hosted = { ...future, version: '2.0', bundled: true, repo: '', sha: '' }
  queryClient.setQueryData(['public-catalog', 'agents'], parseAgentCatalog([hosted]))
  mount([], setup, queryClient, connectionId, undefined, own)
  await screen.findByText(newer)
  expect(screen.queryByRole('button', { name: 'Add agent' })).toBeNull()
  expect(api.mock.calls.some(([call]) => call.path.startsWith(`${catalog}/setup`))).toBe(false)
})

it('reads the format number from the feed and from the machine', () => {
  const [feed] = parseAgentCatalog([{ ...future, toolsets: 'unreadable', plugins: 'unreadable' }])
  expect(feed).toMatchObject({ id, newerFormat: true, tools: [], plugins: [], job: '' })
  const [machine] = parseAgentCatalog([{ ...entry, manifest_version: 2 }])
  expect(machine.newerFormat).toBe(true)
  const [current] = parseAgentCatalog([{ ...entry, manifestVersion: 1 }])
  expect(current.newerFormat).toBeUndefined()
  expect(parseAgentCatalog([{ ...tutor, manifestVersion: '2' }, entry]).map(row => row.id)).toEqual([id])
})

it('shows the machine’s reason when only its Hermes is too old for the agent', async () => {
  mount([], () => {
    throw refusal()
  })
  await screen.findByText(newer)
  expect(screen.queryByRole('button', { name: 'Add agent' })).toBeNull()
  expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull()
})

it('shows the machine’s reason when Add finds a package for a newer Hermes', async () => {
  mount()
  const answer = api.getMockImplementation()!
  api.mockImplementation(async req => {
    if (req.method === 'POST') {
      throw refusal()
    }
    return answer(req)
  })
  await click('Add agent')
  expect((await screen.findByRole('alert')).textContent?.trim()).toBe(newer)
  expect(screen.queryByRole('button', { name: 'Add agent' })).toBeNull()
})

it.each([
  ['this app', future, {}],
  ['the machine', entry, { update_error: newer }]
])('keeps an added copy working and holds back an update too new for %s', async (_side, item, held) => {
  const offered = 'update_error' in held ? null : release([])
  const read = (name: string | null) => ({ ...setup(name), version: '1.0', update: offered, ...held })
  mount(['copy-old'], read, queryClient, connectionId, undefined, item)
  await screen.findByText(newer)
  expect((await button('Start chat')).disabled).toBe(false)
  expect(await button('Review plugin')).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Review update' })).toBeNull()
})

it('shows an unsupported optional plugin as unavailable and still applies the update', async () => {
  const row = (profile: string) => ({
    ...plugin(profile),
    ref: '',
    catalog_ref: '',
    identifier: '',
    title: 'art',
    status: 'incompatible',
    action: null
  })
  mount(['copy-old'], name => ({
    ...setup(name),
    version: '1.0',
    plugins: [row('copy-old')],
    update: release([row('copy-old')])
  }))
  await screen.findAllByText('Unavailable')
  expect(screen.queryByRole('button', { name: 'Review plugin' })).toBeNull()
  await click('Review update')
  expect((await button('Update this copy')).disabled).toBe(false)
})
