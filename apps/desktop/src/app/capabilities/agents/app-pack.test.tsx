import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $pluginRecords } from '@/contrib/plugins-store'
import * as hermes from '@/hermes'
import * as gateway from '@/store/gateway'
import { $notifications } from '@/store/notifications'

import {
  AppPack,
  type AppPackActions,
  appPackConfigureHref,
  type AppPackDependency,
  appPackPlugin,
  type AppPackProps
} from './app-pack'
import { appPackCopy } from './app-pack-copy'

const originalRecords = $pluginRecords.get()
const owner = { connectionId: 'studio', profile: 'game-2', remote: true }
const ref = 'a'.repeat(40)
const hash = 'f'.repeat(64)
const plugin: AppPackDependency = {
  kind: 'plugin',
  name: 'art',
  identifier: 'org/kit#art',
  title: 'Art tools',
  description: 'Draw sprites',
  required: false,
  scope: 'agent',
  ref,
  status: 'missing',
  action: 'install',
  cost: 'Credits per image'
}
const actions = {
  refresh: vi.fn(),
  skip: vi.fn(),
  prepareInstall: vi.fn(),
  verifyInstall: vi.fn(),
  configure: vi.fn(),
  applyUpdate: vi.fn(),
  startChat: vi.fn()
} satisfies AppPackActions
const props: AppPackProps = { owner, actions, dependencies: [plugin], skills: [{ name: 'sprite-sheet' }] }
const lookup = { status: 'found', entry: { name: 'art', sha: ref, repo: 'org/kit', subdir: 'art' } }
const inspection = {
  ok: true,
  agent: true,
  desktop: false,
  sha: ref,
  capabilities: { declared: ['conversation.cards'], hash, descriptions: { 'conversation.cards': 'Post cards' } }
}
const rpc = vi.fn()
const installs = () => rpc.mock.calls.filter(call => call[3]?.action === 'install')
const button = (name: string) => screen.getByRole('button', { name })
const click = (name: string) => fireEvent.click(button(name))
const c = appPackCopy('en')
const untouched = { keepRunning: [], acceptSource: false }

beforeEach(() => {
  vi.clearAllMocks()
  rpc.mockReset()
  rpc.mockImplementation(async (_connection, _profile, method, params) => {
    if (method === 'plugins.catalog.lookup') {
      return lookup
    }
    if (params.action === 'inspect') {
      return inspection
    }
    if (params.action === 'install') {
      return { ok: true, plugin_name: 'art', enabled: true }
    }
    return { plugins: [] }
  })
  vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(rpc)
})
afterEach(() => {
  cleanup()
  $notifications.set([])
  $pluginRecords.set(originalRecords)
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

it('resolves all bundled locales and falls back to English for an unregistered language', () => {
  const labels = ['en', 'fr', 'de', 'es', 'ja', 'zh', 'zh-hant', 'ru', 'ar'].map(locale => appPackCopy(locale).review)
  expect(new Set(labels).size).toBe(9)
  expect(appPackCopy('zz').review).toBe(c.review)
})

it('routes setup to existing owner-scoped pages and never grants permissions on navigation', () => {
  for (const kind of ['plugin', 'mcp', 'env', 'connector'] as const) {
    const url = new URL(appPackConfigureHref(owner, { ...plugin, kind }), 'https://example.org')
    expect(url.searchParams.get('connection')).toBe(owner.connectionId)
    expect(url.searchParams.get('agentProfile')).toBe(owner.profile)
  }
  expect(rpc).not.toHaveBeenCalled()
})

it('only offers the actions admitted by the matching profile report', () => {
  const report = {
    profile: owner.profile,
    name: plugin.name,
    required: false,
    catalog_ref: ref,
    identifier: 'org/kit#art',
    ref,
    status: 'missing',
    action: 'review_install',
    ready: false,
    installed: false,
    enabled: false
  }
  expect(appPackPlugin(owner, plugin, report).action).toBe('install')
  const preview = appPackPlugin(null, plugin, {
    ...report,
    status: 'preview',
    profile: 'default',
    known_issues: ['Paid service'],
    requires_env: ['ART_KEY']
  })
  expect(preview).toMatchObject({ knownIssues: ['Paid service'], requiresEnv: ['ART_KEY'] })
  expect(preview.action).toBeUndefined()
  expect(
    appPackPlugin(owner, plugin, {
      ...report,
      installed: true,
      enabled: true,
      ready: true,
      status: 'ready',
      has_desktop: true
    })
  ).toMatchObject({ scope: 'both', status: 'ready' })
  for (const change of [
    { profile: 'different' },
    { catalog_ref: '' },
    { status: 'recalled' },
    { attempt: 'uncertain' },
    { action: null }
  ]) {
    expect(appPackPlugin(owner, plugin, { ...report, ...change }).action).toBeUndefined()
  }
  const installed = {
    ...report,
    installed: true,
    status: 'needs_setup',
    enabled: true,
    action: 'configure',
    missing_env: ['ART_KEY']
  }
  expect(appPackPlugin(owner, plugin, installed)).toMatchObject({
    action: 'configure',
    missingEnv: ['ART_KEY'],
    status: 'needsCredentials'
  })
  expect(
    appPackPlugin(owner, plugin, { ...installed, status: 'disabled', enabled: false, action: 'review_enable' })
  ).toMatchObject({ action: 'configure', status: 'disabled' })
})

it('installs the commit the agent names when the plugin catalog has reviewed a newer one', async () => {
  const newer = 'b'.repeat(40)
  const report = {
    profile: owner.profile,
    name: plugin.name,
    required: false,
    catalog_ref: newer,
    identifier: 'org/kit#art',
    ref,
    status: 'missing',
    action: 'review_install',
    ready: false,
    installed: false,
    enabled: false
  }
  const item = appPackPlugin(owner, plugin, report)
  expect(item).toMatchObject({ action: 'install', ref, catalogRef: newer })
  rpc.mockResolvedValueOnce({ ...lookup, entry: { ...lookup.entry, sha: newer } })
  render(<AppPack {...props} dependencies={[item]} />)
  click(c.review)
  await screen.findByText('Post cards')
  const inspected = rpc.mock.calls.map(call => call[3]).find(params => params.action === 'inspect')
  expect(inspected).toMatchObject({ ref })
  expect(inspected.catalog_name).toBeUndefined()
  click('Install')
  await waitFor(() => expect(installs()).toHaveLength(1))
  expect(installs()[0][3]).toMatchObject({ ref })
})

it('does not confuse a disabled shared half with agent readiness or replace it on conflict', async () => {
  $pluginRecords.set({
    art: { id: 'art', name: 'Art', kind: 'disk', status: 'disabled', packageOrigin: { catalogName: 'art', sha: ref } }
  })
  const view = render(<AppPack {...props} dependencies={[{ ...plugin, status: 'ready', action: undefined }]} />)
  expect(screen.getByText(`${c.desktop} · ${c.disabled}`)).toBeTruthy()
  expect(screen.getByText('0 of 1 set up')).toBeTruthy()
  view.unmount()
  $pluginRecords.set({
    art: {
      id: 'art',
      name: 'Art',
      kind: 'disk',
      status: 'loaded',
      packageOrigin: { catalogName: 'art', sha: 'c'.repeat(40) }
    }
  })
  rpc.mockResolvedValueOnce(lookup).mockResolvedValueOnce({ ...inspection, desktop: true })
  render(<AppPack {...props} />)
  click(c.review)
  await screen.findByText(c.sharedConflict)
  expect(screen.queryByRole('button', { name: 'Install' })).toBeNull()
  expect(installs()).toHaveLength(0)
})

it('keeps a matching shared copy off and installs only the agent half', async () => {
  $pluginRecords.set({
    art: {
      id: 'art',
      name: 'Art',
      kind: 'disk',
      status: 'disabled',
      packageName: 'art',
      packageOrigin: { catalogName: 'art', sha: ref }
    }
  })
  const installDesktopPlugin = vi.fn()
  vi.stubGlobal('hermesDesktop', { installDesktopPlugin })
  rpc.mockResolvedValueOnce(lookup).mockResolvedValueOnce({ ...inspection, desktop: true, agent_name: 'art' })
  render(<AppPack {...props} />)
  click(c.review)
  await screen.findByText('Post cards')
  expect(screen.queryByText(c.sharedEnable)).toBeNull()
  click('Install')
  await waitFor(() =>
    expect(actions.verifyInstall).toHaveBeenCalledWith(owner, expect.objectContaining({ name: 'art' }), 'done')
  )
  expect(installs()).toHaveLength(1)
  expect(installDesktopPlugin).not.toHaveBeenCalled()
  expect($pluginRecords.get().art.status).toBe('disabled')
})

it.each([
  [{ restart_required: true }, 'restart_required'],
  [{ restart_required: false }, 'done'],
  [{ restart_required: 'false' }, 'done'],
  [{}, 'done']
])('verifies an approved install using only the explicit restart signal: %o', async (signal, outcome) => {
  render(<AppPack {...props} />)
  click(c.review)
  await screen.findByText('Post cards')
  rpc.mockResolvedValueOnce({
    ok: true,
    plugin_name: 'art',
    enabled: true,
    gateway_reloaded: false,
    activation: { deferred: { tools: ['draw'] } },
    missing_env: ['ART_KEY'],
    ...signal
  })
  click('Install')
  await waitFor(() => expect(actions.refresh).toHaveBeenCalledWith(owner))
  expect(actions.verifyInstall).toHaveBeenCalledExactlyOnceWith(owner, plugin, outcome)
})

it.each([true, false])('only reminds about missing keys on leaving unfinished setup (save: %s)', async save => {
  const view = render(<AppPack {...props} />)
  click(c.review)
  await screen.findByText('Post cards')
  rpc.mockResolvedValueOnce({ ok: true, enabled: true, missing_env: ['ART_KEY'], warnings: ['Other warning'] })
  click('Install')
  await waitFor(() => expect(actions.refresh).toHaveBeenCalledWith(owner))
  const item = { ...plugin, status: 'needsCredentials', action: 'configure', missingEnv: ['ART_KEY'] } as const
  view.rerender(<AppPack {...props} dependencies={[item]} />)
  const warnings = () => $notifications.get().filter(note => note.kind === 'warning')
  expect.soft(warnings().map(note => note.message)).toEqual(['Other warning'])
  if (save) {
    vi.spyOn(hermes, 'getEnvVars').mockResolvedValue({})
    vi.spyOn(hermes, 'setEnvVar').mockResolvedValue({ ok: true })
    click(c.configure)
    fireEvent.change(await screen.findByPlaceholderText('ART_KEY'), { target: { value: 'test-label' } })
    click('Save')
    await waitFor(() => expect(screen.queryByPlaceholderText('ART_KEY')).toBeNull())
    click('Done')
    await waitFor(() => expect(actions.refresh).toHaveBeenCalledTimes(2))
    view.rerender(<AppPack {...props} dependencies={[{ ...plugin, status: 'ready', action: undefined }]} />)
    expect(screen.getByText('1 of 1 set up')).toBeTruthy()
    expect.soft(warnings().map(note => note.message)).toEqual(['Other warning'])
  }
  view.unmount()
  if (save) {
    expect(warnings().map(note => note.message)).toEqual(['Other warning'])
  } else {
    warnings()
      .find(note => note.message.includes('ART_KEY'))
      ?.action?.onClick()
    await waitFor(() => expect(actions.configure).toHaveBeenCalledWith(owner, plugin))
  }
})

it('keeps a late key reminder until the same copy reports ready', async () => {
  const view = render(<AppPack {...props} />)
  click(c.review)
  await screen.findByText('Post cards')
  const reply = Promise.withResolvers<unknown>()
  rpc.mockReturnValueOnce(reply.promise)
  click('Install')
  view.unmount()
  reply.resolve({ ok: true, enabled: true, missing_env: ['ART_KEY'] })
  const reminder = () => $notifications.get().some(note => note.message.includes('ART_KEY'))
  await waitFor(() => expect(reminder()).toBe(true))
  const ready = { ...props, dependencies: [{ ...plugin, status: 'ready', action: undefined }] } as const
  const other = render(<AppPack {...ready} owner={{ ...owner, profile: 'other' }} />)
  expect(reminder()).toBe(true)
  other.rerender(<AppPack {...ready} />)
  expect(reminder()).toBe(false)
})

it('requires fresh review after a failed native install and a status read after a timeout', async () => {
  const verifyInstall = vi.fn()
  render(<AppPack {...props} actions={{ ...actions, verifyInstall }} />)
  click(c.review)
  await screen.findByText('Post cards')
  rpc.mockResolvedValueOnce({ ok: false, error: 'raw response' })
  click('Install')
  await screen.findByRole('alert')
  expect(verifyInstall).toHaveBeenCalledWith(owner, plugin, 'failed')
  expect(screen.queryByText('raw response')).toBeNull()
  click('Try again')
  await screen.findByText('Post cards')
  expect(installs()).toHaveLength(1)
  rpc.mockRejectedValueOnce(new Error('request timed out after 120s: plugins.manage'))
  click('Install')
  await screen.findByText(c.uncertain)
  expect(verifyInstall).toHaveBeenCalledWith(owner, plugin, 'uncertain')
  expect(screen.queryByRole('button', { name: c.review })).toBeNull()
  click('Try again')
  await screen.findByRole('button', { name: c.review })
  expect(installs()).toHaveLength(2)
})

it('allows applying an update that explicitly preserves every conflicting edit', async () => {
  const update = {
    from: '1',
    to: '2',
    reviewId: 'preserve',
    changes: [],
    preserved: ['SOUL.md'],
    conflicts: ['SOUL.md'],
    canApply: true,
    removedDependencies: ['art']
  }
  render(<AppPack {...props} update={update} />)
  click(c.reviewUpdate)
  expect(screen.getByText(c.retainedConflicts)).toBeTruthy()
  expect(screen.getByText(c.removedDependencies)).toBeTruthy()
  click(c.keepAndApply)
  await waitFor(() => expect(actions.applyUpdate).toHaveBeenCalledWith(owner, update, untouched))
})

it('lets people start a chat while optional status is loading', async () => {
  render(<AppPack {...props} loading />)
  click('Start chat')
  await waitFor(() => expect(actions.startChat).toHaveBeenCalledWith(owner))
})

it('previews skills, purpose, costs and scope without setup or review before Add', () => {
  render(<AppPack {...props} owner={null} />)
  const heading = screen.getByRole('heading', { name: 'Included plugins' })
  expect(heading.parentElement?.textContent).toBe(heading.textContent)
  for (const text of [c.preview, 'sprite-sheet', 'Draw sprites', 'Credits per image', c.agent]) {
    expect(screen.getByText(text)).toBeTruthy()
  }
  expect(screen.queryByRole('button')).toBeNull()
  expect(rpc).not.toHaveBeenCalled()
})

it('keeps the key, payment caution and choices ahead of expandable plugin details', () => {
  const description = 'Long service disclosure. '.repeat(50).trim()
  render(<AppPack {...props} dependencies={[{ ...plugin, cost: undefined, description, requiresEnv: ['ART_KEY'] }]} />)
  const details = screen.getByText(description).closest('details')!
  expect(details.open).toBe(false)
  for (const node of [
    screen.getByText('ART_KEY'),
    screen.getByText(/charges may apply/i),
    button(c.review),
    button(c.skip)
  ]) {
    expect(node.compareDocumentPosition(details) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  }
  fireEvent.click(details.querySelector('summary')!)
  expect(details.open).toBe(true)
  expect(rpc).not.toHaveBeenCalled()
})

it('allows skipping optional work and starting chat without consent or an install', async () => {
  render(
    <AppPack
      {...props}
      dependencies={[plugin, { kind: 'connector', name: 'drive', required: true, status: 'ready' }]}
    />
  )
  expect(screen.getByRole('heading', { name: 'Apps it can use' })).toBeTruthy()
  click(c.skip)
  await waitFor(() => expect(actions.refresh).toHaveBeenCalledWith(owner))
  expect(actions.skip).toHaveBeenCalledWith(owner, plugin)
  click('Start chat')
  await waitFor(() => expect(actions.startChat).toHaveBeenCalledWith(owner))
  expect(rpc).not.toHaveBeenCalled()
})

it('uses the native review and installer for one pinned plugin on the receipt owner, never the current agent', async () => {
  render(<AppPack {...props} />)
  click(c.review)
  await screen.findByText('Post cards')
  expect(installs()).toHaveLength(0)
  expect((screen.getByRole('combobox') as HTMLButtonElement).disabled).toBe(true)
  click('Cancel')
  await waitFor(() => expect(actions.verifyInstall).toHaveBeenCalledWith(owner, plugin, 'declined'))
  await waitFor(() => expect((button(c.review) as HTMLButtonElement).disabled).toBe(false))
  actions.refresh.mockClear()
  expect(installs()).toHaveLength(0)
  click(c.review)
  await screen.findByText('Post cards')
  click('Install')
  await waitFor(() => expect(actions.refresh).toHaveBeenCalledWith(owner))
  expect(installs()).toHaveLength(1)
  expect(installs()[0].slice(0, 4)).toEqual([
    'studio',
    'game-2',
    'plugins.manage',
    {
      action: 'install',
      identifier: 'org/kit#art',
      catalog_name: 'art',
      profile: 'game-2',
      inspected_sha: ref,
      force: false,
      enable: true,
      capability_consent: { sha: ref, hash }
    }
  ])
  expect(rpc.mock.calls.every(([machine, profile]) => machine === 'studio' && profile === 'game-2')).toBe(true)
})

it.each([{ profile: 'default' }, { profile: '' }, { connectionId: '' }])(
  'does not fall back to the active route: %o',
  invalid => {
    render(<AppPack {...props} owner={{ ...owner, ...invalid }} />)
    expect(screen.queryByRole('button', { name: c.review })).toBeNull()
    expect(screen.getByRole('alert')).toBeTruthy()
    expect(rpc).not.toHaveBeenCalled()
  }
)

it.each([
  [{ status: 'unknown' }, inspection],
  [{ ...lookup, entry: { ...lookup.entry, sha: 'b'.repeat(40) } }, inspection],
  [lookup, { ...inspection, sha: 'c'.repeat(40) }],
  [lookup, { ...inspection, agent: false, desktop: true }],
  [{ ...lookup, entry: { ...lookup.entry, subdir: 'other' } }, inspection]
])('refuses a removed, repinned or mismatched plugin', async (entry, probe) => {
  rpc.mockResolvedValueOnce(entry).mockResolvedValueOnce(probe)
  render(<AppPack {...props} />)
  click(c.review)
  await screen.findByRole('alert')
  expect(screen.queryByRole('button', { name: 'Install' })).toBeNull()
  expect(installs()).toHaveLength(0)
})

it('requires a successful preparation before any inspection, including retries', async () => {
  actions.prepareInstall.mockRejectedValueOnce(new Error('stale review'))
  render(<AppPack {...props} />)
  click(c.review)
  await screen.findByRole('alert')
  expect(rpc).not.toHaveBeenCalled()
  click('Try again')
  await screen.findByText('Post cards')
  expect(actions.prepareInstall).toHaveBeenCalledTimes(2)
  expect(actions.prepareInstall).toHaveBeenCalledWith(owner, plugin)
  expect(installs()).toHaveLength(0)
})

it('drops an open consent review on copy change', async () => {
  const view = render(<AppPack {...props} />)
  click(c.review)
  await screen.findByText('Post cards')
  view.rerender(<AppPack {...props} owner={{ ...owner, profile: 'other' }} />)
  expect(screen.queryByText('Post cards')).toBeNull()
  expect(screen.queryByRole('button', { name: 'Install' })).toBeNull()
})

it('keeps configuration scoped to the receipt and uses a masked, empty credential field', async () => {
  const get = vi.spyOn(hermes, 'getEnvVars').mockResolvedValue({})
  const item: AppPackDependency = {
    ...plugin,
    status: 'needsCredentials',
    action: 'configure',
    missingEnv: ['ART_KEY']
  }
  const view = render(<AppPack {...props} dependencies={[item]} />)
  click(c.configure)
  await waitFor(() => expect(get).toHaveBeenCalledWith({ connectionId: 'studio', profile: 'game-2' }))
  const field = view.container.querySelector('input[type=password]') as HTMLInputElement
  expect(field.value).toBe('')
  view.rerender(<AppPack {...props} dependencies={[item]} owner={{ ...owner, connectionId: 'other' }} />)
  expect(view.container.querySelector('input')).toBeNull()
})

it('retries a failed owner-scoped action, never shows exception contents and disables repeated clicks', async () => {
  const item: AppPackDependency = { kind: 'mcp', name: 'canvas', status: 'failed', action: 'configure', required: true }
  const pending = Promise.withResolvers<void>()
  actions.configure.mockReturnValueOnce(pending.promise)
  render(<AppPack {...props} dependencies={[item]} />)
  click(c.configure)
  expect((button('Start chat') as HTMLButtonElement).disabled).toBe(true)
  expect(screen.queryByRole('button', { name: c.skip })).toBeNull()
  pending.reject(new Error('sensitive backend output'))
  await screen.findByRole('alert')
  expect(screen.queryByText(/sensitive backend/)).toBeNull()
  click('Try again')
  await waitFor(() => expect(actions.configure).toHaveBeenCalledTimes(2))
  expect(actions.configure).toHaveBeenLastCalledWith(owner, item)
})

it('shows preserved edits and conflicts before allowing a reviewed, non-destructive update', async () => {
  const update = {
    from: '1.0',
    to: '1.1',
    reviewId: 'review-1',
    changes: ['skills/daily-newspaper/SKILL.md'],
    preserved: ['SOUL.md', 'routine:morning-edition:delivery'],
    conflicts: ['cron/jobs.json'],
    canApply: false
  }
  const view = render(<AppPack {...props} update={update} />)
  click(c.reviewUpdate)
  for (const [path, label] of [
    ['skills/daily-newspaper/SKILL.md', 'Skill · Daily Newspaper'],
    ['routine:morning-edition:delivery', 'Routine · Morning Edition · Delivery'],
    ['SOUL.md', 'Instructions']
  ]) {
    const details = screen.getByText(path).closest('details')!
    expect(details.open).toBe(false)
    expect(details.querySelector('summary')?.textContent).toBe(label)
  }
  expect(screen.getByText('cron/jobs.json')).toBeTruthy()
  expect(screen.queryByRole('button', { name: c.apply })).toBeNull()
  const next = { ...update, reviewId: 'review-2', conflicts: [], canApply: true }
  view.rerender(<AppPack {...props} update={next} />)
  expect(screen.queryByRole('button', { name: c.apply })).toBeNull()
  click(c.reviewUpdate)
  click(c.apply)
  await waitFor(() => expect(actions.applyUpdate).toHaveBeenCalledWith(owner, next, untouched))
})

const weekly = {
  id: 'weekly',
  name: 'Weekly report',
  active: true,
  pauses: true,
  can_keep: true,
  before: { prompt: 'Old words', schedule: '0 8 * * 1' },
  after: { prompt: 'New words', schedule: '*/5 * * * *' },
  files: [] as string[]
}
const plain = {
  from: '1.0',
  to: '1.1',
  reviewId: 'routines',
  changes: ['routine:weekly:prompt'],
  preserved: [],
  conflicts: [],
  canApply: true
}

it('shows old and new routine text, pauses by default and keeps one running only when asked', async () => {
  const steady = { ...weekly, id: 'daily', name: 'Daily', pauses: false, can_keep: false }
  render(<AppPack {...props} update={{ ...plain, routines: [weekly, steady] }} />)
  click(c.reviewUpdate)
  for (const text of ['Old words', 'New words', /0 8 \* \* 1/, /\*\/5 \* \* \* \*/]) {
    expect(screen.getAllByText(text)).toHaveLength(2)
  }
  expect(screen.getByText(c.pauses)).toBeTruthy()
  expect(screen.getAllByText(c.staysOn)).toHaveLength(1)
  const keep = screen.getByRole('checkbox', { name: c.keepRunning })
  expect(keep.getAttribute('aria-checked')).toBe('false')
  fireEvent.click(keep)
  expect(screen.queryByText(c.pauses)).toBeNull()
  click(c.apply)
  await waitFor(() => expect(actions.applyUpdate).toHaveBeenCalledOnce())
  expect(actions.applyUpdate.mock.calls[0][2]).toEqual({ keepRunning: ['weekly'], acceptSource: false })
})

it('shows where results go now and after a delivery-only update, and can keep the routine running', async () => {
  const moved = { ...weekly, before: { delivery: 'local' }, after: { delivery: 'inbox' } }
  render(<AppPack {...props} update={{ ...plain, changes: ['routine:weekly:delivery'], routines: [moved] }} />)
  click(c.reviewUpdate)
  const row = screen.getByText('Weekly report').closest('section')!
  expect([...row.querySelectorAll('dt, dd')].map(item => item.textContent)).toEqual([
    `${c.delivery} · ${c.now}`,
    'Kept in Runs only',
    `${c.delivery} · ${c.afterUpdate}`,
    'inbox'
  ])
  expect(row.textContent).toContain(c.pauses)
  fireEvent.click(screen.getByRole('checkbox', { name: c.keepRunning }))
  click(c.apply)
  await waitFor(() => expect(actions.applyUpdate).toHaveBeenCalledOnce())
  expect(actions.applyUpdate.mock.calls[0][2]).toEqual({ keepRunning: ['weekly'], acceptSource: false })
})

it('says which files changed when a running routine pauses for them alone', async () => {
  const files = ['SOUL.md', 'skills/report/scripts/run.py']
  render(<AppPack {...props} update={{ ...plain, routines: [{ ...weekly, before: {}, after: {}, files }] }} />)
  click(c.reviewUpdate)
  const row = screen.getByText('Weekly report').closest('section')!
  expect([...row.querySelectorAll('dd')].map(item => item.textContent)).toEqual(files)
  expect(row.textContent).toContain(c.usedFiles)
  expect(row.textContent).toContain(c.pauses)
  fireEvent.click(screen.getByRole('checkbox', { name: c.keepRunning }))
  click(c.apply)
  await waitFor(() => expect(actions.applyUpdate).toHaveBeenCalledOnce())
  expect(actions.applyUpdate.mock.calls[0][2]).toEqual({ keepRunning: ['weekly'], acceptSource: false })
})

it('names both repositories and needs its own yes before an update from another one', async () => {
  const sourceChange = { old: 'https://example.org/first', new: 'https://example.org/second (agent)' }
  render(<AppPack {...props} update={{ ...plain, sourceChange }} />)
  click(c.reviewUpdate)
  expect(screen.getByRole('alert').textContent).toBe(c.newSource(sourceChange.old, sourceChange.new))
  expect((button(c.apply) as HTMLButtonElement).disabled).toBe(true)
  fireEvent.click(screen.getByRole('checkbox', { name: c.acceptSource }))
  click(c.apply)
  await waitFor(() => expect(actions.applyUpdate).toHaveBeenCalledOnce())
  expect(actions.applyUpdate.mock.calls[0][2]).toEqual({ keepRunning: [], acceptSource: true })
})

it('saves an env key inline without echoing it and refreshes setup immediately', async () => {
  const get = vi.spyOn(hermes, 'getEnvVars').mockResolvedValue({})
  const set = vi.spyOn(hermes, 'setEnvVar').mockResolvedValue({ ok: true })
  const item: AppPackDependency = {
    kind: 'env',
    name: 'MY_API_KEY',
    required: true,
    status: 'needsCredentials',
    action: 'configure',
    missingEnv: ['MY_API_KEY']
  }
  const view = render(<AppPack {...props} dependencies={[item]} />)
  click(c.configure)
  expect(actions.configure).not.toHaveBeenCalled()
  const field = (await screen.findByPlaceholderText('MY_API_KEY')) as HTMLInputElement
  expect(get).toHaveBeenCalledWith({ connectionId: 'studio', profile: 'game-2' })
  expect(field.type).toBe('password')
  fireEvent.change(field, { target: { value: 'secret-value-123' } })
  click('Save')
  await waitFor(() =>
    expect(set).toHaveBeenCalledWith('MY_API_KEY', 'secret-value-123', { connectionId: 'studio', profile: 'game-2' })
  )
  await waitFor(() => expect(actions.refresh).toHaveBeenCalledExactlyOnceWith(owner))
  expect(screen.queryByPlaceholderText('MY_API_KEY')).toBeNull()
  expect(view.container.textContent).not.toContain('secret-value-123')
  click('Done')
  expect(actions.refresh).toHaveBeenCalledTimes(1)
})

it('opens inline masked input for an optional env row even when missingEnv is omitted', async () => {
  vi.spyOn(hermes, 'getEnvVars').mockResolvedValue({})
  const item: AppPackDependency = {
    kind: 'env',
    name: 'OPT_TOKEN',
    required: false,
    status: 'unknown',
    action: 'configure'
  }
  render(<AppPack {...props} dependencies={[item]} />)
  click(c.configure)
  expect(actions.configure).not.toHaveBeenCalled()
  const field = (await screen.findByPlaceholderText('OPT_TOKEN')) as HTMLInputElement
  expect(field.type).toBe('password')
})

it('keeps a multi-key credential panel open after saving the first key and refreshing', async () => {
  vi.spyOn(hermes, 'getEnvVars').mockResolvedValue({})
  vi.spyOn(hermes, 'setEnvVar').mockResolvedValue({ ok: true })
  const item: AppPackDependency = {
    ...plugin,
    status: 'needsCredentials',
    action: 'configure',
    missingEnv: ['KEY_ONE', 'KEY_TWO']
  }
  const view = render(<AppPack {...props} dependencies={[item]} />)
  click(c.configure)
  fireEvent.change(await screen.findByPlaceholderText('KEY_ONE'), { target: { value: 'first' } })
  fireEvent.change(screen.getByPlaceholderText('KEY_TWO'), { target: { value: 'draft-two' } })
  fireEvent.click(screen.getAllByRole('button', { name: 'Save' })[0])
  await waitFor(() => expect(actions.refresh).toHaveBeenCalledTimes(1))
  view.rerender(<AppPack {...props} dependencies={[{ ...item, missingEnv: ['KEY_TWO'] }]} />)
  expect((screen.getByPlaceholderText('KEY_TWO') as HTMLInputElement).value).toBe('draft-two')
})

it('includes the server focus parameter on MCP configure links', () => {
  const url = new URL(
    appPackConfigureHref(owner, { kind: 'mcp', name: 'wire', required: false }),
    'https://example.org'
  )
  expect(url.searchParams.get('connection')).toBe(owner.connectionId)
  expect(url.searchParams.get('agentProfile')).toBe(owner.profile)
  expect(url.searchParams.get('server')).toBe('wire')
})

it('renders a distinct recalled status and reason for removed plugins before and after Add', () => {
  const report = {
    profile: owner.profile,
    name: plugin.name,
    ref: plugin.ref!,
    required: plugin.required,
    catalog_ref: '',
    identifier: '',
    status: 'recalled',
    action: null,
    ready: false,
    installed: false,
    enabled: false,
    removed_reason: 'Steals API keys'
  }
  const noCost = { ...plugin, cost: undefined }
  const preview = appPackPlugin(null, noCost, report)
  expect(preview).toMatchObject({ status: 'recalled', removedReason: 'Steals API keys' })
  expect(preview.action).toBeUndefined()

  const installed = appPackPlugin(owner, noCost, { ...report, catalog_ref: plugin.ref!, installed: true })
  expect(installed).toMatchObject({ status: 'recalled', removedReason: 'Steals API keys' })
  expect(installed.action).toBeUndefined()

  const view = render(<AppPack {...props} dependencies={[preview]} owner={null} />)
  const previewStatus = screen.getByText('Removed from catalog')
  const previewReason = screen.getByText('Steals API keys')
  expect(previewStatus.className).toContain('text-destructive')
  expect(previewReason.className).toContain('text-destructive')
  expect(screen.queryByText(c.charges)).toBeNull()
  expect(screen.queryByText(c.blocked)).toBeNull()

  view.rerender(<AppPack {...props} dependencies={[installed]} owner={owner} />)
  const installedStatus = screen.getByText('Removed from catalog')
  const installedReason = screen.getByText('Steals API keys')
  expect(installedStatus.className).toContain('text-destructive')
  expect(installedReason.className).toContain('text-destructive')
  expect(screen.queryByText(c.charges)).toBeNull()
  expect(screen.queryByText(c.blocked)).toBeNull()
  expect(screen.queryByRole('button', { name: c.review })).toBeNull()
  expect(screen.queryByRole('button', { name: c.configure })).toBeNull()
})

it('renders Set key before an enabled Turn on button when a switched-off MCP server misses a key', async () => {
  const enableMcp = vi.fn()
  const server: AppPackDependency = {
    kind: 'mcp',
    name: 'wire',
    required: false,
    status: 'unknown',
    action: 'configure',
    server: { name: 'wire', url: 'https://example.org/mcp', enabled: false, headers: { Auth: 'Bearer ${WIRE_KEY}' } }
  }
  const env: AppPackDependency = {
    kind: 'env',
    name: 'WIRE_KEY',
    required: false,
    status: 'needsCredentials',
    action: 'configure',
    missingEnv: ['WIRE_KEY']
  }
  render(<AppPack {...props} actions={{ ...actions, enableMcp }} dependencies={[env, server]} />)
  const setKey = button(c.setKey) as HTMLButtonElement
  const turnOn = button(c.turnOn) as HTMLButtonElement
  expect(setKey.compareDocumentPosition(turnOn) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect(turnOn.disabled).toBe(false)
  fireEvent.click(turnOn)
  await waitFor(() => expect(enableMcp).toHaveBeenCalledWith(owner, server))
})
