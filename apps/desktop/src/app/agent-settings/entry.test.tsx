import { host } from '@hermes/plugin-sdk'
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { pluginSettingsRouteHref } from '@/contrib/settings-pages'
import { en } from '@/i18n/en'
import { fishAccessTarget } from '@/lib/api-keys-target'
import { queryClient } from '@/lib/query-client'
import { engineKeyRoute } from '@/lib/voice-live'
import { $agentPlugins, $agentPluginsStatus } from '@/store/agent-plugins'
import type * as GatewayStore from '@/store/gateway'
import { requestGatewayForAgent } from '@/store/gateway'
import { $notifications } from '@/store/notifications'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $settingsScopeOverride } from '@/store/settings-scope'
import { $shellChoice } from '@/store/shell-variant'

import { routinesCopy } from '../routines/routines-copy'
import { closeRoutineSheet, selectRoutine } from '../routines/routines-store'

import { SettingsView } from './entry'
import { $lastViewedAgent } from './landing'

const routines = routinesCopy('en')

const plugin = {
  description: '',
  key: 'image_gen/fal',
  name: 'Fal',
  source: 'user',
  status: 'enabled',
  version: '1',
  settings_schema: [{ description: '', key: 'region', label: 'Region', required: false, type: 'string', value: 'us' }]
}

const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
  if (method === 'plugins.manage') {
    return params?.action === 'list' ? { plugins: [plugin] } : { ok: true, plugin }
  }

  // The agent page counts connectors from the same list the Connectors page reads.
  if (method === 'connectors.list') {
    return { connectors: [] }
  }

  return {}
})

const screenPlugin = vi.hoisted(() => ({ tone: 'unknown' as string, open: vi.fn(), start: vi.fn() }))

vi.mock('@/plugins/hermes-bots/screen-open', async original => ({
  ...(await original<object>()),
  openBotScreen: screenPlugin.open,
  startBotScreen: screenPlugin.start
}))

vi.mock('@/app/chat/sidebar/simplified-bot-chat-row', async original => ({
  ...(await original<object>()),
  useBotModeLoaded: () => true
}))
vi.mock('@/plugins/hermes-bots/i18n', async original => (await import('@/test/bots-screen-mocks')).botsI18nMock(original))
vi.mock('@/plugins/hermes-bots/screen-portal', async original =>
  (await import('@/test/bots-screen-mocks')).screenPortalMock(original, screenPlugin)
)

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway })
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  requestGatewayForAgent: vi.fn(
    async (_connectionId: string, _profile: string, method: string, params?: Record<string, unknown>) =>
      requestGateway(method, params)
  )
}))

vi.mock('@/components/chat/code-editor', () => ({
  CodeEditor: ({
    disabled,
    initialValue,
    onChange
  }: {
    disabled?: boolean
    initialValue: string
    onChange: (value: string) => void
  }) => (
    <textarea
      aria-label="Instructions editor"
      defaultValue={initialValue}
      disabled={disabled}
      onChange={event => onChange(event.target.value)}
    />
  )
}))

interface Request {
  path: string
  connectionId?: string
  profile?: string
  method?: string
  body?: unknown
}

const api = vi.fn(async ({ path, method }: Request): Promise<unknown> => {
  const pathname = path.split('?')[0]

  if (pathname === '/api/skills' || pathname === '/api/tools/toolsets') {
    return []
  }

  if (pathname === '/api/cron/jobs') {
    return method === 'POST' ? { id: 'saved', enabled: true } : []
  }

  if (pathname === '/api/messaging/platforms') {
    return { platforms: [] }
  }

  if (pathname === '/api/profiles/sessions') {
    return { sessions: [], total: 0, limit: 5, offset: 0 }
  }

  if (pathname.endsWith('/soul')) {
    return { content: 'Owner instructions' }
  }

  if (pathname === '/api/profiles') {
    return {
      current: 'default',
      profiles: [
        {
          name: 'default',
          is_default: true,
          path: '/test/hermes',
          has_env: false,
          model: null,
          provider: null,
          skill_count: 0
        }
      ]
    }
  }

  if (pathname === '/api/providers/oauth') {
    return { providers: [], connections: [] }
  }

  if (pathname === '/api/providers/custom-endpoints') {
    return { endpoints: [] }
  }

  return {}
})

const defaultApi = api.getMockImplementation()!

const originalDesktop = window.hermesDesktop

// Exercise the real lazy-route boundary after mocks are initialized, before the
// interaction clock starts; a static import would bypass that loading boundary.
beforeAll(async () => {
  HTMLElement.prototype.scrollIntoView ??= () => undefined
  await import('./index')
}, 60_000)

beforeEach(() => {
  screenPlugin.tone = 'unknown'
  screenPlugin.open.mockReset()
  screenPlugin.start.mockReset()
  vi.spyOn(host, 'profileRoutes').mockResolvedValue([])
  closed.mockReset()
  $notifications.set([])
  queryClient.clear()
  api.mockClear()
  api.mockImplementation(defaultApi)
  requestGateway.mockClear()
  vi.mocked(requestGatewayForAgent).mockClear()
  window.hermesDesktop = { api } as unknown as typeof window.hermesDesktop
  $profiles.set([])
  $activeGatewayProfile.set('default')
  $apiRequestScope.set({ connectionId: 'beta', profile: 'default' })
  $agentPlugins.set([])
  $agentPluginsStatus.set('idle')
  $shellChoice.set(true)
})
afterEach(() => {
  cleanup()
  queryClient.clear()
  window.hermesDesktop = originalDesktop
  $apiRequestScope.set({ profile: null, connectionId: null })
  $settingsScopeOverride.set(null)
  $shellChoice.set(false)
  closeRoutineSheet()
  selectRoutine(null)
})

function LocationProbe() {
  const location = useLocation()

  return <span data-testid="location">{`${location.pathname}${location.search}`}</span>
}

const closed = vi.fn()

function mount(path: string) {
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[path]}>
        <SettingsView onClose={closed} />
        <LocationProbe />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

it.each(['', '&connection=beta'])(
  'pins every real overview request to one native owner (%s)',
  async connection => {
    mount(`/settings?agentProfile=default${connection}`)
    await screen.findByRole('heading', { name: 'Who it is' })
    const paths = ['/api/config', '/api/skills', '/api/tools/toolsets', '/api/cron/jobs?profile=default']

    await waitFor(() => {
      for (const path of paths) {
        const request = api.mock.calls.find(([request]) => request.path === path)?.[0]

        expect(request).toBeDefined()
        // An absent connection would dispatch through the native primary instead.
        expect(request?.connectionId).toBe('beta')
        expect(request?.profile).toBe('default')
      }
    })
    act(() => $apiRequestScope.setKey('connectionId', 'alpha'))
    expect(await screen.findByRole('button', { name: 'Open agent' })).toBeTruthy()
    expect(screen.queryByText('Who it is')).toBeNull()
  }
)

it.each([true, false])('focuses Fish setup for the requested agent after status loads, redesign=%s', async redesigned => {
  $shellChoice.set(redesigned)
  $settingsScopeOverride.set('other')
  const owner = { connectionId: 'beta', profile: 'studio' }
  const status = Promise.withResolvers<Record<string, unknown>>()
  const path = '/api/audio/voice-live/status'

  api.mockImplementation(async request => {
    if (request.path === '/api/config') {
      return { voice: { voice_chat_mode: 'chained' } }
    }
    if (request.path === '/api/config/schema') {
      return { fields: { 'voice.voice_chat_mode': { type: 'select', options: ['chained', 'fish-live'] } } }
    }

    return request.path === path ? status.promise : defaultApi(request)
  })
  mount(fishAccessTarget(owner))

  await waitFor(() => expect(api).toHaveBeenCalledWith(expect.objectContaining({ ...owner, path })))
  expect(screen.getByTestId('location').textContent).toContain('voiceAccess=fish-live')
  status.resolve({
    ok: true,
    mode: 'chained',
    engines: { 'fish-live': { credentials: { api_key: false, subscription: false } } }
  })

  await waitFor(() => expect(window.document.activeElement?.getAttribute('data-engine')).toBe('fish-live'))
  await waitFor(() => expect(screen.getByTestId('location').textContent).not.toContain('voiceAccess='))
  const current = new URL(screen.getByTestId('location').textContent!, 'app://hermes')
  if (redesigned) {
    expect(current.searchParams.get('connection')).toBe(owner.connectionId)
    expect(current.searchParams.get('agentProfile')).toBe(owner.profile)
    expect($settingsScopeOverride.get()).toBe('other')
  } else {
    expect(current.searchParams.get('agentProfile')).toBeNull()
    expect($settingsScopeOverride.get()).toBe(owner.profile)
  }
})

it.each([false, true])('opens the correct agent’s ElevenLabs key editor with redesign=%s', async redesigned => {
  $shellChoice.set(redesigned)
  $settingsScopeOverride.set('other')
  const owner = { connectionId: 'beta', profile: 'studio' }
  api.mockImplementation(async request =>
    request.path === '/api/env'
      ? { ELEVENLABS_API_KEY: { category: 'tool', is_password: true, is_set: false } }
      : defaultApi(request)
  )
  mount(engineKeyRoute('elevenlabs-live', owner))

  await waitFor(() => expect(window.document.activeElement?.id).toBe('credential-key-ELEVENLABS_API_KEY'))
  expect(window.document.activeElement?.querySelector('input')).toBeTruthy()
  await waitFor(() => expect(screen.getByTestId('location').textContent).not.toContain('key='))
  expect($settingsScopeOverride.get()).toBe(redesigned ? 'other' : owner.profile)
  const reads = api.mock.calls.filter(([request]) => request.path === '/api/env')
  expect(reads.length).toBeGreaterThan(0)
  expect(reads.every(([request]) => request.profile === owner.profile)).toBe(true)
})

it('keeps Classic from opening Fish setup for a namesake on another gateway', async () => {
  $shellChoice.set(false)
  mount(fishAccessTarget({ connectionId: 'alpha', profile: 'default' }))
  await waitFor(() => expect(screen.getByTestId('location').textContent).toMatch(/^\/profiles(\?|$)/))
  expect(api.mock.calls.some(([request]) => request.path === '/api/audio/voice-live/status')).toBe(false)
})

it('sends the classic shell from an agent-only route to the Profiles page', async () => {
  $shellChoice.set(false)
  mount('/settings?agentProfile=default&connection=beta&panel=settings&tab=agent:instructions')
  // Classic has no agent page: it must not land on Model settings with a stale agentProfile.
  await waitFor(() => expect(screen.getByTestId('location').textContent).toMatch(/^\/profiles(\?|$)/))
  expect(screen.getByTestId('location').textContent).not.toContain('agentProfile')
  expect(screen.queryByRole('textbox', { name: 'Instructions editor' })).toBeNull()
  expect(screen.queryByRole('button', { name: 'Open agent' })).toBeNull()
  expect(api.mock.calls.some(([request]) => request.path.endsWith('/soul'))).toBe(false)
})

it.each([false, true])('opens and saves the existing plugin route with redesign=%s', async redesigned => {
  $shellChoice.set(redesigned)
  mount(pluginSettingsRouteHref({ agent: plugin.key }, 'default'))
  const region = await screen.findByLabelText(/Region/)

  expect(screen.queryByRole('button', { name: 'Open agent' })).toBeNull()
  fireEvent.change(region, { target: { value: 'eu' } })
  fireEvent.click(screen.getByRole('button', { name: 'Save settings' }))
  await waitFor(() =>
    expect(requestGateway).toHaveBeenCalledWith('plugins.manage', {
      action: 'settings',
      key: 'image_gen/fal',
      profile: 'default',
      values: { region: 'eu' }
    })
  )
})

it('asks before leaving Instructions with an unsaved draft and keeps it on Keep editing', async () => {
  mount('/settings?agentProfile=default&connection=beta&panel=settings&tab=agent:instructions')
  const editor = await screen.findByRole('textbox', { name: 'Instructions editor' })
  fireEvent.change(editor, { target: { value: 'Unsaved owner instructions' } })
  const breadcrumb = screen.getByRole('navigation', { name: en.simplifiedAgents.agents })
  fireEvent.click(within(breadcrumb).getByRole('button', { name: en.simplifiedAgents.agents }))

  const dialog = await screen.findByRole('dialog')
  expect(within(dialog).getByText('Leave without saving?')).toBeTruthy()
  expect(window.document.activeElement?.textContent).toBe('Keep editing')
  fireEvent.click(within(dialog).getByRole('button', { name: 'Keep editing' }))

  expect(screen.getByTestId('location').textContent).toContain('tab=agent:instructions')
  expect(((await screen.findByRole('textbox', { name: 'Instructions editor' })) as HTMLTextAreaElement).value).toBe(
    'Unsaved owner instructions'
  )
})

it('blocks router-history navigation while Instructions is dirty and keeps the draft on Keep editing', async () => {
  mount('/settings?agentProfile=default&connection=beta&panel=settings&tab=agent:instructions')
  const editor = await screen.findByRole('textbox', { name: 'Instructions editor' })
  fireEvent.change(editor, { target: { value: 'Unsaved via history' } })

  await act(async () => {
    window.history.pushState(null, '', '#/profiles')
  })

  const dialog = await screen.findByRole('dialog')
  expect(within(dialog).getByText('Leave without saving?')).toBeTruthy()
  fireEvent.click(within(dialog).getByRole('button', { name: 'Keep editing' }))

  expect(((await screen.findByRole('textbox', { name: 'Instructions editor' })) as HTMLTextAreaElement).value).toBe(
    'Unsaved via history'
  )
})

it('reaches the intercepted destination when Discard changes is chosen', async () => {
  mount('/settings?agentProfile=default&connection=beta&panel=settings&tab=agent:instructions')
  fireEvent.change(await screen.findByRole('textbox', { name: 'Instructions editor' }), {
    target: { value: 'Leave this draft' }
  })

  await act(async () => {
    window.history.pushState(null, '', '#/profiles')
  })
  const dialog = await screen.findByRole('dialog')
  fireEvent.click(within(dialog).getByRole('button', { name: 'Discard changes' }))

  await waitFor(() => expect(window.location.hash).toBe('#/profiles'))
  expect(screen.queryByRole('dialog')).toBeNull()
  window.history.replaceState(null, '', '/')
})

it("a page's Discard opens its own destination, never a closed page's blocked one", async () => {
  const first = mount('/settings?agentProfile=default&connection=beta&panel=settings&tab=agent:instructions')
  fireEvent.change(await within(first.container).findByRole('textbox', { name: 'Instructions editor' }), {
    target: { value: 'First draft' }
  })

  // A second dirty page asks about a blocked navigation, then closes without answering.
  const second = mount('/settings?agentProfile=default&connection=beta&panel=settings&tab=agent:instructions')
  fireEvent.change(await within(second.container).findByRole('textbox', { name: 'Instructions editor' }), {
    target: { value: 'Second draft' }
  })
  await act(async () => {
    window.history.pushState(null, '', '#/sessions')
  })
  await screen.findByRole('dialog')
  second.unmount()
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

  const breadcrumb = within(first.container).getByRole('navigation', { name: en.simplifiedAgents.agents })
  fireEvent.click(within(breadcrumb).getByRole('button', { name: en.simplifiedAgents.agents }))
  fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Discard changes' }))

  await waitFor(() => expect(within(first.container).getByTestId('location').textContent).toBe('/profiles'))
  expect(window.location.hash).not.toBe('#/sessions')
  window.history.replaceState(null, '', '/')
})

it('keeps asking for a dirty draft while a second agent page mounts and unmounts (HADESK-474)', async () => {
  mount('/settings?agentProfile=default&connection=beta&panel=settings&tab=agent:instructions')
  fireEvent.change(await screen.findByRole('textbox', { name: 'Instructions editor' }), {
    target: { value: 'Draft under a docked page' }
  })

  // A docked Settings tile renders its own agent page beside the dirty one.
  const docked = mount('/settings?agentProfile=default&connection=beta')
  await waitFor(() => expect(screen.getAllByRole('navigation', { name: en.simplifiedAgents.agents })).toHaveLength(2))
  docked.unmount()

  const before = window.location.href
  await act(async () => {
    window.history.pushState(null, '', '#/profiles')
  })

  const dialog = await screen.findByRole('dialog')
  expect(within(dialog).getByText('Leave without saving?')).toBeTruthy()
  expect(window.location.href).toBe(before)
  fireEvent.click(within(dialog).getByRole('button', { name: 'Keep editing' }))
  expect(((await screen.findByRole('textbox', { name: 'Instructions editor' })) as HTMLTextAreaElement).value).toBe(
    'Draft under a docked page'
  )
  window.history.replaceState(null, '', '/')
})

it('leaves without asking once the draft is typed back to the saved instructions', async () => {
  mount('/settings?agentProfile=default&connection=beta&panel=settings&tab=agent:instructions')
  const editor = await screen.findByRole('textbox', { name: 'Instructions editor' })
  fireEvent.change(editor, { target: { value: 'Owner instructions, edited' } })
  fireEvent.change(editor, { target: { value: 'Owner instructions' } })

  expect((screen.getByRole('button', { name: en.profiles.saveSoul }) as HTMLButtonElement).disabled).toBe(true)
  const breadcrumb = screen.getByRole('navigation', { name: en.simplifiedAgents.agents })
  fireEvent.click(within(breadcrumb).getByRole('button', { name: en.simplifiedAgents.agents }))

  await waitFor(() => expect(screen.getByTestId('location').textContent).toBe('/profiles'))
  expect(screen.queryByRole('dialog')).toBeNull()
})

it.each([
  ['a native window lets Reload and close through', 'native', false],
  ['a browser tab keeps its leave prompt', 'browser', true]
])('with a dirty draft, %s', async (_label, host, prompts) => {
  if (host === 'browser') {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  }

  try {
    mount('/settings?agentProfile=default&connection=beta&panel=settings&tab=agent:instructions')
    fireEvent.change(await screen.findByRole('textbox', { name: 'Instructions editor' }), {
      target: { value: 'Unsaved before unload' }
    })

    const unload = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(unload)
    // Electron shows nothing for a refused unload: it would silently swallow Reload and close.
    expect(unload.defaultPrevented).toBe(prompts)
  } finally {
    delete window.document.documentElement.dataset.hermesDesktopHost
  }
})

it('discards Instructions only after the destructive confirmation', async () => {
  mount('/settings?agentProfile=default&connection=beta&panel=settings&tab=agent:instructions')
  fireEvent.change(await screen.findByRole('textbox', { name: 'Instructions editor' }), {
    target: { value: 'Unsaved owner instructions' }
  })
  const breadcrumb = screen.getByRole('navigation', { name: en.simplifiedAgents.agents })
  fireEvent.click(within(breadcrumb).getByRole('button', { name: en.simplifiedAgents.agents }))

  const dialog = await screen.findByRole('dialog')
  fireEvent.click(within(dialog).getByRole('button', { name: 'Discard changes' }))
  await waitFor(() => expect(screen.getByTestId('location').textContent).toBe('/profiles'))
})

it.each([
  ['Overview', ''],
  ['History', '&panel=history'],
  ['Settings', '&panel=settings&tab=agent:general']
])('renders full-page Agent %s without a 340px sidebar panel and with an Agents breadcrumb (HADESK-265)', async (_tab, search) => {
  profilesBackend([profileRow('default'), profileRow('research')])
  $profiles.set([profileRow('default'), profileRow('research')])
  mount(`/settings?agentProfile=default&connection=beta${search}`)

  expect(screen.queryByRole('complementary', { name: en.simplifiedAgents.agents })).toBeNull()
  const breadcrumb = await screen.findByRole('navigation', { name: en.simplifiedAgents.agents })
  expect(within(breadcrumb).getByRole('button', { name: en.simplifiedAgents.agents })).toBeTruthy()
})

it('opens a subpage at its top even when the Overview was scrolled', async () => {
  profilesBackend([profileRow('default')])
  mount('/settings?agentProfile=default&connection=beta')
  await screen.findByText('Who it is')
  const scroller = window.document.querySelector<HTMLElement>('[data-slot="page-scroll"]')!
  scroller.scrollTop = 811

  fireEvent.click(await screen.findByRole('button', { name: /^Skills/ }))
  await screen.findByRole('heading', { name: 'Skills' })

  expect(scroller.scrollTop).toBe(0)
})

it('navigates back to the full-page Agents directory from the Agents breadcrumb (HADESK-265)', async () => {
  profilesBackend([profileRow('default'), profileRow('research')])
  $profiles.set([profileRow('default'), profileRow('research')])
  const route = mountWithRoute('/settings?agentProfile=default&connection=beta')

  const breadcrumb = await screen.findByRole('navigation', { name: en.simplifiedAgents.agents })
  fireEvent.click(within(breadcrumb).getByRole('button', { name: en.simplifiedAgents.agents }))
  await waitFor(() => expect(route()).toBe('/profiles'))
})

it('opens Providers & Keys from the Overview in Settings', async () => {
  profilesBackend([profileRow('default')])
  const route = mountWithRoute('/settings?agentProfile=default&connection=beta')

  fireEvent.click(await screen.findByRole('button', { name: /^AI providers & keys/ }))

  await waitFor(() => {
    expect(route()).toBe('/settings?panel=settings&tab=agent%3Aproviders&agentProfile=default&connection=beta')
  })
})

function profileRow(name: string, extra: Record<string, unknown> = {}) {
  return {
    name,
    is_default: name === 'default',
    path: `/test/${name}`,
    has_env: false,
    model: null,
    provider: null,
    skill_count: 0,
    ...extra
  }
}

/** A backend whose profile list follows its renames and deletes. */
function profilesBackend(initial: ReturnType<typeof profileRow>[]) {
  let rows = initial

  api.mockImplementation(async (request: Request) => {
    const [pathname] = request.path.split('?')
    const target = decodeURIComponent(pathname.replace('/api/profiles/', ''))

    if (request.method === 'DELETE') {
      rows = rows.filter(row => row.name !== target)

      return { ok: true, path: `/test/${target}` }
    }

    if (request.method === 'PATCH') {
      const { new_name } = request.body as { new_name: string }
      rows = rows.map(row => (row.name === target ? profileRow(new_name) : row))

      return { name: new_name, ok: true, path: `/test/${new_name}` }
    }

    return pathname === '/api/profiles' ? { current: 'default', profiles: rows } : defaultApi(request)
  })
}

function mountWithRoute(path: string) {
  let route = ''

  function RouteProbe() {
    const location = useLocation()
    route = location.pathname + location.search

    return null
  }

  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[path]}>
        <SettingsView onClose={() => {}} />
        <RouteProbe />
      </MemoryRouter>
    </QueryClientProvider>
  )

  return () => route
}

it('leaves a deleted agent from its General settings and drops it from every list', async () => {
  profilesBackend([profileRow('default'), profileRow('research')])
  const route = mountWithRoute('/settings?agentProfile=research&connection=beta&panel=settings&tab=agent:general')
  fireEvent.click(await screen.findByRole('button', { name: 'Delete agent' }))
  fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Delete agent' }))

  // Not a "Deleted" notice on the gone agent's page, and the Agents destination must not land back on it.
  await waitFor(() => expect(route()).toBe('/profiles'))
  expect($lastViewedAgent.get()).toBeNull()
  await waitFor(() => expect($profiles.get().map(row => row.name)).toEqual(['default']))
})

it('lists a renamed agent once, under its new name, as soon as the rename lands', async () => {
  profilesBackend([profileRow('default'), profileRow('research')])
  $profiles.set([profileRow('default'), profileRow('research')])
  const route = mountWithRoute('/settings?agentProfile=research&connection=beta&panel=settings&tab=agent:general')
  fireEvent.click(await screen.findByRole('button', { name: /^Rename: / }))
  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'scholar' } })
  fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: en.profiles.rename }))

  await waitFor(() => expect(new URLSearchParams(route().split('?')[1]).get('agentProfile')).toBe('scholar'))
  await waitFor(() => expect($profiles.get().map(row => row.name)).toEqual(['default', 'scholar']))
})

it('renames the default agent from the name it has, not the bot title that masks it', async () => {
  profilesBackend([profileRow('default', { display_name: 'Home', bot_title: 'Concierge' })])
  mountWithRoute('/settings?agentProfile=default&connection=beta&panel=settings&tab=agent:general')
  fireEvent.click(await screen.findByRole('button', { name: /^Rename: / }))

  expect((screen.getByLabelText(en.profiles.displayNameLabel) as HTMLInputElement).value).toBe('Home')
})

it('opens a link naming this machine as "local" in place, without the Open agent gate', async () => {
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  mount('/settings?agentProfile=default&connection=local')

  expect(await screen.findByRole('heading', { name: 'Who it is' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Open agent' })).toBeNull()
})

it('opens the Routines page from the Overview and from an old routines link, with no sheet of its own', async () => {
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  const view = mount('/settings?agentProfile=default')

  fireEvent.click(await screen.findByRole('button', { name: /^Routines/ }))
  await waitFor(() => expect(screen.getByTestId('location').textContent).toBe('/cron'))
  expect(screen.queryByRole('dialog')).toBeNull()
  view.unmount()

  mount('/settings?agentProfile=default&panel=settings&tab=agent:schedules')
  await waitFor(() => expect(screen.getByTestId('location').textContent).toBe('/cron'))
})

it('redirects legacy ?plugin=<key> agent plugin links to ?agent=<key> and renders the form with a Plugins breadcrumb (HADESK-622)', async () => {
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  const route = mountWithRoute('/settings?agentProfile=default&tab=plugins&plugin=image_gen%2Ffal')

  const input = await screen.findByLabelText('Region')
  expect((input as HTMLInputElement).value).toBe('us')

  const params = new URLSearchParams(route().split('?')[1])
  expect(params.get('agent')).toBe('image_gen/fal')
  expect(params.get('plugin')).toBeNull()
  expect(screen.getByRole('heading', { level: 1, name: 'Fal' })).toBeTruthy()

  const nav = screen.getByRole('navigation', { name: en.simplifiedAgents.agents })
  fireEvent.click(within(nav).getByRole('button', { name: 'Plugins' }))
  await waitFor(() => {
    const next = new URLSearchParams(route().split('?')[1])
    expect(next.get('panel')).toBe('capabilities')
    expect(next.get('tab')).toBe('plugins')
    expect(next.get('agent')).toBeNull()
  })
})
