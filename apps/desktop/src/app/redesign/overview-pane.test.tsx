// @vitest-environment jsdom
import { host } from '@hermes/plugin-sdk'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { resetLastScreengrabs } from '@/app/chat/sidebar/portal/portal-agent-screen'
import { refreshCronJobs } from '@/app/cron/cron-actions'
import { $routineSelection, $routineSheet, closeRoutineSheet } from '@/app/routines/routines-store'
import { group, split } from '@/components/pane-shell/tree/model'
import { TreeSplit } from '@/components/pane-shell/tree/renderer/tree-split'
import { $layoutTree, noteActiveTreeGroup, setTreePaneHidden } from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { PortalStatusGlyph } from '@/components/ui/portal-status-glyph'
import { registry } from '@/contrib/registry'
import type * as HermesApi from '@/hermes'
import type { CronJob, ProfileInfo } from '@/hermes'
import { I18nProvider } from '@/i18n'
import type { ChatMessage } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import {
  $groupOverviews,
  type ActiveGroupOverview,
  publishGroupOverview
} from '@/plugins/hermes-bots/canonical-group-overview'
import { $lastRoster } from '@/plugins/hermes-bots/data'
import { botsText } from '@/plugins/hermes-bots/i18n'
import type * as ScreenConnection from '@/plugins/hermes-bots/screen-connection'
import { $artifactRegistry, upsertArtifact } from '@/store/artifacts'
import { $clarifyRequests } from '@/store/clarify'
import { _resetConnectionSocketsForTests, reportConnectionSocket } from '@/store/connection-sockets'
import { beginCronJobsRequest, commitCronJobsRequest, invalidateCronJobsRequests } from '@/store/cron'
import { $fleetRoster } from '@/store/fleet-roster'
import { registerGatewayReconnect } from '@/store/gateway-reconnect'
import { $interfaceMode, setInterfaceMode } from '@/store/interface-mode'
import { _resetItemIndexForTests } from '@/store/item-index'
import { $overviewContributions } from '@/store/overview-contributions'
import { closeOverviewPane, openOverviewPane, OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $portalAgentAvatars } from '@/store/portal-agent-avatar'
import { $profiles } from '@/store/profile'
import {
  clearApprovalRequest,
  clearSecretRequest,
  clearSudoRequest,
  setApprovalRequest
} from '@/store/prompts'
import {
  $connection,
  $gatewayState,
  setActiveSessionId,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import { $lastApprovalContentPane } from '@/store/session-focus'
import { $sessionStates } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'
import { registerToolPanelPane, unregisterToolPanelPane } from '@/store/tool-panel-panes'
import type { SessionInfo } from '@/types/hermes'

import { $activeOverviewKey, toggleOverviewPane } from './developer-tool-panel'
import { OverviewPane } from './overview-pane'

const api = vi.hoisted(() => ({
  getCronJobs: vi.fn(),
  getSessionMessages: vi.fn(),
  pauseCronJob: vi.fn(),
  resumeCronJob: vi.fn()
}))

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<typeof HermesApi>()), ...api }))

const frame = 'data:image/jpeg;base64,AA=='

const screenPlugin = vi.hoisted(() => ({
  frames: vi.fn(async () => ({ data_url: 'data:image/jpeg;base64,AA==' })),
  loaded: false,
  open: vi.fn(),
  tone: 'unknown'
}))

const gatewayScope = vi.hoisted(() => ({ active: null as null | string }))

vi.mock('@/store/gateway', async original => ({
  ...(await original<object>()),
  activeGatewayConnectionId: () => gatewayScope.active
}))

vi.mock('@/app/chat/sidebar/simplified-bot-chat-row', async original => ({
  ...(await original<object>()),
  useBotModeLoaded: () => screenPlugin.loaded
}))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)
vi.mock('@/plugins/hermes-bots/screen-portal', async original =>
  (await import('@/test/bots-screen-mocks')).screenPortalMock(original, screenPlugin)
)
vi.mock('@/plugins/hermes-bots/screen-open', async original => ({
  ...(await original<object>()),
  openBotScreen: screenPlugin.open
}))
vi.mock('@/plugins/hermes-bots/screen-connection', async original => ({
  ...(await original<typeof ScreenConnection>()),
  displayRequest: screenPlugin.frames
}))

const row = (id: string, title: string, profile = 'default') =>
  ({ id, title, profile, last_active: 50, message_count: 3, started_at: 1 }) as SessionInfo

const routine = (id: string, name: string, profile: string) =>
  ({ enabled: true, id, name, profile, schedule: { kind: 'interval', minutes: 60 } }) as CronJob

function paneTree() {
  return (
    <I18nProvider configClient={null}>
      <MemoryRouter>
        <OverviewPane />
      </MemoryRouter>
    </I18nProvider>
  )
}

function renderPane() {
  return render(paneTree())
}

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn()
  $gatewayState.set('open')
  $shellChoice.set(true)
  gatewayScope.active = null
  screenPlugin.loaded = false
  screenPlugin.tone = 'unknown'
  screenPlugin.frames.mockClear()
  screenPlugin.open.mockReset()
  closeRoutineSheet()
  vi.spyOn(host, 'profileRoutes').mockResolvedValue([])
  api.getSessionMessages.mockResolvedValue({ messages: [], session_id: 'active' })
  api.getCronJobs.mockResolvedValue([])
  api.pauseCronJob.mockResolvedValue({})
  api.resumeCronJob.mockResolvedValue({})
})

afterEach(() => {
  cleanup()
  document.querySelectorAll('[data-approval-stack]').forEach(node => node.remove())
  $artifactRegistry.set({})
  clearApprovalRequest()
  $clarifyRequests.set({})
  clearSudoRequest()
  clearSecretRequest()
  $fleetRoster.set(null)
  _resetConnectionSocketsForTests()
  $apiRequestScope.set({ connectionId: null, profile: null })
  $portalAgentAvatars.set({})
  $profiles.set([])
  $gatewayState.set('idle')
  $routineSelection.set(null)
  commitCronJobsRequest(beginCronJobsRequest('\u0000all'), [])
  invalidateCronJobsRequests()
  setActiveSessionId(null)
  $lastRoster.set([])
  $groupOverviews.set({})
  $overviewContributions.set({})
  $lastApprovalContentPane.set(null)
  $layoutTree.set(null)
  noteActiveTreeGroup(null)
  closeOverviewPane()
  unregisterToolPanelPane('plugin-workspace:hermes-bots:screen:ops')
  $shellChoice.set(null)
  resetLastScreengrabs()
  _resetItemIndexForTests()
  vi.restoreAllMocks()
  vi.clearAllMocks()
})

describe('OverviewPane', () => {
  it('renders the empty first view: no Needs you, no routines, no item count or chevron', async () => {
    setSessions([row('quiet', 'Small talk')])
    setSelectedStoredSessionId('quiet')

    const { container } = renderPane()

    await waitFor(() => expect(api.getSessionMessages).toHaveBeenCalledWith('quiet', 'default', expect.anything()))

    expect(screen.queryByText('Needs you')).toBeNull()
    expect(screen.getByText('No routines yet')).toBeTruthy()
    expect(screen.getByText('Files from this chat show up here')).toBeTruthy()

    const routines = container.querySelector<HTMLElement>('[data-section="routines"]')
    const items = container.querySelector<HTMLElement>('[data-section="items"]')

    expect(routines).not.toBeNull()
    expect(routines!.querySelector('.portal-overview-card .portal-overview-empty')?.textContent).toBe('No routines yet')
    expect(items).not.toBeNull()
    expect(items!.querySelector('.portal-overview-card .portal-overview-empty')?.textContent).toBe(
      'Files from this chat show up here'
    )
    expect(within(items!).queryByRole('button')).toBeNull()
    expect(items!.querySelector('.portal-overview-count')).toBeNull()
    expect(screen.getByRole('button', { name: /Routines/ })).toBeTruthy()
  })

  it('renders Needs you with Review, the agent’s routines with a live switch, and its items', async () => {
    setSessions([row('active', 'Launch plan')])
    setSelectedStoredSessionId('active')
    setActiveSessionId('runtime-active')
    setApprovalRequest({
      command: 'rm -rf build',
      description: 'Delete build output',
      requestId: 'approve-1',
      sessionId: 'runtime-active'
    })
    commitCronJobsRequest(beginCronJobsRequest('\u0000all'), [
      routine('brief', 'Morning brief', 'default'),
      routine('other', 'Someone else’s', 'ops')
    ])
    upsertArtifact('active', { kind: 'html', language: 'html', title: 'Status page' }, '<!doctype html><html></html>')

    const { container } = renderPane()

    const needs = await waitFor(() => {
      const section = container.querySelector<HTMLElement>('[data-section="needs"]')

      expect(section).not.toBeNull()

      return section!
    })

    expect(within(needs).getByText('Delete build output')).toBeTruthy()
    expect(within(needs).getByRole('button', { name: 'Review' })).toBeTruthy()

    const agent = container.querySelector<HTMLElement>('[data-section="agent"]')

    expect(within(agent!).getByText('Needs you')).toBeTruthy()
    expect(screen.getByText('Morning brief')).toBeTruthy()
    expect(screen.queryByText('Someone else’s')).toBeNull()

    const toggle = screen.getByRole('switch', { name: 'Disable Morning brief' })

    expect(toggle.getAttribute('aria-checked')).toBe('true')

    const items = container.querySelector<HTMLElement>('[data-section="items"]')

    expect(items!.querySelector('.portal-overview-count')?.textContent).toBe('1')
    expect(within(items!).getByRole('button', { name: /Status page/ })).toBeTruthy()

    fireEvent.click(toggle)

    await waitFor(() =>
      expect(api.pauseCronJob).toHaveBeenCalledWith('brief', { connectionId: null, listed: true, profile: 'default' })
    )
    await waitFor(() => expect(screen.queryByRole('switch', { name: 'Disable Morning brief' })).toBeNull())
  })

  it('lists the chat’s delegations newest first, the newest open, and none of another chat', async () => {
    const delegation = (id: string, goal: string) => ({
      args: { tasks: [{ goal }] },
      argsText: '',
      result: { delegation_id: id, goals: [goal], status: 'dispatched' },
      toolCallId: id,
      toolName: 'delegate_task',
      type: 'tool-call' as const
    })

    const chat = (id: string, parts: ReturnType<typeof delegation>[]) =>
      createClientSessionState(id, [{ id: `${id}-1`, parts, role: 'assistant' } as ChatMessage])

    setSessions([row('fanned', 'Release')])
    setSelectedStoredSessionId('fanned')
    setActiveSessionId('runtime-fanned')
    $sessionStates.set({
      'runtime-fanned': chat('fanned', [delegation('old', 'Check links'), delegation('new', 'Write notes')]),
      'runtime-other': chat('other', [delegation('foreign', 'Not mine')])
    })

    try {
      const { container } = renderPane()
      const section = await waitFor(() => {
        const found = container.querySelector<HTMLElement>('[data-section="subagents"]')
        expect(found).not.toBeNull()

        return found!
      })

      expect(within(section).getAllByRole('button', { name: /1 subagent/i })).toHaveLength(2)
      expect([...section.querySelectorAll('[data-task-id] .work-task-name')].map(node => node.textContent)).toEqual([
        'Write notes'
      ])

      fireEvent.click(within(section).getAllByRole('button', { name: /1 subagent/i })[1]!)
      expect(within(section).getByText('Check links')).toBeTruthy()
      expect(within(section).queryByText('Not mine')).toBeNull()
    } finally {
      act(() => $sessionStates.set({}))
    }
  })

  it('sends Review to the chat’s approval stack', async () => {
    setSessions([row('active', 'Launch plan')])
    setSelectedStoredSessionId('active')
    setActiveSessionId('runtime-active')
    setApprovalRequest({
      command: 'rm -rf build',
      description: 'Delete build output',
      requestId: 'approve-1',
      sessionId: 'runtime-active'
    })

    const stack = document.createElement('section')
    const allow = document.createElement('button')
    const scroll = vi.fn()

    allow.textContent = 'Allow'
    stack.append(allow)
    stack.setAttribute('data-approval-stack', '')
    stack.scrollIntoView = scroll
    document.body.append(stack)

    renderPane()
    fireEvent.click(await screen.findByRole('button', { name: 'Review' }))

    expect(scroll).toHaveBeenCalledWith({ block: 'nearest' })
    expect(document.activeElement).toBe(allow)
  })

  it('filters multi-kind items inline inside Overview without opening a separate Items tab', async () => {
    setSessions([row('multi', 'Research notes')])
    setSelectedStoredSessionId('multi')
    api.getSessionMessages.mockResolvedValue({
      messages: [
        {
          content: 'Check https://nousresearch.com/docs for details.',
          role: 'assistant'
        }
      ],
      session_id: 'multi'
    })
    upsertArtifact('multi', { kind: 'code', language: 'ts', title: 'Helper.ts' }, 'export const x = 1')

    const { container } = renderPane()

    const items = await waitFor(() => {
      const section = container.querySelector<HTMLElement>('[data-section="items"]')
      expect(section?.querySelector('.portal-overview-count')?.textContent).toBe('2')

      return section!
    })

    expect(within(items).getByRole('button', { name: 'All' }).getAttribute('aria-pressed')).toBe('true')
    expect(within(items).getByRole('button', { name: /Helper\.ts/ })).toBeTruthy()
    expect(within(items).getByRole('button', { name: /docs/ })).toBeTruthy()

    fireEvent.click(within(items).getByRole('button', { name: /Web/ }))
    expect(within(items).queryByRole('button', { name: /Helper\.ts/ })).toBeNull()
    expect(within(items).getByRole('button', { name: /docs/ })).toBeTruthy()

    fireEvent.click(within(items).getByRole('button', { name: 'All' }))
    expect(within(items).getByRole('button', { name: /Helper\.ts/ })).toBeTruthy()
  })

  it('shows the last screengrab in the Overview and keeps it once the screen stops', async () => {
    screenPlugin.loaded = true
    screenPlugin.tone = 'live'
    $lastRoster.set([{ connectionId: 'local', name: 'default' }])
    setSessions([row('screen-chat', 'Watch the build')])
    setSelectedStoredSessionId('screen-chat')

    const view = renderPane()
    const image = await waitFor(() => {
      const found = view.container.querySelector<HTMLImageElement>('[data-section="screen"] img')

      expect(found?.getAttribute('src')).toBe(frame)

      return found!
    })

    expect(image.getAttribute('data-seen')).toBe('live')
    expect(view.container.querySelector('[data-section="screen"] .portal-overview-screen-caption')?.textContent).toBe(
      botsText().screen.portalWatching
    )
    expect(screenPlugin.frames).toHaveBeenCalledWith(expect.objectContaining({ name: 'default' }), 'display.thumbnail')

    screenPlugin.tone = 'off'
    view.unmount()
    const stopped = renderPane()

    await waitFor(() => {
      expect(
        stopped.container.querySelector<HTMLImageElement>('[data-section="screen"] img')?.getAttribute('data-seen')
      ).toBe('last')
    })
    expect(stopped.container.querySelector<HTMLImageElement>('[data-section="screen"] img')?.getAttribute('src')).toBe(
      frame
    )
    expect(
      stopped.container.querySelector('[data-section="screen"] .portal-overview-screen-caption')?.textContent
    ).toBe(botsText().screen.heroStopped)
  })

  it('renders no Screen section at all when the bot has no screen', async () => {
    screenPlugin.loaded = true
    screenPlugin.tone = 'unsupported'
    setSessions([row('no-screen', 'Plain chat')])
    setSelectedStoredSessionId('no-screen')

    const { container } = renderPane()

    await waitFor(() => expect(api.getSessionMessages).toHaveBeenCalledWith('no-screen', 'default', expect.anything()))

    expect(container.querySelector('[data-section="screen"]')).toBeNull()
    expect(screenPlugin.frames).not.toHaveBeenCalled()
  })

  it('offers a still preview with an honest placeholder when there is no screengrab yet', async () => {
    screenPlugin.loaded = true
    screenPlugin.tone = 'off'
    setSessions([row('fresh-screen', 'Fresh screen', 'quiet')])
    setSelectedStoredSessionId('fresh-screen')

    renderPane()

    const preview = await screen.findByRole('button', { name: `Screen: ${botsText().screen.heroStopped}` })

    expect(preview.querySelector('img')).toBeNull()
    expect(preview.querySelector('.portal-overview-screen-placeholder')).not.toBeNull()
    expect(screenPlugin.frames).not.toHaveBeenCalled()
  })

  it('opens or focuses the bot’s Screen tab from its Overview preview', async () => {
    screenPlugin.loaded = true
    screenPlugin.tone = 'off'
    $lastRoster.set([{ connectionId: 'local', name: 'default', sourceScoped: true }])
    vi.mocked(host.profileRoutes).mockResolvedValue([
      { connectionId: 'local', mode: 'local', profile: 'default', targetProfile: 'default' }
    ])
    setSessions([row('screen-open', 'Open the screen')])
    setSelectedStoredSessionId('screen-open')

    renderPane()

    fireEvent.click(await screen.findByRole('button', { name: `Screen: ${botsText().screen.heroStopped}` }))

    await waitFor(() => expect(screenPlugin.open).toHaveBeenCalledTimes(1))
    expect(screenPlugin.open.mock.calls[0][0]).toMatchObject({ connectionId: 'local', name: 'default' })
  })

  it('never paints the previous bot’s screengrab under a different bot', async () => {
    screenPlugin.loaded = true
    screenPlugin.tone = 'live'
    $lastRoster.set([
      { connectionId: 'local', name: 'default' },
      { connectionId: 'local', name: 'ops' }
    ])
    setSessions([row('bot-a', 'Bot A')])
    setSelectedStoredSessionId('bot-a')

    const view = renderPane()

    await waitFor(() => expect(view.container.querySelector('[data-section="screen"] img')).not.toBeNull())

    // Bot B has never been grabbed: the very first render after the switch must not reuse Bot A's
    // pixels, even before the effect that would clear them has run.
    setSessions([row('bot-b', 'Bot B', 'ops')])
    setSelectedStoredSessionId('bot-b')
    view.rerender(paneTree())

    expect(view.container.querySelector('[data-section="screen"] img')).toBeNull()
  })

  it('names the default agent and draws its orb as the sidebar does, not as a built-in Hermes', async () => {
    $profiles.set([{ display_name: 'Atlas', is_default: true, name: 'default' } as ProfileInfo])
    setSessions([row('quiet', 'Small talk')])
    setSelectedStoredSessionId('quiet')

    renderPane()

    expect(await screen.findByRole('heading', { name: 'Atlas' })).toBeTruthy()
    expect(screen.queryByRole('heading', { name: 'Hermes' })).toBeNull()
  })

  it('reads a remote default agent’s Bot Mode title and stored artwork from its own machine', async () => {
    // A new chat: no session is focused, so the pane reads the agent in front.
    setSessions([])
    setSelectedStoredSessionId(null)
    $apiRequestScope.set({ connectionId: 'remote', profile: 'default' })
    $fleetRoster.set({
      agents: [
        {
          connectionId: 'remote',
          connectionKind: 'remote',
          connectionLabel: 'Studio',
          handle: 'default',
          profile: 'default',
          profileMetadata: { title: 'Atlas' }
        }
      ],
      primaryConnectionId: 'remote',
      sources: [{ connectionId: 'remote', kind: 'remote', label: 'Studio', reachable: true }]
    })
    $portalAgentAvatars.set({ 'remote:default': { color: '#a33f00', index: 42, inverted: false } })

    const { container } = renderPane()

    // The artwork first: it is keyed by the agent's machine, not by its name.
    await waitFor(() =>
      expect(container.querySelector('.portal-overview-orb .portal-agent-orb')?.getAttribute('data-avatar-index')).toBe(
        '42'
      )
    )
    expect(screen.getByRole('heading', { name: 'Atlas' })).toBeTruthy()
  })

  it('reads a remote agent offline once its gateway’s socket dropped, though the roster last found it reachable', async () => {
    // The window is on This device; the chat in front belongs to Studio, a second gateway.
    setSessions([{ ...row('far', 'Remote plan'), connection_id: 'remote' }])
    setSelectedStoredSessionId('far')
    $fleetRoster.set({
      agents: [
        { connectionId: 'remote', connectionKind: 'remote', connectionLabel: 'Studio', handle: 'default', profile: 'default' }
      ],
      primaryConnectionId: 'local',
      sources: [{ connectionId: 'remote', kind: 'remote', label: 'Studio', reachable: true }]
    })

    const { container } = renderPane()
    const status = () => container.querySelector('.portal-overview-status-dot')?.getAttribute('data-status')
    await waitFor(() => expect(status()).toBeTruthy())
    expect(status()).not.toBe('offline')

    act(() => reportConnectionSocket({}, 'remote', 'closed'))

    await waitFor(() => expect(status()).toBe('offline'))
  })

  it('keeps the window’s own agent Ready when only a side socket to its machine dropped', async () => {
    setSessions([])
    setSelectedStoredSessionId(null)
    $connection.set({ connectionId: 'remote' } as never)
    $apiRequestScope.set({ connectionId: 'remote', profile: 'default' })
    $fleetRoster.set({
      agents: [
        { connectionId: 'remote', connectionKind: 'remote', connectionLabel: 'Studio', handle: 'default', profile: 'default' }
      ],
      primaryConnectionId: 'remote',
      sources: [{ connectionId: 'remote', kind: 'remote', label: 'Studio', reachable: true }]
    })

    const { container } = renderPane()
    const status = () => container.querySelector('.portal-overview-status-dot')?.getAttribute('data-status')
    await waitFor(() => expect(status()).toBeTruthy())

    // A named profile's pooled socket to the same machine drops; the window's own socket stays open.
    act(() => reportConnectionSocket({}, 'remote', 'closed'))
    await new Promise(resolve => setTimeout(resolve, 600))

    expect(status()).not.toBe('offline')
    $connection.set(null)
  })

  it('names a remote chat’s agent neutrally while its roster loads, never with a same-named local profile', async () => {
    $profiles.set([{ display_name: 'Local Atlas', is_default: true, name: 'default' } as ProfileInfo])
    setSessions([{ ...row('far', 'Remote plan'), connection_id: 'remote' }])
    setSelectedStoredSessionId('far')

    renderPane()

    expect(await screen.findByRole('heading', { name: 'Hermes' })).toBeTruthy()
    expect(screen.queryByRole('heading', { name: 'Local Atlas' })).toBeNull()
  })

  it('offers no routine creation when this bot belongs to another machine', async () => {
    setSessions([{ ...row('remote-chat', 'Remote plan', 'ops'), connection_id: 'remote' }])
    setSelectedStoredSessionId('remote-chat')

    renderPane()

    // The header names the bot once the chat's remote owner resolves; only then can the action be
    // judged by the machine it would have created on.
    expect(await screen.findByRole('heading', { name: 'ops' })).toBeTruthy()

    expect(screen.queryByRole('button', { name: 'New routine' })).toBeNull()
    expect($routineSheet.get()).toEqual({ mode: 'closed' })
  })

  it('starts a new routine for this chat’s agent from the empty Routines section', async () => {
    setSessions([row('quiet', 'Small talk', 'ops')])
    setSelectedStoredSessionId('quiet')

    renderPane()

    await waitFor(() => expect(api.getSessionMessages).toHaveBeenCalledWith('quiet', 'ops', expect.anything()))
    await screen.findByText('No routines yet')

    const actions = screen.getAllByRole('button', { name: 'New routine' })

    // The section's always-available + and the empty card's named action are the same door.
    expect(actions.length).toBeGreaterThan(1)
    fireEvent.click(actions[0])

    expect($routineSheet.get()).toEqual({ mode: 'create', profile: 'ops' })
  })

  it('keeps the new routine action in the Routines header when routines are listed', async () => {
    setSessions([row('busy', 'Morning plan', 'ops')])
    setSelectedStoredSessionId('busy')
    commitCronJobsRequest(beginCronJobsRequest('\u0000all'), [routine('brief', 'Morning brief', 'ops')])

    renderPane()

    expect(await screen.findByText('Morning brief')).toBeTruthy()

    const actions = screen.getAllByRole('button', { name: 'New routine' })

    expect(actions).toHaveLength(1)
    fireEvent.click(actions[0])

    expect($routineSheet.get()).toEqual({ mode: 'create', profile: 'ops' })
  })

  it('surfaces a 401 on /api/cron/jobs with Reconnect instead of "No routines yet", then reloads routines', async () => {
    setSessions([row('active', 'Morning plan', 'default')])
    setSelectedStoredSessionId('active')
    api.getCronJobs.mockRejectedValueOnce(new Error('401: {"detail":"Unauthorized"}'))
    await refreshCronJobs('all')

    const reconnect = vi.fn(async () => undefined)
    const offReconnect = registerGatewayReconnect(reconnect)

    try {
      const { container } = renderPane()
      const routines = container.querySelector<HTMLElement>('[data-section="routines"]')!

      expect(within(routines).queryByText('No routines yet')).toBeNull()
      expect(within(routines).getByText('Remote machine sign-in required')).toBeTruthy()
      expect(within(routines).queryByRole('button', { name: 'New routine' })).toBeNull()

      api.getCronJobs.mockResolvedValueOnce([routine('brief', 'Morning brief', 'default')])
      fireEvent.click(within(routines).getByRole('button', { name: 'Reconnect' }))

      await waitFor(() => expect(reconnect).toHaveBeenCalledWith({ forceRevalidate: true }))
      expect(await within(routines).findByText('Morning brief')).toBeTruthy()
      expect(within(routines).queryByText('Remote machine sign-in required')).toBeNull()
    } finally {
      offReconnect()
    }
  })

  it('scopes pending reconnect state to its owner so switching cards does not leak the first machine alert', async () => {
    setSessions([row('a', 'A', 'default'), { ...row('b', 'B', 'ops'), connection_id: 'other-host' }])
    setSelectedStoredSessionId('a')
    api.getCronJobs.mockRejectedValueOnce(new Error('401: Unauthorized'))
    await refreshCronJobs('all')
    api.getCronJobs.mockClear()

    let release!: () => void
    const offReconnect = registerGatewayReconnect(() => new Promise<void>(resolve => { release = resolve }))

    try {
      const view = renderPane()
      const card = () => view.container.querySelector<HTMLElement>('[data-section="routines"]')!

      fireEvent.click(within(card()).getByRole('button', { name: 'Reconnect' }))
      await waitFor(() => expect(release).toBeTruthy())

      setSelectedStoredSessionId('b')
      view.rerender(paneTree())
      expect(within(card()).queryByRole('alert')).toBeNull()
      expect(within(card()).getByText('No routines yet')).toBeTruthy()

      release()
      await waitFor(() => expect(api.getCronJobs).not.toHaveBeenCalled())
      expect(within(card()).getByText('No routines yet')).toBeTruthy()
    } finally {
      offReconnect()
    }
  })

  it('surfaces a non-auth cron load failure with Retry and keeps active-machine failures off other machines', async () => {
    setSessions([row('active', 'Morning plan', 'default')])
    setSelectedStoredSessionId('active')
    api.getCronJobs.mockRejectedValueOnce(new Error('backend unavailable'))
    await refreshCronJobs('all')

    const reconnect = vi.fn(async () => undefined)
    const offReconnect = registerGatewayReconnect(reconnect)

    try {
      const view = renderPane()
      const routines = view.container.querySelector<HTMLElement>('[data-section="routines"]')!

      expect(within(routines).queryByText('No routines yet')).toBeNull()
      expect(within(routines).getByText('Failed to load routines')).toBeTruthy()

      // Another machine's chat must not inherit the active machine's failure.
      setSessions([{ ...row('far', 'Remote plan', 'ops'), connection_id: 'other-host' }])
      setSelectedStoredSessionId('far')
      view.rerender(paneTree())
      expect(within(routines).queryByText('Failed to load routines')).toBeNull()
      expect(within(routines).getByText('No routines yet')).toBeTruthy()

      // Returning to the active machine keeps Retry, which reloads without reconnecting.
      setSessions([row('active', 'Morning plan', 'default')])
      setSelectedStoredSessionId('active')
      view.rerender(paneTree())
      api.getCronJobs.mockResolvedValueOnce([routine('brief', 'Morning brief', 'default')])
      fireEvent.click(within(routines).getByRole('button', { name: 'Retry' }))

      expect(await within(routines).findByText('Morning brief')).toBeTruthy()
      expect(reconnect).not.toHaveBeenCalled()
    } finally {
      offReconnect()
    }
  })

  it('marks the headerless side panel top edge as a drag strip in Simple mode only', () => {
    const previous = $interfaceMode.get()

    try {
      setInterfaceMode('simple')
      const simple = renderPane()
      expect(simple.container.querySelector('.portal-overview')!.hasAttribute('data-top-drag')).toBe(true)
      simple.unmount()

      setInterfaceMode('advanced')
      const advanced = renderPane()
      expect(advanced.container.querySelector('.portal-overview')!.hasAttribute('data-top-drag')).toBe(false)
    } finally {
      setInterfaceMode(previous)
    }
  })
})

describe('OverviewPane in group chat mode (Figma 3175:11109)', () => {
  const makeMember = (id: string, displayName: string, peer = false) => ({
    display_name: displayName,
    handle: id,
    member_id: id,
    profile: id,
    ...(peer ? { target: { installation_id: 'install:peer', kind: 'peer' as const, profile: id } } : {})
  })

  const makeGroup = (overrides: Partial<ActiveGroupOverview> = {}): ActiveGroupOverview => ({
    binding: { connectionId: 'local', profile: 'default', roomId: 'group-room-1' },
    busy: false,
    context: { notes: 'Keep it concise', purpose: 'Coordinate weekly shipping and release checks.' },
    driver: { pending_actions: [], running: true } as ActiveGroupOverview['driver'],
    events: [],
    key: 'canonical:local:default:group-room-1',
    methods: new Set(['groups.attachment.download', 'groups.members.update', 'groups.context']),
    onManageMembers: vi.fn(),
    onOpenSettings: vi.fn(),
    onReviewAction: vi.fn(),
    onSaved: vi.fn(async () => undefined),
    paneId: 'plugin-workspace:hermes-bots:group:launch-crew',
    room: {
      members: [makeMember('ma', 'MA'), makeMember('ada', 'Ada')],
      name: 'Launch crew',
      revision: 1,
      room_id: 'group-room-1'
    },
    statuses: new Map(),
    working: false,
    ...overrides
  })

  it('renders the group name, status, members and purpose, and opens their editors', () => {
    const group = makeGroup()
    publishGroupOverview(group)

    const { container } = renderPane()

    const root = container.querySelector('.portal-overview[data-overview-kind="group"]')
    expect(root).not.toBeNull()
    expect(container.querySelector('.portal-overview-name')?.textContent).toBe('Launch crew')
    expect(container.querySelector('.portal-overview-status-dot')?.getAttribute('data-status')).toBe('ready')
    expect(container.querySelector('.portal-overview-status-word')?.textContent).toBe('Ready')

    // 2 overlapping 88px orbs, no +N overflow pill.
    expect(container.querySelectorAll('[data-overview-orb-stack] .portal-overview-orb')).toHaveLength(2)
    expect(container.querySelector('[data-overview-orb-more]')).toBeNull()

    // Members section in Routines slot with count chip, + button, and 20px orb rows.
    const membersSection = container.querySelector<HTMLElement>('[data-section="members"]')!
    expect(membersSection.querySelector('.portal-overview-count')?.textContent).toBe('2')
    expect(membersSection.querySelectorAll('.portal-overview-row')).toHaveLength(2)
    expect(membersSection.querySelectorAll('.portal-overview-member-orb')).toHaveLength(2)
    expect(within(membersSection).getByText('MA')).toBeTruthy()
    expect(within(membersSection).getByText('Ada')).toBeTruthy()
    expect(within(membersSection).getAllByText('Idle')).toHaveLength(2)

    fireEvent.click(within(membersSection).getByRole('button', { name: 'Manage members' }))
    expect(group.onManageMembers).toHaveBeenCalledOnce()

    // Purpose › section opens Group chat settings and shows summary in card.
    const purposeSection = container.querySelector<HTMLElement>('[data-section="purpose"]')!
    expect(within(purposeSection).getByText('Coordinate weekly shipping and release checks.')).toBeTruthy()
    fireEvent.click(within(purposeSection).getByRole('button', { name: /Purpose/ }))
    expect(group.onOpenSettings).toHaveBeenCalledOnce()
  })

  it('caps the hero avatar stack at 4 orbs and shows +N for 5+ members', () => {
    const members = [
      makeMember('m1', 'One'),
      makeMember('m2', 'Two'),
      makeMember('m3', 'Three'),
      makeMember('m4', 'Four'),
      makeMember('m5', 'Five'),
      makeMember('m6', 'Six')
    ]
    publishGroupOverview(makeGroup({ room: { members, name: 'Big room', revision: 1, room_id: 'group-room-1' } }))

    const { container } = renderPane()

    expect(container.querySelectorAll('[data-overview-orb-stack] .portal-overview-orb')).toHaveLength(4)
    expect(container.querySelector('[data-overview-orb-more]')?.textContent).toBe('+2')
    expect(container.querySelector('[data-section="members"] .portal-overview-count')?.textContent).toBe('6')
  })

  it('shows working and offline member statuses in both the hero status line and member meta slots', () => {
    const ma = makeMember('ma', 'MA')
    const mini = makeMember('mini', 'Mini', true)

    publishGroupOverview(
      makeGroup({
        driver: { peer_routes: [{ member_id: 'mini', status: 'unavailable' }], pending_actions: [] },
        room: { members: [ma, mini], name: 'Build crew', revision: 1, room_id: 'group-room-1' },
        statuses: new Map([['ma', { kind: 'working', startedAt: 100 }]]),
        working: true
      })
    )

    const { container, rerender } = renderPane()

    expect(container.querySelector('.portal-overview-status-dot')?.getAttribute('data-status')).toBe('working')
    expect(container.querySelector('.portal-overview-status-word')?.textContent).toBe('MA working')
    expect(container.querySelector('[data-member-id="ma"] .portal-overview-row-meta')?.getAttribute('data-status-tone')).toBe('working')
    expect(container.querySelector('[data-member-id="ma"] .portal-overview-row-meta')?.textContent).toBe('Working')
    expect(container.querySelector('[data-member-id="mini"] .portal-overview-row-meta')?.getAttribute('data-status-tone')).toBe('offline')
    expect(container.querySelector('[data-member-id="mini"] .portal-overview-row-meta')?.textContent).toBe('Offline')

    // Once MA finishes, offline peer surfaces in the hero status line.
    publishGroupOverview(
      makeGroup({
        driver: { peer_routes: [{ member_id: 'mini', status: 'unavailable' }], pending_actions: [] },
        room: { members: [ma, mini], name: 'Build crew', revision: 1, room_id: 'group-room-1' },
        statuses: new Map(),
        working: false
      })
    )
    rerender(paneTree())

    expect(container.querySelector('.portal-overview-status-dot')?.getAttribute('data-status')).toBe('offline')
    expect(container.querySelector('.portal-overview-status-word')?.textContent).toBe('Mini offline')
  })

  it('shows Needs you approvals and Items (attachments, artifacts, links) from the group chat', () => {
    const approvalAction = {
      approval: { choices: ['once', 'deny'], command: 'deploy --prod', description: 'Deploy production release' },
      execution_generation: 1,
      kind: 'approval',
      member_id: 'ma',
      task_id: 'task-42'
    }

    upsertArtifact('group-room-1', { kind: 'html', language: 'html', title: 'Release report' }, '<h1>OK</h1>')

    const group = makeGroup({
      driver: { pending_actions: [approvalAction] },
      events: [
        {
          event_id: 'evt-1',
          kind: 'message.member',
          payload: {
            attachments: [{ attachment_id: 'att-1', kind: 'file', mime: 'application/pdf', name: 'checklist.pdf' }],
            text: 'Review https://nousresearch.com/release before shipping.'
          },
          seq: 1
        }
      ]
    })
    publishGroupOverview(group)

    const { container } = renderPane()

    const needs = container.querySelector<HTMLElement>('[data-section="needs"]')!
    expect(within(needs).getByText('Deploy production release')).toBeTruthy()
    fireEvent.click(within(needs).getByRole('button', { name: 'Review' }))
    expect(group.onReviewAction).toHaveBeenCalledWith(approvalAction)

    const items = container.querySelector<HTMLElement>('[data-section="items"]')!
    expect(items.querySelector('.portal-overview-count')?.textContent).toBe('3')
    expect(within(items).getByRole('button', { name: /Release report/ })).toBeTruthy()
    expect(within(items).getByRole('button', { name: /checklist\.pdf/ })).toBeTruthy()
    expect(within(items).getByRole('button', { name: /nousresearch\.com\/release/ })).toBeTruthy()

    fireEvent.click(within(items).getByRole('button', { name: /Files/ }))
    expect(within(items).getByRole('button', { name: /checklist\.pdf/ })).toBeTruthy()
    expect(within(items).queryByRole('button', { name: /Release report/ })).toBeNull()
  })

  it('switches cleanly between group Overview and single-agent Overview when main-pane focus changes', async () => {
    setSessions([row('solo', 'Solo chat')])
    setSelectedStoredSessionId('solo')
    const group = makeGroup()
    publishGroupOverview(group)

    // Single-agent chat focused -> single-agent Overview.
    $lastApprovalContentPane.set('workspace')
    const { container, rerender } = renderPane()
    await waitFor(() => expect(container.querySelector('[data-overview-kind="group"]')).toBeNull())
    expect(container.querySelector('[data-section="routines"]')).not.toBeNull()

    // Group chat main tab focused -> group Overview.
    $lastApprovalContentPane.set(group.paneId!)
    rerender(paneTree())
    expect(container.querySelector('[data-overview-kind="group"]')).not.toBeNull()
    expect(container.querySelector('.portal-overview-name')?.textContent).toBe('Launch crew')
  })

  it('keeps the active group in Overview when focusing a right-panel plugin tab like Bot Screen', () => {
    const groupA = makeGroup()
    publishGroupOverview(groupA)
    const screenPane = 'plugin-workspace:hermes-bots:screen:ops'
    registerToolPanelPane(screenPane)

    $layoutTree.set(
      split('row', [
        group([groupA.paneId!], { active: groupA.paneId!, id: 'grp-main' }),
        group([OVERVIEW_PANE_ID, screenPane], { active: OVERVIEW_PANE_ID, id: 'grp-right' })
      ])
    )
    noteActiveTreeGroup('grp-main')
    expect($lastApprovalContentPane.get()).toBe(groupA.paneId)

    // Clicking Bot Screen in the right tool panel must not overwrite the main content pane.
    noteActiveTreeGroup('grp-right')
    $layoutTree.set(
      split('row', [
        group([groupA.paneId!], { active: groupA.paneId!, id: 'grp-main' }),
        group([OVERVIEW_PANE_ID, screenPane], { active: screenPane, id: 'grp-right' })
      ])
    )
    expect($lastApprovalContentPane.get()).toBe(groupA.paneId)

    const { container } = renderPane()
    expect(container.querySelector('[data-overview-kind="group"]')).not.toBeNull()
    expect(container.querySelector('.portal-overview-name')?.textContent).toBe('Launch crew')
  })

  it('tracks activeOverviewKey per group and switches Overview target in a split view instead of closing it', () => {
    const groupA = makeGroup({
      key: 'canonical:local:default:room-a',
      paneId: 'plugin-workspace:hermes-bots:group:room-a',
      room: { members: [makeMember('ma', 'MA'), makeMember('ada', 'Ada')], name: 'Room A', revision: 1, room_id: 'room-a' }
    })
    const groupB = makeGroup({
      key: 'canonical:local:default:room-b',
      paneId: 'plugin-workspace:hermes-bots:group:room-b',
      room: { members: [makeMember('ma', 'MA'), makeMember('ada', 'Ada')], name: 'Room B', revision: 1, room_id: 'room-b' }
    })
    publishGroupOverview(groupA)
    publishGroupOverview(groupB)

    $layoutTree.set(
      split('row', [
        group(['workspace', groupA.paneId!], { active: groupA.paneId!, id: 'grp-a' }),
        group([groupB.paneId!], { active: groupB.paneId!, id: 'grp-b' }),
        group([OVERVIEW_PANE_ID], { active: OVERVIEW_PANE_ID, id: 'grp-right' })
      ])
    )
    openOverviewPane()
    setTreePaneHidden(OVERVIEW_PANE_ID, false)
    noteActiveTreeGroup('grp-b')

    expect($activeOverviewKey.get()).toBe(groupB.key)

    // Clicking Group A's header title while Overview shows Group B switches Overview to Group A without closing it.
    toggleOverviewPane(groupA.paneId!)
    expect($activeOverviewKey.get()).toBe(groupA.key)

    const { container } = renderPane()
    expect(container.querySelector('.portal-overview-name')?.textContent).toBe('Room A')

    // Clicking Group A's header title again while Overview is already open for Group A closes Overview.
    toggleOverviewPane(groupA.paneId!)
    expect($activeOverviewKey.get()).toBeNull()
  })

  it('renders plain non-clickable Purpose heading when context is null (onOpenSettings undefined)', () => {
    publishGroupOverview(makeGroup({ context: null, onOpenSettings: undefined }))

    const { container } = renderPane()
    const purpose = container.querySelector<HTMLElement>('[data-section="purpose"]')!

    expect(within(purpose).queryByRole('button', { name: /Purpose/ })).toBeNull()
    expect(within(purpose).getByText('Purpose')).toBeTruthy()
  })

  it('keeps OverviewPane mounted and preserves its item filter when TreeSplit collapses, while pausing spinners', async () => {
    setSessions([row('multi-split', 'Research notes')])
    setSelectedStoredSessionId('multi-split')
    api.getSessionMessages.mockResolvedValue({
      messages: [{ content: 'Check https://nousresearch.com/docs for details.', role: 'assistant' }],
      session_id: 'multi-split'
    })
    upsertArtifact('multi-split', { kind: 'code', language: 'ts', title: 'Helper.ts' }, 'export const x = 1')

    const origAnimate = window.HTMLElement.prototype.animate
    const cancelled: ReturnType<typeof vi.fn>[] = []
    window.HTMLElement.prototype.animate = vi.fn(() => {
      const cancel = vi.fn()
      cancelled.push(cancel)

      return { cancel, pause: vi.fn(), play: vi.fn(), startTime: null } as unknown as Animation
    })

    const unregs = [
      registry.register({
        area: 'panes',
        data: { placement: 'main', uncloseable: true },
        id: 'workspace',
        render: () => <div data-testid="ws" />,
        title: 'workspace'
      }),
      registry.register({
        area: 'panes',
        data: { placement: 'right', width: '320px' },
        id: OVERVIEW_PANE_ID,
        render: () => (
          <>
            <OverviewPane />
            <PortalStatusGlyph state="working" />
            <GlyphSpinner ariaLabel="Split spinner" spinner="braille" />
          </>
        ),
        title: 'overview'
      })
    ]
    const tree = split(
      'row',
      [group(['workspace'], { id: 'grp-ws' }), group([OVERVIEW_PANE_ID], { id: 'grp-ov' })],
      [1, 1],
      'spl-ov-collapse'
    )
    $layoutTree.set(tree)
    openOverviewPane()
    setTreePaneHidden(OVERVIEW_PANE_ID, false)

    try {
      const { container, unmount } = render(
        <I18nProvider configClient={null}>
          <MemoryRouter>
            <TreeSplit node={tree} root rootRow />
          </MemoryRouter>
        </I18nProvider>
      )

      const items = await waitFor(() => {
        const section = container.querySelector<HTMLElement>('[data-section="items"]')
        expect(section?.querySelector('.portal-overview-count')?.textContent).toBe('2')

        return section!
      })

      fireEvent.click(within(items).getByRole('button', { name: /Library/i }))
      expect(within(items).getByRole('button', { name: /Helper\.ts/ })).toBeTruthy()
      expect(within(items).queryByRole('button', { name: /docs/ })).toBeNull()
      expect(container.querySelector('.portal-indicator-layer')?.getAttribute('data-animating')).toBe('true')
      expect(container.querySelector('.glyph-spinner__strip')?.getAttribute('data-animating')).toBe('true')

      // Route-collapse the overview split track (like opening Capabilities).
      act(() => {
        $routeCollapsedPanes.set(new Set([OVERVIEW_PANE_ID]))
      })
      // Overview stays mounted; both spinners pause and drop data-animating.
      expect(container.querySelector('[data-section="items"]')).not.toBeNull()
      expect(container.querySelector('.portal-indicator-layer')?.getAttribute('data-animating')).toBeNull()
      expect(container.querySelector('.glyph-spinner__strip')?.getAttribute('data-animating')).toBeNull()

      // Return from the route: Library filter is preserved and spinners resume.
      act(() => {
        $routeCollapsedPanes.set(new Set())
      })
      const itemsAfter = container.querySelector<HTMLElement>('[data-section="items"]')!
      expect(within(itemsAfter).getByRole('button', { name: /Library/i }).getAttribute('aria-pressed')).toBe('true')
      expect(within(itemsAfter).getByRole('button', { name: /Helper\.ts/ })).toBeTruthy()
      expect(within(itemsAfter).queryByRole('button', { name: /docs/ })).toBeNull()
      expect(container.querySelector('.portal-indicator-layer')?.getAttribute('data-animating')).toBe('true')
      expect(container.querySelector('.glyph-spinner__strip')?.getAttribute('data-animating')).toBe('true')
      expect(cancelled.some(fn => fn.mock.calls.length > 0)).toBe(true)
      unmount()
    } finally {
      $routeCollapsedPanes.set(new Set())
      act(() => {
        for (const unreg of unregs) {
          unreg()
        }
      })
      window.HTMLElement.prototype.animate = origAnimate
    }
  })
})
