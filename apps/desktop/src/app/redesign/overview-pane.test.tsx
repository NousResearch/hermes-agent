// @vitest-environment jsdom
import { host } from '@hermes/plugin-sdk'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { resetLastScreengrabs } from '@/app/chat/sidebar/portal/portal-agent-screen'
import { $routineSelection, $routineSheet, closeRoutineSheet } from '@/app/routines/routines-store'
import type * as HermesApi from '@/hermes'
import type { CronJob } from '@/hermes'
import { I18nProvider } from '@/i18n'
import { $lastRoster } from '@/plugins/hermes-bots/data'
import { botsText } from '@/plugins/hermes-bots/i18n'
import type * as ScreenConnection from '@/plugins/hermes-bots/screen-connection'
import { $artifactRegistry, upsertArtifact } from '@/store/artifacts'
import { $clarifyRequests } from '@/store/clarify'
import { beginCronJobsRequest, commitCronJobsRequest, invalidateCronJobsRequests } from '@/store/cron'
import { $fleetRoster } from '@/store/fleet-roster'
import { $interfaceMode, setInterfaceMode } from '@/store/interface-mode'
import { _resetItemIndexForTests } from '@/store/item-index'
import {
  clearApprovalRequest,
  clearSecretRequest,
  clearSudoRequest,
  setApprovalRequest
} from '@/store/prompts'
import {
  $gatewayState,
  setActiveSessionId,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import type { SessionInfo } from '@/types/hermes'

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
  $gatewayState.set('idle')
  $routineSelection.set(null)
  commitCronJobsRequest(beginCronJobsRequest('\u0000all'), [])
  invalidateCronJobsRequests()
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  setSessions([])
  $lastRoster.set([])
  $shellChoice.set(null)
  closeRoutineSheet()
  resetLastScreengrabs()
  _resetItemIndexForTests()
  window.localStorage.clear()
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
      expect(api.pauseCronJob).toHaveBeenCalledWith('brief', { connectionId: null, profile: 'default' })
    )
    await waitFor(() => expect(screen.queryByRole('switch', { name: 'Disable Morning brief' })).toBeNull())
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
