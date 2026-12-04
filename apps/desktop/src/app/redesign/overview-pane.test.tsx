// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $routineSelection } from '@/app/routines/routines-store'
import type * as HermesApi from '@/hermes'
import type { CronJob } from '@/hermes'
import { $artifactRegistry, upsertArtifact } from '@/store/artifacts'
import { $clarifyRequests } from '@/store/clarify'
import { beginCronJobsRequest, commitCronJobsRequest, invalidateCronJobsRequests } from '@/store/cron'
import { $fleetRoster } from '@/store/fleet-roster'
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
import type { SessionInfo } from '@/types/hermes'

import { OverviewPane } from './overview-pane'

const api = vi.hoisted(() => ({
  getCronJobs: vi.fn(),
  getSessionMessages: vi.fn(),
  pauseCronJob: vi.fn(),
  resumeCronJob: vi.fn()
}))

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<typeof HermesApi>()), ...api }))

const row = (id: string, title: string) =>
  ({ id, title, profile: 'default', last_active: 50, message_count: 3, started_at: 1 }) as SessionInfo

const routine = (id: string, name: string, profile: string) =>
  ({ enabled: true, id, name, profile, schedule: { kind: 'interval', minutes: 60 } }) as CronJob

function renderPane() {
  return render(
    <MemoryRouter>
      <OverviewPane />
    </MemoryRouter>
  )
}

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn()
  $gatewayState.set('open')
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
  _resetItemIndexForTests()
  window.localStorage.clear()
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
})
