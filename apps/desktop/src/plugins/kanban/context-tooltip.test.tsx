import { type PluginRestOptions, queryClient } from '@hermes/plugin-sdk'
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { registerPluginLocales } from '@/i18n/plugin-i18n'

const routed = vi.hoisted(() => ({ id: 'owner' as null | string }))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activeGatewayConnectionId: () => routed.id
}))
vi.mock('@/hermes', () => ({ setApiRequestProfile: vi.fn() }))

const { setConnection } = await import('@/store/session')
const { $boardSlug, bindApi, fetchTaskContext, taskContextKey } = await import('./api')
const { Card } = await import('./board')
const { KANBAN_LOCALES } = await import('./i18n')

let disposeApi: () => void
let disposeLocales: () => void
const reading = {
  available: true,
  context_used: 41_818,
  context_max: 200_000,
  context_source: 'local_estimate',
  context_estimated: true,
  reported_at: 123
}
const rest = vi.fn(async (path: string, _options?: PluginRestOptions): Promise<unknown> => {
  if (path.startsWith('/orchestration')) return { default_assignee: '' }
  if (path.startsWith('/tasks/worker/context')) return reading
  return {}
})

beforeEach(() => {
  routed.id = 'owner'
  setConnection({ connectionId: 'owner', mode: 'remote' } as never)
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
  disposeApi = bindApi(
    async <T,>(path: string, options?: PluginRestOptions) => (await rest(path, options)) as T,
    { get: (_key, fallback) => fallback, set: vi.fn(), remove: vi.fn() },
    () => vi.fn()
  )
  $boardSlug.set('ambient')
})

afterEach(() => {
  cleanup()
  disposeApi()
  disposeLocales()
  queryClient.clear()
  setConnection(null)
  routed.id = null
  vi.clearAllMocks()
})

const cardView = (runId: number, boardSlug = 'ops') => (
  <QueryClientProvider client={queryClient}>
    <Card
      boardSlug={boardSlug}
      columns={['running']}
      onDelete={vi.fn()}
      onMove={vi.fn()}
      onOpen={vi.fn()}
      onToggleSelect={vi.fn()}
      selected={false}
      task={{ id: 'worker', title: 'Worker task', status: 'running', current_run_id: runId, worker_pid: 12345 }}
      tenants={[]}
    />
  </QueryClientProvider>
)

it('fetches only on tooltip open, pins the actual board and run instead of ambient selection', async () => {
  render(cardView(17))
  expect(rest.mock.calls.some(([path]) => path.includes('/context'))).toBe(false)
  const card = screen.getByText('Worker task').closest('[draggable="true"]')!
  fireEvent.pointerMove(card, { pointerType: 'mouse' })
  await waitFor(() =>
    expect(rest).toHaveBeenCalledWith('/tasks/worker/context?run_id=17&worker_pid=12345&board=ops', undefined)
  )
  await waitFor(() =>
    expect(queryClient.getQueryData(taskContextKey('owner', 'ops', 'worker', 17, 12345))).toMatchObject(reading)
  )
  await waitFor(() =>
    expect(screen.getByRole('tooltip', { hidden: true }).textContent).toContain('Last reported context')
  )
  expect(screen.getByRole('tooltip', { hidden: true }).textContent).toContain('(estimated)')
  fireEvent.pointerLeave(card)
})

it('an outgoing scope cannot read the incoming gateway; retries use a fresh run key', async () => {
  const view = render(cardView(17))
  fireEvent.pointerMove(screen.getByText('Worker task').closest('[draggable="true"]')!, { pointerType: 'mouse' })
  await waitFor(() =>
    expect(rest).toHaveBeenCalledWith('/tasks/worker/context?run_id=17&worker_pid=12345&board=ops', undefined)
  )
  act(() => {
    routed.id = 'other'
  })
  const before = rest.mock.calls.length
  await expect(fetchTaskContext('owner', 'ops', 'worker', 17, 12345)).resolves.toEqual({ available: false })
  expect(rest.mock.calls.length).toBe(before)
  act(() => setConnection({ connectionId: 'other', mode: 'remote' } as never))
  view.rerender(cardView(18, 'lab'))
  await waitFor(() =>
    expect(rest).toHaveBeenCalledWith('/tasks/worker/context?run_id=18&worker_pid=12345&board=lab', undefined)
  )
  await waitFor(() =>
    expect(queryClient.getQueryData(taskContextKey('other', 'lab', 'worker', 18, 12345))).toMatchObject(reading)
  )
})
