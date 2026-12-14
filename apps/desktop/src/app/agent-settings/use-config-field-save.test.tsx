import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { getHermesConfigRecord, getHermesConfigSchema, saveHermesConfigRecord } from '@/hermes'
import type * as Hermes from '@/hermes'
import { bindDesktopMetrics, captureDesktopMetricsGate, resetDesktopMetricsForTests } from '@/store/desktop-metrics'
import { immediateMetricsLocks, setMetricsGate } from '@/store/desktop-metrics-test-locks'
import type { HermesConfigRecord } from '@/types/hermes'

import { hermesConfigKey } from '../hooks/use-config-record'

import { useConfigFieldSave } from './use-config-field-save'

// The window, its statistics and their consent are on `scout`.
const SCOUT = { connectionId: 'studio', profile: 'scout' }
const SCHEMA = { fields: { 'approvals.mode': { type: 'string' } } } as never

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof Hermes>()),
  getHermesConfigRecord: vi.fn(),
  getHermesConfigSchema: vi.fn(),
  saveHermesConfigRecord: vi.fn()
}))

const request = vi.fn(async () => ({ ok: true }) as never)
const edits = () =>
  (request.mock.calls as unknown[][]).filter(([method]) => method === 'shared_metrics.desktop_dislike')

async function statisticsOn(owner: { connectionId: null | string; profile: string }) {
  $apiRequestScope.set(owner)
  bindDesktopMetrics(request)
  await setMetricsGate(captureDesktopMetricsGate, 'on')
}

beforeEach(async () => {
  immediateMetricsLocks()
  window.localStorage.clear()
  resetDesktopMetricsForTests()
  await statisticsOn(SCOUT)
  request.mockClear()
  vi.mocked(saveHermesConfigRecord).mockReset().mockResolvedValue({ ok: true })
  vi.mocked(getHermesConfigSchema).mockReset().mockResolvedValue(SCHEMA)
})

afterEach(() => {
  $apiRequestScope.set({ connectionId: null, profile: null })
  resetDesktopMetricsForTests()
  vi.unstubAllGlobals()
})

function mount(owner = SCOUT, loaded: HermesConfigRecord = { approvals: { mode: 'smart' } }) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  client.setQueryData(hermesConfigKey(owner), loaded)
  vi.mocked(getHermesConfigRecord).mockResolvedValue(loaded)

  return renderHook(() => useConfigFieldSave(owner), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
  }).result
}

const pick = (value: string) => [{ key: 'approvals.mode', value }]
const settle = () => act(async () => void (await new Promise(resolve => setTimeout(resolve, 20))))

it('counts a saved quick choice of the active agent, and a refused save as nothing', async () => {
  const hook = mount()

  vi.mocked(saveHermesConfigRecord).mockRejectedValueOnce(new Error('refused'))
  await act(async () => void (await expect(hook.current.saveFields(pick('off'))).rejects.toThrow('refused')))
  await settle()
  expect(edits()).toEqual([])

  await act(async () => void (await hook.current.saveFields(pick('manual'))))
  await waitFor(() => expect(edits()).toHaveLength(1))
  expect(edits()[0][1]).toMatchObject({ profile: 'scout', setting: 'approvals.mode' })
})

it.each([
  ['another agent on this machine', { connectionId: 'studio', profile: 'default' }],
  ['the same name on another machine', { connectionId: 'local', profile: 'scout' }]
])("saves %s without counting it under the active agent's consent", async (_, owner) => {
  const hook = mount(owner)

  await act(async () => void (await hook.current.saveFields(pick('manual'))))
  await settle()

  expect(saveHermesConfigRecord).toHaveBeenCalledExactlyOnceWith({ approvals: { mode: 'manual' } }, owner)
  expect(edits()).toEqual([])
})

it('counts nothing when the window moves to another agent before the edit goes out', async () => {
  const hook = mount()
  let answer = (_schema: never) => {}
  vi.mocked(getHermesConfigSchema).mockReturnValue(new Promise<never>(resolve => (answer = resolve)))

  await act(async () => void (await hook.current.saveFields(pick('manual'))))
  await statisticsOn({ connectionId: 'studio', profile: 'default' })
  answer(SCHEMA)
  await settle()

  expect(edits()).toEqual([])
})

it("counts this machine's agent whether its connection is unnamed or 'local'", async () => {
  await statisticsOn({ connectionId: null, profile: 'scout' })
  const hook = mount({ connectionId: 'local', profile: 'scout' })

  await act(async () => void (await hook.current.saveFields(pick('manual'))))
  await waitFor(() => expect(edits()).toHaveLength(1))
})

it('keeps a finished save finished when the schema cannot be read', async () => {
  vi.mocked(getHermesConfigSchema).mockRejectedValue(new Error('offline'))
  const hook = mount()

  await act(async () =>
    expect(await hook.current.saveFields(pick('manual'))).toEqual({ approvals: { mode: 'manual' } })
  )
  await settle()
  expect(edits()).toEqual([])
})

// What GET /api/config hands the page: every key, defaults filled in. The auxiliary slot is only a
// default here, so a model picked in the CLI after the page loaded is not in it (#95460).
const LOADED = {
  auxiliary: { curator: { model: '', provider: 'auto' } },
  memory: { memory_enabled: true, user_profile_enabled: true }
}

it('sends only the picked key, never the cached snapshot', async () => {
  const hook = mount(SCOUT, LOADED)

  await act(async () => void (await hook.current.saveFields([{ key: 'memory.memory_enabled', value: false }])))

  // PUT /api/config deep-merges onto disk: the whole snapshot would reset every key that the CLI,
  // another window or a phone changed since the page loaded.
  expect(saveHermesConfigRecord).toHaveBeenCalledExactlyOnceWith({ memory: { memory_enabled: false } }, SCOUT)
  // The page still shows the whole record.
  const shown = { ...LOADED, memory: { memory_enabled: false, user_profile_enabled: true } }
  await waitFor(() => expect(hook.current.config.data).toEqual(shown))
})

it('a failed save reverts only its own key, not a pick that saved meanwhile', async () => {
  const hook = mount(SCOUT, LOADED)
  let fail = (_error: Error) => {}
  vi.mocked(saveHermesConfigRecord).mockReturnValueOnce(new Promise((_resolve, reject) => (fail = reject)))

  const memory = hook.current.saveFields([{ key: 'memory.memory_enabled', value: false }])
  await waitFor(() => expect(saveHermesConfigRecord).toHaveBeenCalledOnce())
  await act(async () => void (await hook.current.saveFields([{ key: 'memory.user_profile_enabled', value: false }])))

  fail(new Error('gateway down'))
  await act(async () => void (await expect(memory).rejects.toThrow('gateway down')))

  // Memory goes back on; USER.md keeps the Off that the backend already saved.
  const shown = { ...LOADED, memory: { memory_enabled: true, user_profile_enabled: false } }
  await waitFor(() => expect(hook.current.config.data).toEqual(shown))
})
