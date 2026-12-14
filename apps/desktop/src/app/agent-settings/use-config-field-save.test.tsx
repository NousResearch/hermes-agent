import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { createElement } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { getHermesConfigRecord, saveHermesConfigRecord } from '@/hermes'
import { queryClient } from '@/lib/query-client'
import type { HermesConfigRecord } from '@/types/hermes'

import { hermesConfigKey } from '../hooks/use-config-record'

import type { AgentRouteOwner } from './data'
import { useConfigFieldSave } from './use-config-field-save'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getHermesConfigRecord: vi.fn(),
  saveHermesConfigRecord: vi.fn()
}))

const owner: AgentRouteOwner = { connectionId: 'local', profile: 'worker' }

// What GET /api/config hands the page: every key, defaults filled in. The auxiliary slot is
// only a default here, so a CLI pin made after the page loaded is not in it (#95460).
const snapshot = (): HermesConfigRecord => ({
  auxiliary: { curator: { model: '', provider: 'auto' } },
  memory: { memory_enabled: true, user_profile_enabled: true }
})

const wrapper = ({ children }: { children: React.ReactNode }) =>
  createElement(QueryClientProvider, { client: queryClient }, children)

afterEach(() => {
  cleanup()
  queryClient.clear()
  vi.clearAllMocks()
})

async function renderLoaded() {
  vi.mocked(getHermesConfigRecord).mockResolvedValue(snapshot())
  const hook = renderHook(() => useConfigFieldSave(owner), { wrapper })
  await waitFor(() => expect(hook.result.current.config.data).toBeDefined())

  return hook
}

it('sends only the picked key, never the cached snapshot', async () => {
  vi.mocked(saveHermesConfigRecord).mockResolvedValue({ ok: true })
  const { result } = await renderLoaded()

  await act(() => result.current.saveFields([{ key: 'memory.memory_enabled', value: false }]))

  // PUT /api/config deep-merges onto disk: echoing the snapshot back would reset every key
  // another surface (CLI, another window, a phone) changed since the page loaded.
  expect(saveHermesConfigRecord).toHaveBeenCalledWith({ memory: { memory_enabled: false } }, owner)
  // The cache still repaints the whole record.
  expect(queryClient.getQueryData(hermesConfigKey(owner))).toEqual({
    auxiliary: { curator: { model: '', provider: 'auto' } },
    memory: { memory_enabled: false, user_profile_enabled: true }
  })
})

it('a failed save reverts only its own key, not a pick that saved meanwhile', async () => {
  let failMemorySave: (error: Error) => void = () => undefined

  vi.mocked(saveHermesConfigRecord)
    .mockImplementationOnce(
      () =>
        new Promise((_resolve, reject) => {
          failMemorySave = reject
        })
    )
    .mockResolvedValueOnce({ ok: true })

  const { result } = await renderLoaded()
  let memorySave: Promise<unknown> = Promise.resolve()

  await act(async () => {
    memorySave = result.current.saveFields([{ key: 'memory.memory_enabled', value: false }]).catch(() => undefined)
  })
  await waitFor(() => expect(saveHermesConfigRecord).toHaveBeenCalledTimes(1))
  await act(() => result.current.saveFields([{ key: 'memory.user_profile_enabled', value: false }]))

  await act(async () => {
    failMemorySave(new Error('gateway down'))
    await memorySave
  })

  // Memory goes back on; USER.md keeps the Off that the backend already saved.
  expect(queryClient.getQueryData(hermesConfigKey(owner))).toMatchObject({
    memory: { memory_enabled: true, user_profile_enabled: false }
  })
})
