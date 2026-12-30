import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'

import { getHermesConfigSchema, saveHermesConfigRecord } from '@/hermes'
import type * as Hermes from '@/hermes'
import { recordSettingsSaved } from '@/store/desktop-metrics'
import type * as DesktopMetrics from '@/store/desktop-metrics'

import { hermesConfigKey } from '../hooks/use-config-record'

import { useConfigFieldSave } from './use-config-field-save'

const OWNER = { connectionId: 'studio', profile: 'scout' }

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof Hermes>()),
  getHermesConfigRecord: vi.fn(async () => ({ approvals: { mode: 'smart' } })),
  getHermesConfigSchema: vi.fn(),
  saveHermesConfigRecord: vi.fn()
}))

vi.mock('@/store/desktop-metrics', async importOriginal => ({
  ...(await importOriginal<typeof DesktopMetrics>()),
  desktopMetricsEnabled: () => true,
  recordSettingsSaved: vi.fn()
}))

beforeEach(() => {
  vi.mocked(recordSettingsSaved).mockClear()
  vi.mocked(saveHermesConfigRecord).mockReset().mockResolvedValue({ ok: true })
  vi.mocked(getHermesConfigSchema)
    .mockReset()
    .mockResolvedValue({ fields: { 'approvals.mode': { type: 'string' } } } as never)
})

function mount() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  client.setQueryData(hermesConfigKey(OWNER), { approvals: { mode: 'smart' } })

  return renderHook(() => useConfigFieldSave(OWNER), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
  }).result
}

const pick = (value: string) => [{ key: 'approvals.mode', value }]

it('counts a saved quick choice as an edit of that agent, and a refused save as nothing', async () => {
  const hook = mount()

  vi.mocked(saveHermesConfigRecord).mockRejectedValueOnce(new Error('refused'))
  await act(async () => void (await expect(hook.current.saveFields(pick('off'))).rejects.toThrow('refused')))
  expect(getHermesConfigSchema).not.toHaveBeenCalled()

  await act(async () => void (await hook.current.saveFields(pick('manual'))))
  await waitFor(() =>
    expect(recordSettingsSaved).toHaveBeenCalledExactlyOnceWith(
      { approvals: { mode: 'manual' } },
      { 'approvals.mode': { type: 'string' } },
      'scout'
    )
  )
})

it('keeps a finished save finished when the schema cannot be read', async () => {
  vi.mocked(getHermesConfigSchema).mockRejectedValue(new Error('offline'))
  const hook = mount()

  await act(async () =>
    expect(await hook.current.saveFields(pick('manual'))).toEqual({ approvals: { mode: 'manual' } })
  )
  expect(recordSettingsSaved).not.toHaveBeenCalled()
})
