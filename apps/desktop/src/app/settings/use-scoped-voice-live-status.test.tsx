// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const fetchVoiceLiveStatus = vi.fn(async (..._args: unknown[]) => null)

vi.mock('@/lib/voice-live', () => ({ fetchVoiceLiveStatus: (...args: unknown[]) => fetchVoiceLiveStatus(...args) }))
vi.mock('@/store/connections', async () => {
  const { atom } = await import('nanostores')

  return { $activeConnectionId: atom<null | string>('conn-a') }
})
vi.mock('@/store/voice-live', async () => {
  const { atom } = await import('nanostores')

  return {
    $voiceLiveCredentialEpochs: atom<Record<string, number>>({}),
    voiceLiveOwnerKey: (owner: { connectionId?: null | string; profile?: null | string }) =>
      `${owner.connectionId ?? ''}/${owner.profile ?? ''}`
  }
})

import { $voiceLiveCredentialEpochs } from '@/store/voice-live'

import { useScopedVoiceLiveStatus } from './use-scoped-voice-live-status'

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('useScopedVoiceLiveStatus', () => {
  it('stays inert instead of throwing when no QueryClientProvider is mounted', () => {
    const { result } = renderHook(() => useScopedVoiceLiveStatus('ops'))

    expect(result.current).toEqual({ owner: { connectionId: 'conn-a', profile: 'ops' }, pending: false, status: null })
    expect(fetchVoiceLiveStatus).not.toHaveBeenCalled()
  })

  it('reads the status of the edited owner under a provider', async () => {
    const client = new QueryClient()
    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )

    renderHook(() => useScopedVoiceLiveStatus('ops'), { wrapper })

    await waitFor(() => expect(fetchVoiceLiveStatus).toHaveBeenCalledWith({ connectionId: 'conn-a', profile: 'ops' }, { fresh: false }))
  })

  it('re-reads fresh after a write instead of rejoining a pre-write GET', async () => {
    const client = new QueryClient()
    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )

    renderHook(() => useScopedVoiceLiveStatus('ops'), { wrapper })
    await waitFor(() => expect(fetchVoiceLiveStatus).toHaveBeenCalledTimes(1))
    expect(fetchVoiceLiveStatus.mock.calls[0][1]).toEqual({ fresh: false })

    act(() => $voiceLiveCredentialEpochs.set({ 'conn-a/ops': 1 }))

    await waitFor(() => expect(fetchVoiceLiveStatus).toHaveBeenCalledTimes(2))
    expect(fetchVoiceLiveStatus.mock.calls[1][1]).toEqual({ fresh: true })
  })
})
