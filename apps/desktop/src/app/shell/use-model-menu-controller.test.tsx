import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { expect, it, vi } from 'vitest'

import { clearReconciledPickRoute, modelPickKey, noteReconciledPickRoute } from '@/app/session/hooks/model-pick-ledger'
import type { HermesGateway } from '@/hermes'
import { $daybreakByProfile, daybreakKey } from '@/store/daybreak'
import { getModelPreset, setModelPreset } from '@/store/model-presets'
import { $notifications } from '@/store/notifications'
import { $activeSessionId, $currentModel, $currentProvider } from '@/store/session'

import { useModelMenuController } from './use-model-menu-controller'

it('a level picked while a reply streams applies from the next message instead of failing (MP-24)', async () => {
  $activeSessionId.set('runtime-1')
  $currentModel.set('gemini-3.1-pro')
  $currentProvider.set('google')
  $notifications.set([])

  const requestGateway = vi.fn(async (method: string) =>
    method === 'config.set'
      ? { ok: true, operation: 'reasoning', status: 'deferred', value: 'high' }
      : { providers: [] }
  )

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

  const { result } = renderHook(
    () => useModelMenuController({ onSelectModel: vi.fn(), requestGateway: requestGateway as never }),
    { wrapper }
  )

  result.current.controller.setOptions(
    { effort: 'high' },
    { isActive: true, model: 'gemini-3.1-pro', provider: 'google' }
  )

  await waitFor(() =>
    expect($notifications.get()).toContainEqual(
      expect.objectContaining({ kind: 'info', message: 'high applies from your next message' })
    )
  )
  expect($notifications.get().some(n => n.kind === 'error')).toBe(false)
})

it.each([false, true])('applies family options to a large-context pick (reconciled: %s)', async reconciled => {
  const sessionId = 'large-context'
  const row = { isActive: true, model: 'gpt-6-sol', provider: 'openai-codex' }
  const pick = { model: `${row.model}-900k`, provider: row.provider }
  const live = reconciled ? { model: 'resolved-model', provider: 'resolved-provider' } : pick
  const key = modelPickKey(sessionId, undefined, 'default')

  $activeSessionId.set(sessionId)
  $currentModel.set(live.model)
  $currentProvider.set(live.provider)
  if (reconciled) {
    noteReconciledPickRoute(key, 1, pick, live)
  }

  const requestGateway = vi.fn(async () => ({ providers: [] }))
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const { result, unmount } = renderHook(
    () => useModelMenuController({ onSelectModel: vi.fn(), requestGateway: requestGateway as never }),
    { wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider> }
  )

  try {
    act(() => {
      result.current.controller.setOptions({ fast: true }, row)
      result.current.controller.setOptions({ effort: 'high' }, row)
    })

    await waitFor(() => {
      expect(requestGateway).toHaveBeenCalledWith('config.set', { key: 'fast', session_id: sessionId, value: 'fast' })
      expect(requestGateway).toHaveBeenCalledWith('config.set', {
        key: 'reasoning',
        session_id: sessionId,
        value: 'high'
      })
    })
    expect($currentModel.get()).toBe(live.model)
    expect($currentProvider.get()).toBe(live.provider)
  } finally {
    unmount()
    clearReconciledPickRoute(key)
    client.clear()
  }
})

// #173965: the `-fast` id carries the speed, so the chat's own tier goes back to normal without forgetting Fast.
it('picking a remembered `-fast` sibling keeps the choice for the next pick', async () => {
  const row = { model: 'deepseek-v4.1-flash', provider: 'opencode-go' }
  $activeSessionId.set('fast-sibling')
  $currentModel.set(`${row.model}-fast`)
  $currentProvider.set(row.provider)
  setModelPreset(row.provider, row.model, { fast: true })

  const requestGateway = vi.fn(async () => ({ providers: [] }))
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const { result } = renderHook(
    () => useModelMenuController({ onSelectModel: vi.fn(), requestGateway: requestGateway as never }),
    { wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider> }
  )

  act(() =>
    result.current.controller.applyPreset({ effort: 'high', fast: false, serviceTier: 'normal' }, row, undefined, {
      inheritEffort: false,
      inheritSpeed: false,
      speedInModelId: true
    })
  )

  await waitFor(() =>
    expect(requestGateway).toHaveBeenCalledWith('config.set', {
      key: 'fast',
      session_id: 'fast-sibling',
      value: 'normal'
    })
  )
  expect(getModelPreset(row.provider, row.model)).toMatchObject({ effort: 'high', fast: true })
})

it('a queued Daybreak flip goes to the connection that was clicked, not the one focused later', async () => {
  $daybreakByProfile.set({})

  let releaseFirst!: (value: unknown) => void

  const firstReply = new Promise(resolve => {
    releaseFirst = resolve
  })

  const local = {
    request: vi.fn((method: string, params?: Record<string, unknown>) =>
      method === 'config.set' && params?.value === true ? firstReply : Promise.resolve({ value: params?.value })
    )
  }

  const remote = {
    request: vi.fn(async (_method: string, params?: Record<string, unknown>) => ({ value: params?.value }))
  }

  // The primary menu's shared requester follows focus: it reaches whichever connection is focused when called.
  const focusedRequest = vi.fn(async () => ({ providers: [] }))
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

  const { rerender, result } = renderHook(
    ({ gateway, connection }: { connection: string; gateway: typeof local }) =>
      useModelMenuController({
        gateway: gateway as unknown as HermesGateway,
        onSelectModel: vi.fn(),
        ownerConnectionId: connection,
        profile: 'default',
        requestGateway: focusedRequest as never
      }),
    { initialProps: { connection: 'local', gateway: local }, wrapper }
  )

  result.current.controller.daybreak?.set(true)
  result.current.controller.daybreak?.set(false) // queued behind the first write
  rerender({ connection: 'remote', gateway: remote }) // focus moves to another connection's `default`

  releaseFirst({ value: true })
  await waitFor(() => expect(local.request).toHaveBeenCalledTimes(2))

  expect(local.request).toHaveBeenLastCalledWith('config.set', { key: 'daybreak', profile: 'default', value: false })
  expect(remote.request).not.toHaveBeenCalledWith('config.set', expect.anything())
  expect(focusedRequest).not.toHaveBeenCalledWith('config.set', expect.anything())
  await waitFor(() => expect($daybreakByProfile.get()[daybreakKey('default', 'local')]).toBe(false))
})
