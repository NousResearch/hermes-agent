// @vitest-environment jsdom
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'dark' as const, setMode: () => undefined })
}))

import { useKeybinds } from '@/app/hooks/use-keybinds'
import { resetBinding, setBinding } from '@/store/keybinds'
import {
  $activeSessionId,
  $currentReasoningEffort,
  getCurrentModelSource,
  setCurrentModel,
  setCurrentModelSource,
  setCurrentProvider,
  setCurrentReasoningEffort,
  setDefaultReasoningEffort
} from '@/store/session'

const pressReasoningUp = () =>
  act(() => {
    window.dispatchEvent(
      new KeyboardEvent('keydown', { bubbles: true, cancelable: true, code: 'Period', altKey: true, key: '.' })
    )
  })

beforeEach(() => {
  setBinding('composer.reasoningUp', ['alt+.'])
  $activeSessionId.set(null)
  setCurrentModel('model-alpha')
  setCurrentProvider('custom')
  setDefaultReasoningEffort('medium')
  setCurrentReasoningEffort('medium')
})

afterEach(() => {
  cleanup()
  resetBinding('composer.reasoningUp')
  $activeSessionId.set(null)
  setCurrentModel('')
  setCurrentProvider('')
  setCurrentModelSource('')
  setDefaultReasoningEffort('')
  setCurrentReasoningEffort('')
  vi.restoreAllMocks()
})

function mountKeybinds(requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>) {
  return renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession: () => undefined,
        openNewSessionTab: () => undefined,
        requestGateway,
        startFreshSession: () => undefined,
        toggleCommandCenter: () => undefined,
        toggleSelectedPin: () => undefined
      }),
    { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
  )
}

it('stepping effort via shortcut keeps a Use default draft following the default', () => {
  setCurrentModelSource('default')
  const requestGateway = vi.fn(async () => ({}))
  const { unmount } = mountKeybinds(requestGateway as never)

  pressReasoningUp()

  expect($currentReasoningEffort.get()).toBe('high')
  expect(getCurrentModelSource()).toBe('default')
  expect(requestGateway).not.toHaveBeenCalled()
  unmount()
})

it('stepping effort via shortcut keeps an open Use default chat from marking manual pick', async () => {
  $activeSessionId.set('runtime-default')
  setCurrentModelSource('default')
  const requestGateway = vi.fn(async () => ({ ok: true, value: 'high' }))
  const { unmount } = mountKeybinds(requestGateway as never)

  pressReasoningUp()

  await waitFor(() =>
    expect(requestGateway).toHaveBeenCalledWith('config.set', {
      key: 'reasoning',
      session_id: 'runtime-default',
      value: 'high'
    })
  )
  expect($currentReasoningEffort.get()).toBe('high')
  expect(getCurrentModelSource()).toBe('default')
  unmount()
})

it('stepping effort via shortcut keeps a manually picked draft pinned', () => {
  setCurrentModelSource('manual')
  const requestGateway = vi.fn(async () => ({}))
  const { unmount } = mountKeybinds(requestGateway as never)

  pressReasoningUp()

  expect($currentReasoningEffort.get()).toBe('high')
  expect(getCurrentModelSource()).toBe('manual')
  unmount()
})
