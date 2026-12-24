// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeSessionId, $yoloActive, setYoloActive } from '@/store/session'

import { useSlashCommand } from './slash'
import type { GatewayRequest } from './utils'

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
  setYoloActive(false)
})

it('/yolo twice in a side chat turns that chat on, then off, and leaves the front chat alone', async () => {
  $activeSessionId.set('runtime-front')
  setYoloActive(false)

  // The gateway's `config.set yolo` contract: an explicit value is written, an absent one flips the flag.
  const flags: Record<string, boolean> = {}

  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method !== 'config.set') {
      return {}
    }

    const sid = String(params?.session_id)
    flags[sid] = params?.value === undefined ? !flags[sid] : params.value === '1'

    return { value: flags[sid] ? '1' : '0' }
  }) as unknown as GatewayRequest

  const appendSessionTextMessage = vi.fn()

  const { result } = renderHook(() =>
    useSlashCommand({
      activeSessionIdRef: { current: 'runtime-side' },
      selectedStoredSessionIdRef: { current: 'stored-side' },
      busyRef: { current: false },
      copy: en.desktop,
      createBackendSessionForSend: async () => null,
      getRoutedStoredSessionId: () => 'stored-side',
      getRuntimeIdForStoredSession: () => 'runtime-side',
      requestGateway,
      resumeStoredSession: vi.fn(),
      updateSessionState: vi.fn((_sid, updater) => updater(createClientSessionState())),
      submitPromptText: vi.fn(async () => true),
      appendSessionTextMessage,
      branchCurrentSession: async () => true,
      handleSkinCommand: () => '',
      handoffSession: async () => ({ ok: true }),
      openMemoryGraph: vi.fn(),
      refreshSessions: async () => undefined,
      startFreshSessionDraft: vi.fn()
    })
  )

  await act(async () => result.current('/yolo'))
  await act(async () => result.current('/yolo'))

  expect(appendSessionTextMessage.mock.calls.map(call => call[2])).toEqual([
    en.desktop.yoloSystem(true),
    en.desktop.yoloSystem(false)
  ])
  expect(flags).toEqual({ 'runtime-side': false })
  expect($yoloActive.get()).toBe(false)
})
