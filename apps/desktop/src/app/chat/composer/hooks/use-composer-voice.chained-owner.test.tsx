// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { I18nProvider } from '@/i18n'
import { resetTtsLeasesForTests } from '@/lib/tts-lease'
import { $voiceLiveStatus } from '@/store/voice-live'
import { $voiceLiveOwnerStatuses, voiceLiveOwnerKey } from '@/store/voice-live-owners'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { useComposerVoice } from './use-composer-voice'

const active = vi.hoisted(() => ({ connectionId: 'conn-a', profile: 'alpha' }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activeGatewayConnectionId: () => active.connectionId,
  activeGatewayProfileKey: () => active.profile
}))
vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  notify: vi.fn(),
  notifyError: vi.fn()
}))
vi.mock('@/lib/voice-live', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  fetchVoiceLiveStatus: () => new Promise(() => undefined)
}))
vi.mock('./use-voice-recorder', () => ({
  useVoiceRecorder: () => ({
    cancel: vi.fn(),
    dictate: vi.fn(),
    finishDictation: () => Promise.resolve(),
    hasDictation: () => false,
    voiceActivityState: { status: 'idle' },
    voiceStatus: 'idle'
  })
}))

afterEach(() => {
  cleanup()
  resetTtsLeasesForTests()
  $voiceLiveOwnerStatuses.set({})
  $voiceLiveStatus.set(null)
  $apiRequestScope.set({ connectionId: null, profile: null })
})

it("keeps a chained call's warm-up, startup and TTS lease on the agent the call is pinned to", async () => {
  const A = { connectionId: 'conn-a', profile: 'alpha' }
  const B = { connectionId: 'conn-b', profile: 'bot' }
  const chained = { mode: 'chained', selected: 'chained' } as never
  const api = vi.fn(async (_request: { body?: { active?: boolean }; path: string; profile?: string }) => ({ ok: false }))
  window.hermesDesktop = { ...window.hermesDesktop, api } as never
  $apiRequestScope.set({ ...A })
  $voiceLiveStatus.set(chained)
  $voiceLiveOwnerStatuses.set({ [voiceLiveOwnerKey(B)!]: chained })
  let owner: { connectionId?: string; profile?: string } = B
  const pane = renderHook(
    () =>
      useComposerVoice({
        busy: false,
        clearDraft: vi.fn(),
        disabled: false,
        focusInput: vi.fn(),
        insertText: vi.fn(),
        onSubmit: vi.fn(),
        onTranscribeAudio: vi.fn(async () => ''),
        sessionId: 'session-b',
        sessionKey: 'session-b',
        target: 'tile:test'
      } as never),
    {
      wrapper: ({ children }: { children: ReactNode }) => (
        <I18nProvider configClient={null} initialLocale="en">
          <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, ...owner }}>{children}</ComposerScopeProvider>
        </I18nProvider>
      )
    }
  )

  // A Bot chat's call warms (and releases) Bot's speech engine, never the active route's (alpha).
  await act(async () => pane.result.current.startConversation())
  await act(async () => pane.result.current.endConversation())
  const leases = api.mock.calls.map(([request]) => request).filter(request => request.path.includes('tts-lease'))
  expect(leases.map(request => [request.profile, request.body?.active])).toEqual([
    ['bot', true],
    ['bot', false]
  ])

  // The composer leaves Bot in the same tick its next call starts: that call ends before any of
  // it (config read, acknowledgement warm-up) reaches the agent the composer shows now.
  api.mockClear()
  await act(async () => {
    pane.result.current.startConversation()
    owner = { ...A }
    pane.rerender()
  })
  expect(pane.result.current.voiceConversationActive).toBe(false)
  expect(api.mock.calls.filter(([request]) => request.profile === 'alpha' && !request.path.includes('tts-lease'))).toEqual([])
})
