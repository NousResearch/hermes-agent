import { cleanup, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/hermes'
import { clearVoiceClientConfigCache } from '@/lib/voice-client-direct'
import { $readAloudOwners, setReadAloudFor } from '@/store/read-aloud'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { useAutoSpeakReplies } from './use-auto-speak-replies'

vi.mock('@/store/ambient', () => ({ ownsAmbientCue: async () => true }))
vi.mock('@/store/notifications', () => ({ notifyError: vi.fn() }))

type Reply = null | { id: string; pending: boolean; text: string }

// Two agents side by side (two windows, or two tiles in one): each composer follows ITS
// agent's "Read replies aloud" switch, so one can be silent while the other speaks.
describe('useAutoSpeakReplies — per-agent switch', () => {
  afterEach(() => {
    cleanup()
    $autoSpeakReplies.set(false)
    $readAloudOwners.set({})
    window.localStorage.clear()
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    clearVoiceClientConfigCache()
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('speaks only the agent whose switch is on, even with the machine default on', async () => {
    const api = vi.fn(async ({ path }: { path: string }) =>
      path.startsWith('/api/audio/voice-config') ? { ok: false } : { audio: '' }
    )

    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })
    $autoSpeakReplies.set(true)

    const quiet = { connectionId: 'local', profile: 'research' }
    const talker = { connectionId: 'remote-gateway', profile: 'default' }
    setReadAloudFor(quiet, false)

    function mount(owner: { connectionId: string; profile: string }, target: `tile:${string}`) {
      const $messages = atom<never[]>([])
      const state: { reply: Reply } = { reply: null }

      const wrapper = ({ children }: { children: ReactNode }) => (
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, $messages, ...owner, target }}>
          {children}
        </ComposerScopeProvider>
      )

      renderHook(
        () =>
          useAutoSpeakReplies({
            conversationActive: false,
            failureLabel: 'failed',
            markSpoken: () => {
              state.reply = null
            },
            pendingReply: () => state.reply,
            sessionId: `${owner.profile}-session`
          }),
        { wrapper }
      )

      return (text: string) => {
        state.reply = { id: `${owner.profile}-m1`, pending: false, text }
        $messages.set([])
      }
    }

    const replyQuiet = mount(quiet, 'tile:quiet')
    const replyTalker = mount(talker, 'tile:talker')

    const audioOwners = (path?: string) =>
      api.mock.calls
        .map(([request]) => request as { connectionId?: string; path: string; profile?: string })
        .filter(request => request.path.startsWith('/api/audio/') && (!path || request.path === path))
        .map(request => `${request.connectionId}::${request.profile}`)

    // The silent agent's reply lands first and alone: it must not even start speaking
    // (fetching a voice is the first step of a spoken reply).
    replyQuiet('I should stay text.')
    replyTalker('I should be spoken.')

    await vi.waitFor(() => expect(audioOwners('/api/audio/speak')).toContain('remote-gateway::default'))
    expect(audioOwners()).not.toContain('local::research')
  })
})
