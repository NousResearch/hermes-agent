import { act, cleanup, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'
import type * as VoicePlayback from '@/lib/voice-playback'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { useAutoSpeakReplies } from './use-auto-speak-replies'

const playback = vi.hoisted(() => ({ calls: [] as { text: string; connectionId?: null | string; profile?: null | string }[] }))

vi.mock('@/lib/voice-playback', async importOriginal => ({
  ...(await importOriginal<typeof VoicePlayback>()),
  playSpeechText: vi.fn(async (text: string, options: { connectionId?: null | string; onStart?: () => void; profile?: null | string }) => {
    playback.calls.push({ text, connectionId: options.connectionId, profile: options.profile })
    options.onStart?.()

    return true
  }),
  prefetchSpeechSpan: vi.fn()
}))

vi.mock('@/store/notifications', () => ({ notifyError: vi.fn() }))

// A Bot chat is owned by (its connection, its profile). The read-aloud path must hand that owner
// from the hook's composer scope, through the delivery core and sink, to playback, or the Bot
// speaks with the active profile's voice on the active gateway. Playback carrying an owner to the
// REST audio calls is covered by voice-playback.routing.test.ts.
describe('useAutoSpeakReplies: owner-routed synthesis', () => {
  afterEach(() => {
    cleanup()
    $autoSpeakReplies.set(false)
    playback.calls.length = 0
  })

  it("plays a Bot reply with the scope's owner (connection, profile)", async () => {
    $autoSpeakReplies.set(true)

    const $messages = atom<ChatMessage[]>([])

    const wrapper = ({ children }: { children: ReactNode }) => (
      <ComposerScopeProvider
        value={{ ...MAIN_COMPOSER_SCOPE, $messages, connectionId: 'gw-bots', profile: 'bot-adam', target: 'tile:bot' }}
      >
        {children}
      </ComposerScopeProvider>
    )

    renderHook(() => useAutoSpeakReplies({ conversationActive: false, sessionId: 'bot-session' }), { wrapper })

    // The reply arrives while the chat is open, as a live turn does.
    await act(async () => {
      $messages.set([
        { id: 'u1', role: 'user', rowId: 900, parts: [{ type: 'text', text: 'Say hello.' }] },
        { id: 'a1', role: 'assistant', parts: [{ type: 'text', text: 'Hello from the bot, all done.' }] }
      ] as ChatMessage[])
    })

    await vi.waitFor(() => expect(playback.calls.length).toBeGreaterThan(0))

    expect(playback.calls.map(({ connectionId, profile }) => `${connectionId}::${profile}`)).toEqual(
      playback.calls.map(() => 'gw-bots::bot-adam')
    )
  })
})
