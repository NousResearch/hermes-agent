// @vitest-environment jsdom
// What a call said before the chat's first prompt is on screen as the chat's opening rows.
import { act, cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { $voiceSpokenLines, recordVoiceSpokenLine, VOICE_CALL_TURN, voiceTurnKey } from '@/store/voice-spoken-lines'

import { VoiceCallLines } from './voice-spoken-lines'

beforeEach(() => {
  window.localStorage.clear()
  $voiceSpokenLines.set({})
})

afterEach(cleanup)

const showing = (chat: null | string) =>
  render(
    <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $transcriptStoredId: atom(chat) }}>
      <VoiceCallLines />
    </SessionViewProvider>
  )

describe('VoiceCallLines', () => {
  it('shows the call\'s lines live, in the order said, the user\'s as "You said"', () => {
    showing('talk')

    act(() => {
      recordVoiceSpokenLine(voiceTurnKey('talk', VOICE_CALL_TURN), 'Tell me about owls.', 'work', {
        at: 1,
        speaker: 'user'
      })
      recordVoiceSpokenLine(voiceTurnKey('talk', VOICE_CALL_TURN), 'Owls hunt at night.', 'work', { at: 2 })
    })

    expect(screen.getAllByRole('listitem').map(item => [item.dataset.speaker, item.textContent])).toEqual([
      ['user', 'You said: Tell me about owls.'],
      ['voice', 'Owls hunt at night.']
    ])
  })

  it("shows only this chat's call, and nothing in a draft", () => {
    recordVoiceSpokenLine(voiceTurnKey('other', VOICE_CALL_TURN), 'Elsewhere.', 'work', { at: 1 })

    showing('talk')
    expect(screen.queryByRole('listitem')).toBeNull()
    cleanup()

    showing(null)
    expect(screen.queryByRole('listitem')).toBeNull()
  })
})
