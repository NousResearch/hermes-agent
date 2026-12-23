// A typed send while something is being spoken: read-aloud keeps reading, a voice chat's reply stops.
import { cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { voicePlaybackStopToken } from '@/lib/voice-playback'
import { setVoicePlaybackState, type VoicePlaybackSource } from '@/store/voice-playback'

import { actRender, Harness, type HarnessHandle } from './prompt-actions-harness'

const speaking = (source: null | VoicePlaybackSource) =>
  setVoicePlaybackState({
    audioElement: null,
    messageId: null,
    sequence: 0,
    source,
    status: source ? 'speaking' : 'idle'
  })

afterEach(() => {
  cleanup()
  speaking(null)
})

it.each([
  ['read-aloud', false],
  ['voice-conversation', true]
] as const)('a send while %s speaks: stops it = %s', async (source, stops) => {
  const requestGateway = vi.fn(async () => ({}) as never)
  let handle: HarnessHandle | null = null

  await actRender(
    <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
  )

  speaking(source)
  const before = voicePlaybackStopToken()

  await handle!.submitText('a follow-up while it speaks')

  expect(voicePlaybackStopToken() !== before).toBe(stops)
})
