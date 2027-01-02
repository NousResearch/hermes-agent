// A reply the browser has not allowed yet is dropped by a typed follow-up, but it was never heard:
// the prompt must not tell the model that the user cut it off (#180493).
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { playSpeechText, stopVoicePlayback, takeVoicePlaybackInterrupted } from '@/lib/voice-playback'
import { forgetUnlockedSoundForTests } from '@/lib/voice-sound-gate'
import { $voicePlayback } from '@/store/voice-playback'

import { actRender, Harness, type HarnessHandle } from './index-test-utils'

/** Chromium's refusal: play() rejects and an AudioContext's resume() stays pending. */
class RefusedAudio extends EventTarget {
  src = ''
  play = async () => {
    throw new DOMException('play() failed', 'NotAllowedError')
  }
}

class SuspendedContext extends EventTarget {
  state = 'suspended'
  resume = () => new Promise<void>(() => undefined)
}

beforeEach(() => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  vi.stubGlobal('Audio', RefusedAudio)
  vi.stubGlobal('AudioContext', SuspendedContext)
  forgetUnlockedSoundForTests()
})

afterEach(() => {
  stopVoicePlayback()
  takeVoicePlaybackInterrupted()
  delete window.document.documentElement.dataset.hermesDesktopHost
  vi.unstubAllGlobals()
})

it.each([
  { heardBefore: false, name: 'nothing of the reply was heard' },
  { heardBefore: true, name: 'an earlier sentence of the reply was heard' }
])('a typed follow-up drops the waiting reply; interrupted only if heard: $name', async ({ heardBefore }) => {
  const requestGateway = vi.fn(async () => ({}) as never)
  let handle: HarnessHandle | null = null
  await actRender(
    <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
  )
  void playSpeechText('The answer.', { heardBefore, source: 'read-aloud' })
  await vi.waitFor(() => expect($voicePlayback.get().status).toBe('blocked'), { timeout: 3_000 })

  await handle!.submitText('one more thing')

  expect($voicePlayback.get().status).toBe('idle')
  const sent = (requestGateway.mock.calls as unknown[][]).find(call => call[0] === 'prompt.submit')?.[1]
  expect(sent).toMatchObject({ text: 'one more thing' })
  expect(Object.hasOwn(sent as object, 'interrupted')).toBe(heardBefore)
})
