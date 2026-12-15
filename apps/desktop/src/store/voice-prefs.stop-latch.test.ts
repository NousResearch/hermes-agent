import { beforeEach, describe, expect, it } from 'vitest'

import { $autoSpeakPaused, pauseAutoSpeak, resumeAutoSpeak, setAutoSpeakReplies } from './voice-prefs'

describe('session Stop latch', () => {
  beforeEach(() => resumeAutoSpeak())

  it('pauses without turning auto-speak off, and an explicit on-toggle clears it', async () => {
    pauseAutoSpeak()
    expect($autoSpeakPaused.get()).toBe(true)
    await setAutoSpeakReplies(true)
    expect($autoSpeakPaused.get()).toBe(false)
  })
})
