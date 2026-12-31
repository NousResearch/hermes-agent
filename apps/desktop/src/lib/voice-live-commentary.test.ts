import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { COMMENTARY_START_MS, LiveCommentaryQueue } from './voice-live-commentary'

describe('LiveCommentaryQueue', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('reports a reading the voice never started, with all it was handed, and not one it voiced', () => {
    const send = vi.fn()
    const abandoned = vi.fn()
    const started = vi.fn()
    const queue = new LiveCommentaryQueue(send, () => false, abandoned, started)

    const first = queue.say('d1', 'You have seven open tasks.')
    const second = queue.say('d1', 'Two are due today.')
    vi.advanceTimersByTime(COMMENTARY_START_MS + 200)

    expect(send).toHaveBeenCalledTimes(2)
    expect(abandoned.mock.calls).toEqual([[[first, second], 'd1', 'You have seven open tasks. Two are due today.']])

    const lisbon = queue.say('d2', 'Lisbon is 14 degrees.')
    queue.voiceHeard()
    // Handed while that reading is voiced: queued, not part of the reading that started.
    const skies = queue.say('d2', 'Clear skies.')
    queue.voiceHeard()
    vi.advanceTimersByTime(COMMENTARY_START_MS + 200)

    expect(abandoned).toHaveBeenCalledTimes(1)
    expect(started.mock.calls).toEqual([[[lisbon]]])
    // Its own reading never starts: reported by its own id.
    vi.advanceTimersByTime(COMMENTARY_START_MS + 200)
    expect(abandoned.mock.calls.at(-1)).toEqual([[skies], 'd2', 'Clear skies.'])
  })
})
