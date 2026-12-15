import { describe, expect, it } from 'vitest'

import { createEvidenceRecorder, type EvidenceGuest } from './preview-evidence'

const PAGE = 'http://localhost:5173/checkout'

function fakeGuest(state: { capture?: () => Promise<string>; probe: () => unknown; url?: string }) {
  let captures = 0

  const guest: EvidenceGuest = {
    capture: async () => {
      captures++

      return state.capture ? state.capture() : `data:image/png;base64,frame${captures}`
    },
    inspect: async () => state.probe(),
    url: () => state.url ?? PAGE
  }

  return { captures: () => captures, guest }
}

const clean = () => ({ opaqueFrames: 0, sensitive: false, url: PAGE })

describe('preview evidence recorder', () => {
  it('records bounded frames with step markers and the revision, then stops itself at the cap', async () => {
    let clock = 1_000
    const { guest } = fakeGuest({ probe: clean })
    const recorder = createEvidenceRecorder({ guest, limits: { maxFrames: 3 }, now: () => clock })

    recorder.start('abc1234 +2 uncommitted')
    expect(recorder.mark('Open checkout')).toBe(true)
    await recorder.tick()
    clock += 1_000
    expect(recorder.mark('Press Pay')).toBe(true)
    await recorder.tick()
    await recorder.tick()
    await recorder.tick()

    const snap = recorder.snapshot()
    expect(snap.status).toBe('stopped')
    expect(snap.endReason).toBe('limit-frames')
    expect(snap.frames).toHaveLength(3)
    expect(snap.revision).toBe('abc1234 +2 uncommitted')
    expect(snap.steps.map(step => [step.label, step.frame])).toEqual([
      ['Open checkout', 0],
      ['Press Pay', 1]
    ])
    expect(recorder.mark('late')).toBe(false)
  })

  it('pauses without capturing while account entry shows, and fails closed when the page cannot be checked', async () => {
    const cases: unknown[] = [
      { opaqueFrames: 0, sensitive: true, url: PAGE },
      { opaqueFrames: 1, sensitive: false, url: PAGE },
      { opaqueFrames: 0, sensitive: false, url: 'https://accounts.example.com/login' },
      undefined,
      new Error('script failed')
    ]

    for (const answer of cases) {
      const fake = fakeGuest({
        probe: () => {
          if (answer instanceof Error) {
            throw answer
          }

          return answer
        }
      })

      const recorder = createEvidenceRecorder({ guest: fake.guest })
      recorder.start(null)
      await recorder.tick()

      expect(fake.captures()).toBe(0)
      expect(recorder.snapshot()).toMatchObject({ frames: [], heldBack: 1, status: 'paused' })
    }

    // A sign-in form that appears while the bitmap is being taken drops that frame.
    let probes = 0
    const racing = fakeGuest({
      probe: () => (++probes === 1 ? clean() : { opaqueFrames: 0, sensitive: true, url: PAGE })
    })
    const recorder = createEvidenceRecorder({ guest: racing.guest })
    recorder.start(null)
    await recorder.tick()
    expect(racing.captures()).toBe(1)
    expect(recorder.snapshot()).toMatchObject({ frames: [], status: 'paused' })
  })

  it('cancel discards every frame, including a capture still in flight', async () => {
    let release: (value: string) => void = () => {}
    let holdNext = false

    const { guest } = fakeGuest({
      capture: () =>
        holdNext ? new Promise<string>(resolve => (release = resolve)) : Promise.resolve('data:image/png;base64,first'),
      probe: clean
    })

    const recorder = createEvidenceRecorder({ guest })
    recorder.start('abc1234')
    await recorder.tick()
    expect(recorder.snapshot().frames).toHaveLength(1)

    holdNext = true
    const pending = recorder.tick()
    await Promise.resolve()
    recorder.cancel()
    release('data:image/png;base64,late')
    await pending

    expect(recorder.snapshot()).toMatchObject({ bytes: 0, frames: [], revision: null, status: 'discarded', steps: [] })
  })
})
