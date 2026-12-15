import { describe, expect, it } from 'vitest'

import {
  createEvidenceRecorder,
  type EvidenceGuest,
  type EvidencePresence,
  withEvidencePresence
} from './preview-evidence'

const PAGE = 'http://localhost:5173/checkout'

function fakeGuest(state: {
  capture?: () => Promise<string>
  presence?: () => EvidencePresence
  probe: () => unknown
  url?: string
}) {
  let captures = 0

  const guest: EvidenceGuest = {
    capture: async () => {
      captures++

      return state.capture ? state.capture() : `data:image/png;base64,frame${captures}`
    },
    inspect: async () => state.probe(),
    presence: () => state.presence?.() ?? 'shown',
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

  it('holds frames off screen, settles a tick before resuming, drops a bitmap taken as the tab left, and ends on a replaced page', async () => {
    const state: { presence: EvidencePresence; sensitive: boolean; url: string } = {
      presence: 'shown',
      sensitive: false,
      url: PAGE
    }

    let onCapture = () => {}

    const fake = fakeGuest({
      capture: async () => {
        onCapture()

        return 'data:image/png;base64,frame'
      },
      presence: () => state.presence,
      probe: () => ({ opaqueFrames: 0, sensitive: state.sensitive, url: state.url }),
      get url() {
        return state.url
      }
    })

    const recorder = createEvidenceRecorder({ guest: fake.guest })
    const frames = () => recorder.snapshot().frames.length
    recorder.start(null)
    await recorder.tick()
    expect(frames()).toBe(1)

    // Window minimised / another tab selected: no capture at all.
    state.presence = 'hidden'
    await recorder.tick()
    expect(fake.captures()).toBe(1)
    expect(recorder.snapshot()).toMatchObject({ heldBack: 1, status: 'paused' })

    // Back on screen: one clean tick passes before the next bitmap.
    state.presence = 'shown'
    await recorder.tick()
    expect(fake.captures()).toBe(1)
    await recorder.tick()
    expect(frames()).toBe(2)

    // A card form that just closed: same settle, so its last paint is never kept.
    state.sensitive = true
    await recorder.tick()
    state.sensitive = false
    await recorder.tick()
    expect(fake.captures()).toBe(2)
    await recorder.tick()
    expect(frames()).toBe(3)

    // Same-tab navigation settles too, and the replay keeps origin + path only.
    state.url = 'http://localhost:5173/done?code=SECRET#access_token=SECRET'
    await recorder.tick()
    expect(frames()).toBe(3)
    await recorder.tick()
    expect(recorder.snapshot().frames.map(frame => frame.url)).toContain('http://localhost:5173/done')
    expect(JSON.stringify(recorder.snapshot().frames.map(frame => frame.url))).not.toContain('SECRET')

    // The tab is switched away while the bitmap is being taken: dropped.
    onCapture = () => (state.presence = 'hidden')
    await recorder.tick()
    expect(frames()).toBe(4)
    expect(recorder.snapshot().status).toBe('paused')

    // The page element was replaced: the recording ends instead of pausing forever.
    onCapture = () => {}
    state.presence = 'gone'
    await recorder.tick()
    expect(recorder.snapshot()).toMatchObject({ endReason: 'guest-gone', frames: { length: 4 }, status: 'stopped' })
  })

  it('discards the frame if the tab hides during the post-capture account check', async () => {
    let probes = 0
    const fake = fakeGuest({
      presence: () => (probes >= 2 ? 'hidden' : 'shown'),
      probe: () => {
        probes++

        return { opaqueFrames: 0, sensitive: false, url: PAGE }
      },
      url: PAGE
    })
    const recorder = createEvidenceRecorder({ guest: fake.guest })
    recorder.start(null)
    await recorder.tick()
    expect(fake.captures()).toBe(1)
    expect(recorder.snapshot()).toMatchObject({ frames: [], heldBack: 1, status: 'paused' })
  })

  it('pins presence to the webview mounted at start', () => {
    const element = (connected: boolean, width = 400) =>
      ({ getBoundingClientRect: () => ({ height: 300, width }), isConnected: connected }) as unknown as Element

    const first = element(true)
    let current: Element | null = first
    const doc = { visibilityState: 'visible' as DocumentVisibilityState }
    let layerHidden = false
    const base = fakeGuest({ probe: clean }).guest
    const guest = withEvidencePresence(base, () => current, () => layerHidden, doc)!

    expect(guest.presence?.()).toBe('shown')
    doc.visibilityState = 'hidden'
    expect(guest.presence?.()).toBe('hidden')
    doc.visibilityState = 'visible'
    layerHidden = true
    expect(guest.presence?.()).toBe('hidden')
    layerHidden = false
    current = element(true)
    expect(guest.presence?.()).toBe('gone')
    expect(withEvidencePresence(base, () => null, () => false, doc)).toBeNull()
  })
})
