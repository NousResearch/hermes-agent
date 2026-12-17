// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import {
  accountEntryClear,
  createEvidenceRecorder,
  EVIDENCE_ACCOUNT_ENTRY_PROBE,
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
    const guest = withEvidencePresence(
      base,
      () => current,
      () => layerHidden,
      doc
    )!

    expect(guest.presence?.()).toBe('shown')
    doc.visibilityState = 'hidden'
    expect(guest.presence?.()).toBe('hidden')
    doc.visibilityState = 'visible'
    layerHidden = true
    expect(guest.presence?.()).toBe('hidden')
    layerHidden = false
    current = element(true)
    expect(guest.presence?.()).toBe('gone')
    expect(
      withEvidencePresence(
        base,
        () => null,
        () => false,
        doc
      )
    ).toBeNull()
  })
})

describe('account entry probe on a real DOM', () => {
  const laidOut = new Map<typeof Element.prototype, PropertyDescriptor | undefined>()

  // jsdom has no layout: give every element in a window a box so `visible` sees it.
  const layOut = (win: Window & typeof globalThis) => {
    const proto = win.Element.prototype

    if (!laidOut.has(proto)) {
      laidOut.set(proto, Object.getOwnPropertyDescriptor(proto, 'getBoundingClientRect'))
      Object.defineProperty(proto, 'getBoundingClientRect', {
        configurable: true,
        value: () => ({ bottom: 20, height: 20, left: 0, right: 20, top: 0, width: 20, x: 0, y: 0 })
      })
    }

    return win.document
  }

  // Appends a same-origin frame to `doc` and returns its document, laid out.
  const frameIn = (doc: Document, html = ''): Document => {
    const frame = doc.createElement('iframe')
    doc.body.append(frame)
    const inner = layOut(frame.contentWindow as Window & typeof globalThis)
    inner.body.innerHTML = html

    return inner
  }

  const probe = () => new Function(`return ${EVIDENCE_ACCOUNT_ENTRY_PROBE}`)() as unknown
  const clear = () => accountEntryClear(probe(), location.href)

  afterEach(() => {
    for (const [proto, original] of laidOut) {
      if (original) {
        Object.defineProperty(proto, 'getBoundingClientRect', original)
      } else {
        delete (proto as unknown as Record<string, unknown>).getBoundingClientRect
      }
    }

    laidOut.clear()
    document.body.innerHTML = ''
  })

  it('finds account fields and unreadable frames below a same-origin wrapper frame', () => {
    layOut(window)
    const wrapper = frameIn(document)
    const payment = frameIn(wrapper, '<label>Card <input autocomplete="cc-number"></label>')
    expect(clear()).toBe(false)
    expect(probe()).toMatchObject({ sensitive: true })

    // The same nesting without the card field is clear (control).
    payment.body.innerHTML = '<p>Thanks</p>'
    expect(clear()).toBe(true)

    // A nested frame that refuses access (cross-origin) or has no document is opaque.
    const denied = frameIn(payment)
    Object.defineProperty(denied.defaultView!.frameElement!, 'contentDocument', {
      get: () => {
        throw new DOMException('Blocked a frame', 'SecurityError')
      }
    })
    expect(probe()).toMatchObject({ opaqueFrames: 1, sensitive: false })
    expect(clear()).toBe(false)

    denied.defaultView!.frameElement!.remove()
    wrapper.body.append(wrapper.createElement('embed'))
    expect(probe()).toMatchObject({ opaqueFrames: 1 })
  })

  it('walks open shadow roots inside nested frames, and fails closed past the frame depth bound', () => {
    layOut(window)
    const shadowFrameDoc = frameIn(frameIn(document))
    const widget = shadowFrameDoc.createElement('div')
    shadowFrameDoc.body.append(widget)
    widget.attachShadow({ mode: 'open' }).innerHTML = '<input type="password">'
    expect(probe()).toMatchObject({ sensitive: true })

    widget.remove()
    expect(clear()).toBe(true)

    let doc = shadowFrameDoc

    for (let depth = 0; depth < 9; depth++) {
      doc = frameIn(doc)
    }

    expect(probe()).toEqual({ opaqueFrames: 0, sensitive: true })
  })
})
