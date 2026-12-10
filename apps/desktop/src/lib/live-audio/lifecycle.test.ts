// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type LiveAudioLifecycle, type LiveAudioLifecycleOptions, watchLiveAudioLifecycle } from './lifecycle'

class FakeContext extends EventTarget {
  state = 'running'
  resume = vi.fn((): Promise<void> => Promise.resolve())

  moveTo(state: string) {
    this.state = state
    this.dispatchEvent(new Event('statechange'))
  }
}

class FakeTrack extends EventTarget {
  readyState = 'live'
  muted = false

  fire(type: 'ended' | 'mute' | 'unmute') {
    if (type === 'ended') {
      this.readyState = 'ended'
    } else {
      this.muted = type === 'mute'
    }

    this.dispatchEvent(new Event(type))
  }
}

class FakeDocument extends EventTarget {
  visibilityState = 'visible'

  show() {
    this.visibilityState = 'visible'
    this.dispatchEvent(new Event('visibilitychange'))
  }

  hide() {
    this.visibilityState = 'hidden'
    this.dispatchEvent(new Event('visibilitychange'))
  }
}

class FakeSentinel extends EventTarget {
  release = vi.fn((): Promise<void> => Promise.resolve())
}

function pageShow(win: EventTarget, persisted: boolean) {
  win.dispatchEvent(Object.assign(new Event('pageshow'), { persisted }))
}

// One tick of the event loop is enough to run every already-resolved await in the module.
const flush = () => vi.advanceTimersByTimeAsync(0)

const NEVER = () => new Promise<void>(() => undefined)

interface Harness {
  ctx: FakeContext
  doc: FakeDocument
  life: LiveAudioLifecycle
  onContextClosed: ReturnType<typeof vi.fn>
  onNeedsResume: ReturnType<typeof vi.fn>
  onPause: ReturnType<typeof vi.fn>
  onRebuildCapture: ReturnType<typeof vi.fn>
  onReconnect: ReturnType<typeof vi.fn>
  onResumed: ReturnType<typeof vi.fn>
  setTracks: (next: FakeTrack[]) => void
  socket: { open: boolean }
  track: FakeTrack
  win: EventTarget
}

interface HarnessOptions {
  nav?: { wakeLock?: { request: (type: 'screen') => Promise<unknown> } }
  state?: string
  visible?: boolean
}

const lives: LiveAudioLifecycle[] = []

function setup({ nav = {}, state = 'running', visible = true }: HarnessOptions = {}): Harness {
  const ctx = new FakeContext()
  const doc = new FakeDocument()
  const win = new EventTarget()
  const track = new FakeTrack()
  const socket = { open: true }
  let current = [track]

  ctx.state = state
  doc.visibilityState = visible ? 'visible' : 'hidden'

  const onPause = vi.fn()
  const onResumed = vi.fn()
  const onNeedsResume = vi.fn()
  const onReconnect = vi.fn()
  const onRebuildCapture = vi.fn(() => Promise.resolve(true))
  const onContextClosed = vi.fn()

  const options: LiveAudioLifecycleOptions = {
    context: ctx as unknown as AudioContext,
    doc: doc as unknown as Document,
    nav: nav as unknown as Navigator,
    onContextClosed,
    onNeedsResume,
    onPause,
    onRebuildCapture,
    onReconnect,
    onResumed,
    socketOpen: () => socket.open,
    tracks: () => current as unknown as MediaStreamTrack[],
    win: win as unknown as Window
  }

  const life = watchLiveAudioLifecycle(options)

  lives.push(life)

  return {
    ctx,
    doc,
    life,
    onContextClosed,
    onNeedsResume,
    onPause,
    onRebuildCapture,
    onReconnect,
    onResumed,
    setTracks: next => {
      current = next
    },
    socket,
    track,
    win
  }
}

describe('watchLiveAudioLifecycle', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    for (const life of lives.splice(0)) {
      life.dispose()
    }

    vi.useRealTimers()
  })

  describe('pause signals', () => {
    it.each(['suspended', 'interrupted'])('reports a %s context once per pause', async state => {
      const h = setup()

      h.ctx.resume.mockImplementation(NEVER)
      h.ctx.moveTo(state)
      await flush()
      h.ctx.moveTo(state)
      await flush()

      expect(h.onPause).toHaveBeenCalledTimes(1)
      expect(h.onPause).toHaveBeenCalledWith('context')
    })

    it.each(['mute', 'ended'] as const)('reports a %s track as a track pause', async type => {
      const h = setup()

      h.track.fire(type)
      await flush()

      expect(h.onPause).toHaveBeenCalledTimes(1)
      expect(h.onPause).toHaveBeenCalledWith('track')
    })

    it('finishes a mute interruption when the track unmutes', async () => {
      const h = setup()

      h.track.fire('mute')
      await flush()

      expect(h.onResumed).not.toHaveBeenCalled()

      h.track.fire('unmute')
      await flush()

      expect(h.onResumed).toHaveBeenCalledTimes(1)
      expect(h.onRebuildCapture).not.toHaveBeenCalled()
    })

    it('reports a new pause after the previous one resumed', async () => {
      const h = setup()

      h.track.fire('mute')
      h.track.fire('unmute')
      await flush()
      h.track.fire('mute')

      expect(h.onPause).toHaveBeenCalledTimes(2)
    })
  })

  describe('resume ladder', () => {
    it('resumes on foreground when the second ladder attempt takes', async () => {
      const h = setup({ state: 'suspended' })

      h.ctx.resume
        .mockImplementationOnce(() => Promise.resolve())
        .mockImplementationOnce(() => {
          h.ctx.state = 'running'

          return Promise.resolve()
        })
      h.doc.show()
      await flush()
      await vi.advanceTimersByTimeAsync(500)

      expect(h.ctx.resume).toHaveBeenCalledTimes(2)
      expect(h.onPause).toHaveBeenCalledWith('context')
      // No tap was ever requested, so there is no needs-resume state to clear.
      expect(h.onNeedsResume).not.toHaveBeenCalled()
      expect(h.onResumed).toHaveBeenCalledTimes(1)
    })

    it('clears a requested tap exactly once when a later foreground validates the recovery', async () => {
      const h = setup({ state: 'suspended' })

      h.ctx.resume.mockImplementation(NEVER)
      h.doc.show()
      await vi.advanceTimersByTimeAsync(10_000)

      expect(h.onNeedsResume.mock.calls).toEqual([[true]])

      h.ctx.resume.mockImplementation(() => {
        h.ctx.state = 'running'

        return Promise.resolve()
      })
      h.doc.hide()
      h.doc.show()
      await flush()
      await flush()

      expect(h.onNeedsResume.mock.calls).toEqual([[true], [false]])
      expect(h.onResumed).toHaveBeenCalledTimes(1)
    })

    it('queues one follow-up check when the context goes down while a check is in flight', async () => {
      const h = setup()
      const replacement = new FakeTrack()
      let finish: (ok: boolean) => void = () => undefined

      h.onRebuildCapture.mockImplementation(
        () =>
          new Promise<boolean>(resolve => {
            finish = resolve
          })
      )
      h.track.fire('ended')
      await flush()

      h.ctx.moveTo('suspended')
      h.ctx.moveTo('suspended')
      h.ctx.resume.mockImplementation(() => {
        h.ctx.state = 'running'

        return Promise.resolve()
      })
      h.setTracks([replacement])
      finish(true)
      await flush()
      await flush()

      expect(h.ctx.resume).toHaveBeenCalledTimes(1)
      expect(h.onResumed).toHaveBeenCalledTimes(1)
    })

    it('hands a context closed during an ended-track rebuild to onContextClosed', async () => {
      const h = setup()

      h.onRebuildCapture.mockImplementation(() => {
        h.ctx.state = 'closed'

        return Promise.resolve(true)
      })
      h.track.fire('ended')
      await flush()
      await flush()

      expect(h.onContextClosed).toHaveBeenCalledTimes(1)
      expect(h.onResumed).not.toHaveBeenCalled()
    })

    it('reports a context that closes at any microtask of an in-flight check', async () => {
      for (let ticks = 0; ticks < 12; ticks += 1) {
        const h = setup()

        h.track.fire('ended')

        for (let tick = 0; tick < ticks; tick += 1) {
          await Promise.resolve()
        }

        h.ctx.moveTo('closed')
        await flush()
        await flush()

        expect(h.onContextClosed, `closed after ${ticks} microtasks`).toHaveBeenCalledTimes(1)
      }
    })

    it('settles inherited pause state on the first healthy check of a replacement watcher', async () => {
      const ctx = new FakeContext()
      const onNeedsResume = vi.fn()
      const onPause = vi.fn()
      const onResumed = vi.fn()

      const life = watchLiveAudioLifecycle({
        context: ctx as unknown as AudioContext,
        doc: new FakeDocument() as unknown as Document,
        initial: { needsResume: true, paused: true },
        nav: {} as unknown as Navigator,
        onContextClosed: vi.fn(),
        onNeedsResume,
        onPause,
        onRebuildCapture: () => true,
        onReconnect: vi.fn(),
        onResumed,
        socketOpen: () => true,
        tracks: () => [new FakeTrack()] as unknown as MediaStreamTrack[],
        win: new EventTarget() as unknown as Window
      })

      lives.push(life)
      await life.check()

      expect(onPause).not.toHaveBeenCalled()
      expect(onNeedsResume.mock.calls).toEqual([[false]])
      expect(onResumed).toHaveBeenCalledTimes(1)
      expect(life.state()).toEqual({ needsResume: false, paused: false })
    })

    it('asks for a tap after the ladder is exhausted without tearing the session down', async () => {
      const h = setup({ state: 'suspended' })

      h.ctx.resume.mockImplementation(NEVER)
      h.doc.show()
      await vi.advanceTimersByTimeAsync(10_000)

      expect(h.ctx.resume).toHaveBeenCalledTimes(4)
      expect(h.onNeedsResume).toHaveBeenLastCalledWith(true)
      expect(h.onResumed).not.toHaveBeenCalled()
      expect(h.onReconnect).not.toHaveBeenCalled()
      expect(h.onRebuildCapture).not.toHaveBeenCalled()

      h.ctx.resume.mockImplementation(() => {
        h.ctx.state = 'running'

        return Promise.resolve()
      })

      await expect(h.life.resumeFromGesture()).resolves.toBe(true)

      expect(h.onNeedsResume).toHaveBeenLastCalledWith(false)
      expect(h.onResumed).toHaveBeenCalledTimes(1)
    })

    it('treats a rejected resume as a failed attempt and keeps climbing', async () => {
      const h = setup({ state: 'suspended' })

      h.ctx.resume.mockRejectedValueOnce(new DOMException('not allowed', 'InvalidStateError')).mockImplementation(() => {
        h.ctx.state = 'running'

        return Promise.resolve()
      })
      h.doc.show()
      await flush()
      await vi.advanceTimersByTimeAsync(500)

      expect(h.ctx.resume).toHaveBeenCalledTimes(2)
      expect(h.onResumed).toHaveBeenCalledTimes(1)
    })

    it('honours a custom ladder and attempt timeout', async () => {
      const ctx = new FakeContext()
      const onNeedsResume = vi.fn()

      ctx.state = 'suspended'
      ctx.resume.mockImplementation(NEVER)

      const life = watchLiveAudioLifecycle({
        context: ctx as unknown as AudioContext,
        doc: new FakeDocument() as unknown as Document,
        nav: {} as Navigator,
        onContextClosed: vi.fn(),
        onNeedsResume,
        onPause: vi.fn(),
        onRebuildCapture: vi.fn(() => true),
        onReconnect: vi.fn(),
        onResumed: vi.fn(),
        resumeAttemptTimeoutMs: 100,
        resumeLadderMs: [0, 50],
        socketOpen: () => true,
        tracks: () => [],
        win: new EventTarget() as unknown as Window
      })

      lives.push(life)
      void life.check()
      await vi.advanceTimersByTimeAsync(300)

      expect(ctx.resume).toHaveBeenCalledTimes(2)
      expect(onNeedsResume).toHaveBeenCalledWith(true)
    })
  })

  describe('triggers', () => {
    it('checks on a persisted pageshow only', async () => {
      const h = setup({ state: 'suspended' })

      h.ctx.resume.mockImplementation(() => {
        h.ctx.state = 'running'

        return Promise.resolve()
      })
      pageShow(h.win, false)
      await flush()

      expect(h.ctx.resume).not.toHaveBeenCalled()

      pageShow(h.win, true)
      await flush()

      expect(h.ctx.resume).toHaveBeenCalledTimes(1)
      expect(h.onResumed).toHaveBeenCalledTimes(1)
    })

    it('checks when the context becomes interrupted', async () => {
      const h = setup()

      h.ctx.resume.mockImplementation(NEVER)
      h.ctx.moveTo('interrupted')
      await flush()

      expect(h.ctx.resume).toHaveBeenCalledTimes(1)
    })

    it('resumes by itself when the system gives the context back', async () => {
      const h = setup({ state: 'suspended' })

      h.ctx.resume.mockImplementation(NEVER)
      h.ctx.moveTo('interrupted')
      await flush()
      h.ctx.moveTo('running')
      await flush()

      expect(h.onResumed).toHaveBeenCalledTimes(1)
    })

    it('rebuilds capture when a mic track ended, before reporting resumed', async () => {
      const h = setup()
      const replacement = new FakeTrack()

      h.onRebuildCapture.mockImplementation(() => {
        h.setTracks([replacement])

        return true
      })
      h.track.fire('ended')
      await flush()

      expect(h.onRebuildCapture).toHaveBeenCalledTimes(1)
      expect(h.onResumed).toHaveBeenCalledTimes(1)
      expect(h.onRebuildCapture.mock.invocationCallOrder[0]).toBeLessThan(h.onResumed.mock.invocationCallOrder[0]!)

      // The replacement track is watched from now on.
      replacement.fire('mute')

      expect(h.onPause).toHaveBeenCalledTimes(2)
    })

    it('reports a closed context to the owner instead of rebuilding capture', async () => {
      const h = setup()

      h.ctx.moveTo('closed')
      await flush()

      expect(h.onContextClosed).toHaveBeenCalledTimes(1)
      expect(h.onRebuildCapture).not.toHaveBeenCalled()
      expect(h.ctx.resume).not.toHaveBeenCalled()
    })

    it('keeps asking for a tap when the capture rebuild fails', async () => {
      const h = setup()

      h.onRebuildCapture.mockResolvedValue(false)
      h.track.fire('ended')
      await flush()

      expect(h.onNeedsResume).toHaveBeenLastCalledWith(true)
      expect(h.onResumed).not.toHaveBeenCalled()
    })

    it('does not report resumed when the context went down again during the rebuild', async () => {
      const h = setup()
      const replacement = new FakeTrack()

      h.onRebuildCapture.mockImplementation(() => {
        h.setTracks([replacement])
        h.ctx.state = 'suspended'

        return Promise.resolve(true)
      })
      h.track.fire('ended')
      await flush()

      expect(h.onResumed).not.toHaveBeenCalled()
    })

    it('pauses at the initial check when the context is already suspended or the track muted', async () => {
      const suspended = setup({ state: 'suspended' })

      suspended.ctx.resume.mockImplementation(NEVER)
      void suspended.life.check()
      await vi.advanceTimersByTimeAsync(10_000)

      expect(suspended.onPause).toHaveBeenCalledWith('context')
      expect(suspended.onNeedsResume).toHaveBeenLastCalledWith(true)

      const muted = setup()

      muted.track.muted = true
      await muted.life.check()

      expect(muted.onPause).toHaveBeenCalledWith('track')
      expect(muted.onResumed).not.toHaveBeenCalled()
    })

    it('reconnects on foreground when the socket is not open', async () => {
      const h = setup()

      h.socket.open = false
      h.doc.show()
      await flush()

      expect(h.onReconnect).toHaveBeenCalledTimes(1)
    })

    it('leaves an open socket alone on foreground and ignores hiding', async () => {
      const h = setup()

      h.doc.hide()
      h.doc.show()
      await flush()

      expect(h.onReconnect).not.toHaveBeenCalled()
      expect(h.onPause).not.toHaveBeenCalled()
    })

    it('does not reconnect when the page goes to the background', async () => {
      const h = setup()

      h.socket.open = false
      h.doc.hide()
      await flush()

      expect(h.onReconnect).not.toHaveBeenCalled()
    })

    it('runs concurrent triggers as one pass with a single resume call', async () => {
      const h = setup({ state: 'suspended' })
      let settle: () => void = () => undefined

      h.ctx.resume.mockImplementation(
        () =>
          new Promise<void>(resolve => {
            settle = () => {
              h.ctx.state = 'running'
              resolve()
            }
          })
      )

      h.doc.show()
      pageShow(h.win, true)
      h.ctx.dispatchEvent(new Event('statechange'))
      void h.life.check()
      void h.life.check()
      await flush()

      expect(h.ctx.resume).toHaveBeenCalledTimes(1)

      settle()
      await flush()

      expect(h.ctx.resume).toHaveBeenCalledTimes(1)
      expect(h.onResumed).toHaveBeenCalledTimes(1)
      expect(h.onPause).toHaveBeenCalledTimes(1)
    })
  })

  describe('resumeFromGesture', () => {
    it('calls context.resume synchronously, before anything is awaited', async () => {
      const h = setup({ state: 'suspended' })

      h.ctx.resume.mockImplementation(() => {
        h.ctx.state = 'running'

        return Promise.resolve()
      })

      const pending = h.life.resumeFromGesture()

      expect(h.ctx.resume).toHaveBeenCalledTimes(1)
      await expect(pending).resolves.toBe(true)
      expect(h.onResumed).toHaveBeenCalledTimes(1)
    })

    it('supersedes an automatic ladder pass and coalesces overlapping taps', async () => {
      const h = setup({ state: 'suspended' })

      h.ctx.resume.mockImplementation(NEVER)
      void h.life.check()
      await vi.advanceTimersByTimeAsync(100)

      expect(h.ctx.resume).toHaveBeenCalledTimes(1)

      const first = h.life.resumeFromGesture()
      const second = h.life.resumeFromGesture()

      expect(second).toBe(first)
      expect(h.ctx.resume).toHaveBeenCalledTimes(3)

      h.ctx.state = 'running'
      await vi.advanceTimersByTimeAsync(10_000)

      await expect(first).resolves.toBe(true)
      // The superseded ladder never ran another attempt or asked for a tap.
      expect(h.ctx.resume).toHaveBeenCalledTimes(3)
      expect(h.onNeedsResume).not.toHaveBeenCalledWith(true)
      expect(h.onResumed).toHaveBeenCalledTimes(1)
    })

    it('reports a closed context from a tap', async () => {
      const h = setup({ state: 'suspended' })

      h.ctx.resume.mockImplementation(() => {
        h.ctx.state = 'closed'

        return Promise.resolve()
      })

      await expect(h.life.resumeFromGesture()).resolves.toBe(false)
      expect(h.onContextClosed).toHaveBeenCalledTimes(1)
    })

    it('reports false and keeps asking for a tap when the context stays suspended', async () => {
      const h = setup({ state: 'suspended' })

      h.ctx.resume.mockImplementation(NEVER)

      const pending = h.life.resumeFromGesture()

      await vi.advanceTimersByTimeAsync(1500)

      await expect(pending).resolves.toBe(false)
      expect(h.onNeedsResume).toHaveBeenLastCalledWith(true)
      expect(h.onResumed).not.toHaveBeenCalled()
    })

    it('runs one follow-up check when the context suspends again during a gesture rebuild', async () => {
      const h = setup({ state: 'suspended' })
      const replacement = new FakeTrack()
      let finish: (ok: boolean) => void = () => undefined

      h.ctx.resume.mockImplementation(() => {
        h.ctx.state = 'running'

        return Promise.resolve()
      })
      h.track.fire('ended')
      h.onRebuildCapture.mockImplementation(
        () =>
          new Promise<boolean>(resolve => {
            finish = resolve
          })
      )

      const pending = h.life.resumeFromGesture()

      await flush()
      expect(h.ctx.resume).toHaveBeenCalledTimes(1)

      // The interruption lands while the rebuild is awaited: the statechange check must not be lost.
      h.ctx.moveTo('suspended')
      h.ctx.moveTo('suspended')
      h.setTracks([replacement])
      finish(true)

      await expect(pending).resolves.toBe(false)
      await vi.advanceTimersByTimeAsync(10_000)

      expect(h.ctx.resume).toHaveBeenCalledTimes(2)
      expect(h.ctx.state).toBe('running')
      expect(h.onResumed).toHaveBeenCalledTimes(1)
      expect(h.onRebuildCapture).toHaveBeenCalledTimes(1)
    })

    it('answers false without touching the context after dispose', async () => {
      const h = setup({ state: 'suspended' })

      h.life.dispose()

      await expect(h.life.resumeFromGesture()).resolves.toBe(false)
      expect(h.ctx.resume).not.toHaveBeenCalled()
    })
  })

  describe('dispose', () => {
    it('stops every signal and removes the listeners', async () => {
      const h = setup()
      const docRemove = vi.spyOn(h.doc, 'removeEventListener')
      const winRemove = vi.spyOn(h.win, 'removeEventListener')
      const ctxRemove = vi.spyOn(h.ctx, 'removeEventListener')
      const trackRemove = vi.spyOn(h.track, 'removeEventListener')

      h.life.dispose()
      h.life.dispose()
      h.socket.open = false
      h.doc.show()
      pageShow(h.win, true)
      h.ctx.moveTo('interrupted')
      h.track.fire('ended')
      await vi.advanceTimersByTimeAsync(10_000)

      expect(h.onPause).not.toHaveBeenCalled()
      expect(h.onReconnect).not.toHaveBeenCalled()
      expect(h.onRebuildCapture).not.toHaveBeenCalled()
      expect(h.ctx.resume).not.toHaveBeenCalled()
      expect(docRemove).toHaveBeenCalledWith('visibilitychange', expect.any(Function))
      expect(winRemove).toHaveBeenCalledWith('pageshow', expect.any(Function))
      expect(ctxRemove).toHaveBeenCalledWith('statechange', expect.any(Function))
      expect(trackRemove).toHaveBeenCalledWith('ended', expect.any(Function))
    })

    it('abandons a ladder that is still climbing', async () => {
      const h = setup({ state: 'suspended' })

      h.ctx.resume.mockImplementation(NEVER)
      h.doc.show()
      await flush()
      h.life.dispose()
      await vi.advanceTimersByTimeAsync(20_000)

      expect(h.ctx.resume).toHaveBeenCalledTimes(1)
      expect(h.onNeedsResume).not.toHaveBeenCalled()
    })
  })

  describe('screen wake lock', () => {
    function withWakeLock() {
      const sentinels: FakeSentinel[] = []

      const request = vi.fn((): Promise<FakeSentinel> => {
        const sentinel = new FakeSentinel()

        sentinels.push(sentinel)

        return Promise.resolve(sentinel)
      })

      return { nav: { wakeLock: { request } }, request, sentinels }
    }

    it('requests a screen lock while visible and releases it on dispose', async () => {
      const { nav, request, sentinels } = withWakeLock()
      const h = setup({ nav })

      await flush()

      expect(request).toHaveBeenCalledTimes(1)
      expect(request).toHaveBeenCalledWith('screen')

      h.life.dispose()

      expect(sentinels[0]!.release).toHaveBeenCalledTimes(1)
    })

    it('does not request a lock while hidden, then does once visible', async () => {
      const { nav, request } = withWakeLock()
      const h = setup({ nav, visible: false })

      await flush()

      expect(request).not.toHaveBeenCalled()

      h.doc.show()
      await flush()

      expect(request).toHaveBeenCalledTimes(1)
    })

    it('keeps a held lock across foregrounds and re-requests after a release event', async () => {
      const { nav, request, sentinels } = withWakeLock()
      const h = setup({ nav })

      await flush()
      h.doc.hide()
      h.doc.show()
      await flush()

      expect(request).toHaveBeenCalledTimes(1)

      sentinels[0]!.dispatchEvent(new Event('release'))
      h.doc.hide()
      await flush()

      expect(request).toHaveBeenCalledTimes(1)

      h.doc.show()
      await flush()

      expect(request).toHaveBeenCalledTimes(2)
    })

    it('retries once when a foreground pageshow lands while a request is in flight', async () => {
      const sentinels: FakeSentinel[] = []
      const grants: (() => void)[] = []

      const request = vi.fn(
        () =>
          new Promise<FakeSentinel>(resolve => {
            const sentinel = new FakeSentinel()

            sentinels.push(sentinel)
            grants.push(() => resolve(sentinel))
          })
      )

      const h = setup({ nav: { wakeLock: { request } } })

      pageShow(h.win, false)
      pageShow(h.win, false)
      await flush()

      expect(request).toHaveBeenCalledTimes(1)

      // The first grant arrives already revoked, so the foreground retry is what restores the lock.
      Object.assign(sentinels[0]!, { released: true })
      grants[0]!()
      await flush()

      expect(request).toHaveBeenCalledTimes(2)

      grants[1]!()
      await flush()

      expect(request).toHaveBeenCalledTimes(2)
      expect(sentinels[1]!.release).not.toHaveBeenCalled()
    })

    it('releases a lock that resolves after dispose', async () => {
      const sentinel = new FakeSentinel()
      let grant: (value: FakeSentinel) => void = () => undefined

      const request = vi.fn(
        () =>
          new Promise<FakeSentinel>(resolve => {
            grant = resolve
          })
      )

      const h = setup({ nav: { wakeLock: { request } } })

      h.life.dispose()
      grant(sentinel)
      await flush()

      expect(sentinel.release).toHaveBeenCalledTimes(1)
    })

    it('discards a lock granted after the page was hidden and reacquires when visible', async () => {
      const sentinels: FakeSentinel[] = []
      const grants: (() => void)[] = []

      const request = vi.fn(
        () =>
          new Promise<FakeSentinel>(resolve => {
            const sentinel = new FakeSentinel()

            sentinels.push(sentinel)
            grants.push(() => resolve(sentinel))
          })
      )

      const h = setup({ nav: { wakeLock: { request } } })

      h.doc.hide()
      grants[0]!()
      await flush()

      expect(sentinels[0]!.release).toHaveBeenCalledTimes(1)

      h.doc.show()
      await flush()

      expect(request).toHaveBeenCalledTimes(2)
    })

    it('discards a sentinel that is already released when granted', async () => {
      const stale = Object.assign(new FakeSentinel(), { released: true })
      const request = vi.fn().mockResolvedValueOnce(stale).mockResolvedValue(new FakeSentinel())
      const h = setup({ nav: { wakeLock: { request } } })

      await flush()

      expect(stale.release).toHaveBeenCalledTimes(1)

      pageShow(h.win, false)
      await flush()

      expect(request).toHaveBeenCalledTimes(2)
    })

    it('reacquires the lock on a visible pageshow', async () => {
      const { nav, request, sentinels } = withWakeLock()
      const h = setup({ nav })

      await flush()
      sentinels[0]!.dispatchEvent(new Event('release'))
      pageShow(h.win, false)
      await flush()

      expect(request).toHaveBeenCalledTimes(2)
    })

    it('works without the Wake Lock API', async () => {
      const h = setup({ nav: {} })

      h.track.fire('mute')
      await flush()

      expect(h.onPause).toHaveBeenCalledWith('track')
    })

    it('survives a refused request and tries again on the next foreground', async () => {
      const request = vi.fn().mockRejectedValueOnce(new DOMException('denied', 'NotAllowedError'))
      const sentinel = new FakeSentinel()

      request.mockResolvedValue(sentinel)

      const h = setup({ nav: { wakeLock: { request } } })

      await flush()
      h.doc.show()
      await flush()

      expect(request).toHaveBeenCalledTimes(2)
    })
  })
})
