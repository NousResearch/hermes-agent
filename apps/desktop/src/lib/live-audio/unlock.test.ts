import { describe, expect, it, vi } from 'vitest'

import { isTouchAudioDevice, type LiveAudioEnvironment, liveAudioSupport } from './secure-context'

class FakeAudioContext {
  static instances: FakeAudioContext[] = []
  static resumeResult: () => Promise<void> = () => Promise.resolve()

  readonly options: AudioContextOptions | undefined
  state: AudioContextState = 'suspended'
  resume = vi.fn(() => FakeAudioContext.resumeResult())
  suspend = vi.fn(() => Promise.resolve())

  constructor(options?: AudioContextOptions) {
    this.options = options
    FakeAudioContext.instances.push(this)
  }
}

interface FakeStream {
  stop: ReturnType<typeof vi.fn>
  stream: MediaStream
}

function fakeStream(): FakeStream {
  const stop = vi.fn()
  const stream = { getTracks: () => [{ stop }] } as unknown as MediaStream

  return { stop, stream }
}

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason: unknown) => void

  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, reject, resolve }
}

type GetUserMedia = MediaDevices['getUserMedia']

function userMedia(impl: () => Promise<MediaStream> = () => new Promise<MediaStream>(() => undefined)) {
  return vi.fn((_constraints?: MediaStreamConstraints) => impl())
}

function makeEnv(getUserMedia: GetUserMedia) {
  const env: LiveAudioEnvironment = {
    AudioContextCtor: FakeAudioContext as unknown as typeof AudioContext,
    isSecureContext: true,
    mediaDevices: { getUserMedia }
  }

  return env
}

// The shared context is module state, so every test loads a fresh copy of the modules; the error
// class comes from the same copy so instanceof checks line up.
async function loadUnlock() {
  vi.resetModules()
  FakeAudioContext.instances = []
  FakeAudioContext.resumeResult = () => Promise.resolve()

  return { ...(await import('./secure-context')), ...(await import('./unlock')) }
}

describe('liveAudioSupport', () => {
  const full: LiveAudioEnvironment = {
    AudioContextCtor: FakeAudioContext as unknown as typeof AudioContext,
    isSecureContext: true,
    mediaDevices: { getUserMedia: vi.fn() }
  }

  it('reports an insecure context before anything else', () => {
    expect(
      liveAudioSupport({ AudioContextCtor: undefined, isSecureContext: false, mediaDevices: undefined })
    ).toEqual({ ok: false, reason: 'insecure-context' })
  })

  it('reports missing mediaDevices before a missing AudioContext', () => {
    expect(
      liveAudioSupport({ AudioContextCtor: undefined, isSecureContext: true, mediaDevices: undefined })
    ).toEqual({ ok: false, reason: 'no-media-devices' })
  })

  it('reports a missing AudioContext last', () => {
    expect(liveAudioSupport({ ...full, AudioContextCtor: undefined })).toEqual({
      ok: false,
      reason: 'no-audio-context'
    })
  })

  it('is ok when everything is present', () => {
    expect(liveAudioSupport(full)).toEqual({ ok: true })
  })
})

describe('isTouchAudioDevice', () => {
  const coarse = (matches: boolean) => ({ matchMedia: () => ({ matches }) }) as unknown as Window

  it('needs both touch points and a coarse pointer', () => {
    const touch = { maxTouchPoints: 5 } as Navigator

    expect(isTouchAudioDevice(touch, coarse(true))).toBe(true)
    expect(isTouchAudioDevice(touch, coarse(false))).toBe(false)
    expect(isTouchAudioDevice({ maxTouchPoints: 0 } as Navigator, coarse(true))).toBe(false)
  })
})

describe('sharedLiveAudioContext', () => {
  it('reuses one context and recreates a closed one', async () => {
    const { sharedLiveAudioContext } = await loadUnlock()
    const env = makeEnv(userMedia())

    const first = sharedLiveAudioContext(env)
    const firstFake = first as unknown as FakeAudioContext

    expect(sharedLiveAudioContext(env)).toBe(first)
    expect(FakeAudioContext.instances).toHaveLength(1)
    expect(firstFake.options).toEqual({ latencyHint: 'interactive' })

    firstFake.state = 'closed'

    const second = sharedLiveAudioContext(env)

    expect(second).not.toBe(first)
    expect(FakeAudioContext.instances).toHaveLength(2)
  })

  it('throws a typed error without an AudioContext constructor', async () => {
    const { LiveAudioUnsupportedError, sharedLiveAudioContext } = await loadUnlock()

    expect(() =>
      sharedLiveAudioContext({ AudioContextCtor: undefined, isSecureContext: true, mediaDevices: undefined })
    ).toThrow(LiveAudioUnsupportedError)
  })
})

describe('primeLiveAudio', () => {
  it('constructs, resumes and requests the microphone before any microtask runs', async () => {
    const { LIVE_MIC_CONSTRAINTS, primeLiveAudio } = await loadUnlock()
    const getUserMedia = userMedia()

    primeLiveAudio({ env: makeEnv(getUserMedia), navigatorLike: {} })

    expect(FakeAudioContext.instances).toHaveLength(1)
    expect(FakeAudioContext.instances[0]!.resume).toHaveBeenCalledTimes(1)
    expect(getUserMedia).toHaveBeenCalledTimes(1)
    expect(getUserMedia).toHaveBeenCalledWith(LIVE_MIC_CONSTRAINTS)
  })

  it('holds getUserMedia until micReleased resolves, but still unlocks the context at once', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const { stream } = fakeStream()
    const getUserMedia = userMedia(() => Promise.resolve(stream))
    const released = deferred<void>()

    const primed = primeLiveAudio({ env: makeEnv(getUserMedia), micReleased: released.promise, navigatorLike: {} })

    expect(FakeAudioContext.instances[0]!.resume).toHaveBeenCalledTimes(1)
    expect(getUserMedia).not.toHaveBeenCalled()

    await Promise.resolve()

    expect(getUserMedia).not.toHaveBeenCalled()

    released.resolve()

    await expect(primed.microphone).resolves.toBe(stream)
    expect(getUserMedia).toHaveBeenCalledTimes(1)
  })

  it('does not request the microphone when cancelled before micReleased resolves', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const getUserMedia = userMedia(() => Promise.resolve(fakeStream().stream))
    const released = deferred<void>()

    const primed = primeLiveAudio({ env: makeEnv(getUserMedia), micReleased: released.promise, navigatorLike: {} })

    primed.cancel()
    released.resolve()

    await expect(primed.microphone).rejects.toMatchObject({ name: 'AbortError' })
    expect(getUserMedia).not.toHaveBeenCalled()
  })

  it('sets the audio session to play-and-record and restores the prior value on release', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const navigatorLike = { audioSession: { type: 'playback' } }

    const primed = primeLiveAudio({ env: makeEnv(userMedia(() => Promise.resolve(fakeStream().stream))), navigatorLike })

    expect(navigatorLike.audioSession.type).toBe('play-and-record')

    await primed.microphone
    primed.release()

    expect(navigatorLike.audioSession.type).toBe('playback')
  })

  it('restores the prior audio session on cancel', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const navigatorLike = { audioSession: { type: 'ambient' } }

    const primed = primeLiveAudio({ env: makeEnv(userMedia()), navigatorLike })

    expect(navigatorLike.audioSession.type).toBe('play-and-record')

    primed.cancel()

    expect(navigatorLike.audioSession.type).toBe('ambient')
  })

  it('works when the browser has no audioSession', async () => {
    const { primeLiveAudio } = await loadUnlock()

    const primed = primeLiveAudio({ env: makeEnv(userMedia(() => Promise.resolve(fakeStream().stream))), navigatorLike: {} })

    await primed.microphone

    expect(() => primed.release()).not.toThrow()
  })

  it('stops tracks that arrive after cancel', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const late = fakeStream()
    const pending = deferred<MediaStream>()

    const primed = primeLiveAudio({ env: makeEnv(userMedia(() => pending.promise)), navigatorLike: {} })

    primed.cancel()
    expect(late.stop).not.toHaveBeenCalled()

    pending.resolve(late.stream)

    await expect(primed.microphone).rejects.toMatchObject({ name: 'AbortError' })
    expect(late.stop).toHaveBeenCalledTimes(1)
  })

  it('stops an already-granted microphone on cancel', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const granted = fakeStream()

    const primed = primeLiveAudio({ env: makeEnv(userMedia(() => Promise.resolve(granted.stream))), navigatorLike: {} })

    await primed.microphone
    primed.cancel()

    expect(granted.stop).toHaveBeenCalledTimes(1)
  })

  it('lets exactly one caller claim, and none after cancel', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const env = makeEnv(userMedia())

    const claimed = primeLiveAudio({ env, navigatorLike: {} })

    expect(claimed.claim()).toBe(true)
    expect(claimed.claim()).toBe(false)

    const cancelled = primeLiveAudio({ env, navigatorLike: {} })

    cancelled.cancel()
    expect(cancelled.claim()).toBe(false)
  })

  it('release stops the tracks and suspends, but never closes, the shared context', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const granted = fakeStream()

    const primed = primeLiveAudio({ env: makeEnv(userMedia(() => Promise.resolve(granted.stream))), navigatorLike: {} })

    await primed.microphone
    primed.claim()
    primed.release()
    primed.release()

    const context = FakeAudioContext.instances[0]!

    expect(granted.stop).toHaveBeenCalledTimes(1)
    expect(context.suspend).toHaveBeenCalledTimes(1)
    expect(context.state).not.toBe('closed')
  })

  it('reacquireMicrophone stops the old tracks and returns a fresh stream', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const first = fakeStream()
    const second = fakeStream()
    const streams = [first.stream, second.stream]
    const getUserMedia = userMedia(() => Promise.resolve(streams.shift()!))

    const primed = primeLiveAudio({ env: makeEnv(getUserMedia), navigatorLike: {} })

    await primed.microphone

    await expect(primed.reacquireMicrophone()).resolves.toBe(second.stream)
    expect(first.stop).toHaveBeenCalledTimes(1)
    expect(second.stop).not.toHaveBeenCalled()
  })

  it('rejects reacquireMicrophone after release', async () => {
    const { primeLiveAudio } = await loadUnlock()

    const primed = primeLiveAudio({ env: makeEnv(userMedia(() => Promise.resolve(fakeStream().stream))), navigatorLike: {} })

    await primed.microphone
    primed.release()

    await expect(primed.reacquireMicrophone()).rejects.toMatchObject({ name: 'AbortError' })
  })

  it('surfaces a getUserMedia denial on the microphone promise', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const denied = new DOMException('denied', 'NotAllowedError')

    const primed = primeLiveAudio({ env: makeEnv(userMedia(() => Promise.reject(denied))), navigatorLike: {} })

    await expect(primed.microphone).rejects.toBe(denied)
  })

  it('does not leak a resume() rejection as an unhandled rejection', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const unhandled = vi.fn()

    process.on('unhandledRejection', unhandled)

    try {
      FakeAudioContext.resumeResult = () => Promise.reject(new Error('resume hung'))

      const env = makeEnv(userMedia())

      expect(() => primeLiveAudio({ env, navigatorLike: {} })).not.toThrow()

      await new Promise(resolve => setTimeout(resolve, 0))

      expect(unhandled).not.toHaveBeenCalled()
    } finally {
      process.off('unhandledRejection', unhandled)
    }
  })

  it('refuses to start without a secure context', async () => {
    const { LiveAudioUnsupportedError, primeLiveAudio } = await loadUnlock()

    expect(() => primeLiveAudio({ env: { ...makeEnv(userMedia()), isSecureContext: false }, navigatorLike: {} })).toThrow(
      LiveAudioUnsupportedError
    )
  })
})

describe('primeLiveAudio overlapping handles', () => {
  it('keeps a newer handle running and the session type intact when the older one releases', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const env = makeEnv(userMedia())
    const audioSession = { type: 'playback' }
    const navigatorLike = { audioSession }

    const older = primeLiveAudio({ env, navigatorLike })
    const newer = primeLiveAudio({ env, navigatorLike })
    const ctx = newer.context as unknown as FakeAudioContext

    older.release()

    expect(ctx.suspend).not.toHaveBeenCalled()
    expect(audioSession.type).toBe('play-and-record')

    newer.release()

    expect(ctx.suspend).toHaveBeenCalledTimes(1)
    expect(audioSession.type).toBe('playback')
  })

  it('restores the original type, not an intermediate one, when the last owner releases', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const env = makeEnv(userMedia())
    const audioSession = { type: 'ambient' }
    const navigatorLike = { audioSession }

    const first = primeLiveAudio({ env, navigatorLike })
    const second = primeLiveAudio({ env, navigatorLike })

    first.release()
    second.release()

    expect(audioSession.type).toBe('ambient')
  })

  it('treats a repeated release as a no-op that cannot steal another handle’s lease', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const env = makeEnv(userMedia())
    const audioSession = { type: 'auto' }
    const navigatorLike = { audioSession }

    const older = primeLiveAudio({ env, navigatorLike })
    const newer = primeLiveAudio({ env, navigatorLike })
    const ctx = newer.context as unknown as FakeAudioContext

    older.release()
    older.release()
    older.cancel()

    expect(ctx.suspend).not.toHaveBeenCalled()
    expect(audioSession.type).toBe('play-and-record')

    newer.release()

    expect(audioSession.type).toBe('auto')
  })
})

describe('primeLiveAudio audio session handling', () => {
  it('takes the audio session before resume() with no await in between', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const order: string[] = []
    let current = 'playback'

    const audioSession = {
      get type() {
        return current
      },
      set type(value: string) {
        order.push(`type:${value}`)
        current = value
      }
    }

    FakeAudioContext.resumeResult = () => {
      order.push('resume')

      return Promise.resolve()
    }

    primeLiveAudio({ env: makeEnv(userMedia()), navigatorLike: { audioSession } })

    expect(order).toEqual(['type:play-and-record', 'resume'])
  })

  it('keeps the lease when resume() rejects', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const audioSession = { type: 'playback' }

    FakeAudioContext.resumeResult = () => Promise.reject(new Error('resume hung'))

    primeLiveAudio({ env: makeEnv(userMedia()), navigatorLike: { audioSession } })
    await new Promise(resolve => setTimeout(resolve, 0))

    expect(audioSession.type).toBe('play-and-record')
  })

  it('survives a throwing audioSession.type getter and setter on acquire', async () => {
    const { primeLiveAudio } = await loadUnlock()

    const audioSession = {
      get type(): string {
        throw new Error('no getter')
      },
      set type(_value: string) {
        throw new Error('no setter')
      }
    }

    const primed = primeLiveAudio({ env: makeEnv(userMedia()), navigatorLike: { audioSession } })

    expect(FakeAudioContext.instances[0]!.resume).toHaveBeenCalledTimes(1)
    expect(() => primed.release()).not.toThrow()
    expect(FakeAudioContext.instances[0]!.suspend).toHaveBeenCalledTimes(1)
  })

  it('drops the session entry and still suspends when the restoring setter throws on release', async () => {
    const { primeLiveAudio } = await loadUnlock()
    let current = 'playback'
    let failWrites = false

    const audioSession = {
      get type() {
        return current
      },
      set type(value: string) {
        if (failWrites) {
          throw new Error('no setter')
        }

        current = value
      }
    }

    const env = makeEnv(userMedia())
    const first = primeLiveAudio({ env, navigatorLike: { audioSession } })
    const ctx = first.context as unknown as FakeAudioContext

    failWrites = true

    expect(() => first.release()).not.toThrow()
    expect(ctx.suspend).toHaveBeenCalledTimes(1)

    // The stranded entry would make this handle reuse the old original and skip the new capture.
    failWrites = false
    current = 'ambient'

    const second = primeLiveAudio({ env, navigatorLike: { audioSession } })

    expect(current).toBe('play-and-record')
    second.release()
    expect(current).toBe('ambient')
  })

  it('does not double-drop the context when cancel() is followed by release()', async () => {
    const { primeLiveAudio } = await loadUnlock()
    const env = makeEnv(userMedia())
    const audioSession = { type: 'auto' }
    const navigatorLike = { audioSession }

    const cancelled = primeLiveAudio({ env, navigatorLike })
    const newer = primeLiveAudio({ env, navigatorLike })
    const ctx = newer.context as unknown as FakeAudioContext

    cancelled.cancel()
    cancelled.release()

    expect(ctx.suspend).not.toHaveBeenCalled()
    expect(audioSession.type).toBe('play-and-record')

    newer.release()

    expect(ctx.suspend).toHaveBeenCalledTimes(1)
    expect(audioSession.type).toBe('auto')
  })
})

describe('primeLiveAudio lease rebinding', () => {
  async function closedThenReplaced() {
    const { primeLiveAudio, sharedLiveAudioContext } = await loadUnlock()
    const env = makeEnv(userMedia())
    const old = primeLiveAudio({ env, navigatorLike: {} })
    const oldCtx = old.context as unknown as FakeAudioContext

    oldCtx.state = 'closed'

    const replacement = sharedLiveAudioContext(env)

    return { env, old, oldCtx, primeLiveAudio, replacement }
  }

  it('suspends the replacement context when the rebound handle is the last owner', async () => {
    const { old, oldCtx, replacement } = await closedThenReplaced()

    old.rebindContext(replacement)
    old.release()

    expect(oldCtx.suspend).not.toHaveBeenCalled()
    expect((replacement as unknown as FakeAudioContext).suspend).toHaveBeenCalledTimes(1)
  })

  it('never suspends a replacement context a newer handle still holds', async () => {
    const { env, old, primeLiveAudio, replacement } = await closedThenReplaced()
    const newer = primeLiveAudio({ env, navigatorLike: {} })

    expect(newer.context).toBe(replacement)

    old.rebindContext(replacement)
    old.release()

    expect((replacement as unknown as FakeAudioContext).suspend).not.toHaveBeenCalled()

    newer.release()

    expect((replacement as unknown as FakeAudioContext).suspend).toHaveBeenCalledTimes(1)
  })
})
