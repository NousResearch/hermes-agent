import type { DesktopCapturerSource, DisplayMediaRequestHandlerHandlerRequest, Session } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import { installDisplayMediaScreenShare, type TrustedMainWindow } from './display-media-screen-share'

type RequestHandler = (
  request: DisplayMediaRequestHandlerHandlerRequest,
  callback: (streams: { video: DesktopCapturerSource } | null) => void
) => void

const rendererUrl = 'file:///opt/hermes/resources/index.html'
const waylandEnv = { XDG_SESSION_TYPE: 'wayland', WAYLAND_DISPLAY: 'wayland-0' }
const source = { id: 'screen:0:0', name: 'Entire Screen' } as DesktopCapturerSource

interface TestWindow extends TrustedMainWindow {
  destroyed: boolean
  webContents: TrustedMainWindow['webContents'] & { destroyed: boolean }
}

function makeFrame(url = rendererUrl): { destroyed: boolean; isDestroyed(): boolean; url: string } {
  return {
    url,
    destroyed: false,
    isDestroyed() {
      return this.destroyed
    }
  }
}

function makeHarness(options: {
  env?: NodeJS.ProcessEnv
  argv?: string[]
  platform?: NodeJS.Platform
  getSources?: () => Promise<DesktopCapturerSource[]>
  url?: string
} = {}) {
  const frame = makeFrame(options.url ?? rendererUrl)
  const webContents = {
    destroyed: false,
    isDestroyed() {
      return this.destroyed
    },
    mainFrame: frame
  }
  const window: TestWindow = {
    destroyed: false,
    isDestroyed() {
      return this.destroyed
    },
    webContents
  }
  let request: RequestHandler | undefined
  const session = {
    setDisplayMediaRequestHandler: vi.fn((handler: RequestHandler) => (request = handler))
  } as unknown as Session
  const getSources = vi.fn(options.getSources ?? (async () => [source]))

  installDisplayMediaScreenShare({
    getMainWindow: () => window,
    getSources,
    rendererUrl,
    runtime: {
      platform: options.platform ?? 'linux',
      env: options.env ?? waylandEnv,
      argv: options.argv ?? []
    },
    session
  })

  const ask = (
    details: Partial<DisplayMediaRequestHandlerHandlerRequest> = {}
  ): Promise<{ video: DesktopCapturerSource } | null> =>
    new Promise(resolve => {
      request?.(
        {
          audioRequested: false,
          frame: frame as never,
          securityOrigin: 'file://',
          userGesture: true,
          videoRequested: true,
          ...details
        },
        resolve
      )
    })

  return { ask, frame, getSources, request, session, webContents, window }
}

describe('installDisplayMediaScreenShare', () => {
  it('does not replace the display-media handler on other platforms', () => {
    for (const platform of ['darwin', 'win32'] as const) {
      const { session } = makeHarness({ platform })
      expect(session.setDisplayMediaRequestHandler).not.toHaveBeenCalled()
    }
  })

  it.each([
    ['X11', {}, []],
    ['native X11 under a Wayland session', { XDG_SESSION_TYPE: 'wayland' }, ['--ozone-platform=x11']]
  ])('fails closed on %s', async (_label, env, argv) => {
    const { ask, getSources } = makeHarness({ argv, env })
    expect(await ask()).toBeNull()
    expect(getSources).not.toHaveBeenCalled()
  })

  it('denies frames that are not the trusted main desktop', async () => {
    const cases: Array<Partial<DisplayMediaRequestHandlerHandlerRequest>> = [
      { frame: null },
      { frame: makeFrame('https://remote.example/') as never },
      { frame: makeFrame('file:///opt/hermes/resources/other.html') as never },
      { securityOrigin: 'https://remote.example' },
      { userGesture: false },
      { audioRequested: true },
      { videoRequested: false }
    ]

    for (const details of cases) {
      const { ask, getSources } = makeHarness()
      expect(await ask(details)).toBeNull()
      expect(getSources).not.toHaveBeenCalled()
    }
  })

  it('accepts the Electron 44 file origin but not arbitrary file URLs', async () => {
    const { ask, getSources } = makeHarness()
    expect(await ask({ securityOrigin: 'file:///other.html' })).toBeNull()
    expect(await ask({ securityOrigin: 'file:///' })).toEqual({ video: source })
    expect(getSources).toHaveBeenCalledTimes(1)
  })

  it('denies a guest frame even when it carries the trusted URL', async () => {
    const { ask, getSources } = makeHarness()
    const guest = makeFrame()
    expect(await ask({ frame: guest as never })).toBeNull()
    expect(getSources).not.toHaveBeenCalled()
  })

  it('opens the screen picker only after a trusted user gesture and grants the chosen source', async () => {
    const { ask, getSources } = makeHarness()
    expect(await ask()).toEqual({ video: source })
    expect(getSources).toHaveBeenCalledTimes(1)
    expect(getSources).toHaveBeenCalledWith({ types: ['screen'], thumbnailSize: { width: 0, height: 0 } })
  })

  it.each([
    ['cancelled', () => Promise.reject(new Error('cancelled'))],
    ['empty', async () => []],
    ['ambiguous', async () => [source, { ...source, id: 'screen:1:0' }]],
    ['missing id', async () => [{ ...source, id: '' }]]
  ])('denies when the picker result is %s', async (_label, picker) => {
    const { ask } = makeHarness({ getSources: picker })
    expect(await ask()).toBeNull()
  })

  it('denies a second request while a picker is open, then allows a new request after cancellation', async () => {
    let finish!: (sources: DesktopCapturerSource[]) => void
    const getSources = vi
      .fn<() => Promise<DesktopCapturerSource[]>>()
      .mockImplementationOnce(() => new Promise(resolve => (finish = resolve)))
      .mockResolvedValueOnce([source])
    const { ask } = makeHarness({ getSources })

    const first = ask()
    expect(await ask()).toBeNull()
    expect(getSources).toHaveBeenCalledTimes(1)
    finish([])
    expect(await first).toBeNull()
    expect(await ask()).toEqual({ video: source })
  })

  it('fails closed if the picker never answers, and unlocks later requests', async () => {
    vi.useFakeTimers()
    try {
      const getSources = vi
        .fn<() => Promise<DesktopCapturerSource[]>>()
        .mockImplementationOnce(() => new Promise(() => undefined))
        .mockResolvedValueOnce([source])
      const harness = makeHarness({ getSources })
      const pending = harness.ask()
      await vi.advanceTimersByTimeAsync(120_000)
      expect(await pending).toBeNull()
      expect(await harness.ask()).toEqual({ video: source })
    } finally {
      vi.useRealTimers()
    }
  })

  it('does not grant to a frame that was destroyed or navigated while the picker was open', async () => {
    for (const change of ['destroyed', 'navigated', 'window'] as const) {
      let finish!: (sources: DesktopCapturerSource[]) => void
      const getSources = () => new Promise<DesktopCapturerSource[]>(resolve => (finish = resolve))
      const harness = makeHarness({ getSources })
      const pending = harness.ask()
      if (change === 'destroyed') {
        harness.frame.destroyed = true
      } else if (change === 'navigated') {
        harness.frame.url = 'https://remote.example/'
      } else {
        harness.window.destroyed = true
      }
      finish([source])
      expect(await pending).toBeNull()
    }
  })
})
