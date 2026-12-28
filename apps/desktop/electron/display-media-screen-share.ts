// Renderer screen sharing on Linux Wayland. Electron 44 has no native
// `getDisplayMedia` system picker outside macOS, so the only supported route
// is desktopCapturer's PipeWire portal. That route opens the desktop portal's
// picker and resolves one source only after a person chooses it; this module
// never chooses from the returned list. Every uncertainty is a denial.

import type {
  DesktopCapturerSource,
  DisplayMediaRequestHandlerHandlerRequest,
  Session
} from 'electron'

import { linuxOzoneBackend } from './hud-windowing'

/** How long the portal picker may remain unanswered before denying. */
export const SCREEN_SHARE_PICKER_TIMEOUT_MS = 120_000

export interface TrustedMainFrame {
  url: string
  isDestroyed(): boolean
}

export interface TrustedMainWindow {
  isDestroyed(): boolean
  webContents: {
    isDestroyed(): boolean
    mainFrame: TrustedMainFrame
  }
}

export interface DisplayCaptureRuntime {
  platform: NodeJS.Platform
  env: NodeJS.ProcessEnv
  argv: readonly string[]
}

export interface DisplayCaptureGetSourcesOptions {
  types: ['screen']
  thumbnailSize: { width: 0; height: 0 }
}

export type DisplayCaptureGetSources = (
  options: DisplayCaptureGetSourcesOptions
) => Promise<readonly DesktopCapturerSource[]>

export interface InstallDisplayMediaScreenShareOptions {
  session: Pick<Session, 'setDisplayMediaRequestHandler'>
  getMainWindow: () => TrustedMainWindow | null
  rendererUrl: string
  getSources: DisplayCaptureGetSources
  /** Production defaults to this process; tests pin the host facts. */
  runtime?: DisplayCaptureRuntime
}

function isTrustedRenderer(frameUrl: string, securityOrigin: string, rendererUrl: string): boolean {
  try {
    const expected = new URL(rendererUrl)
    const actual = new URL(frameUrl)

    if (expected.protocol === 'file:') {
      // Electron 44 reports file:/// on Wayland. Match only the root origin, never a file prefix.
      return (
        actual.protocol === 'file:' &&
        actual.host === '' &&
        actual.pathname === expected.pathname &&
        (securityOrigin === 'file://' || securityOrigin === 'file:///')
      )
    }

    if (expected.protocol !== 'http:' && expected.protocol !== 'https:') {
      return false
    }

    return actual.origin === expected.origin && securityOrigin === expected.origin
  } catch {
    return false
  }
}

function isTrustedRequest(
  request: DisplayMediaRequestHandlerHandlerRequest,
  mainWindow: TrustedMainWindow | null,
  rendererUrl: string
): boolean {
  if (
    !request.userGesture ||
    !request.videoRequested ||
    request.audioRequested ||
    !request.frame ||
    !mainWindow ||
    mainWindow.isDestroyed() ||
    mainWindow.webContents.isDestroyed()
  ) {
    return false
  }

  const frame = request.frame

  return (
    frame === mainWindow.webContents.mainFrame &&
    !frame.isDestroyed() &&
    isTrustedRenderer(frame.url, request.securityOrigin, rendererUrl)
  )
}

/**
 * Gate renderer getDisplayMedia on the primary window's trusted desktop.
 *
 * Installs nothing outside Linux. On Linux the handler denies unless this is a
 * Wayland session and the request is a user-gesture video-only capture from
 * the primary window's main frame. The explicit opt-in is the person choosing
 * a source in the system's own picker. The picker must return exactly one
 * source; empty or multiple results are denials.
 */
export function installDisplayMediaScreenShare({
  session,
  getMainWindow,
  rendererUrl,
  getSources,
  runtime = { platform: process.platform, env: process.env, argv: process.argv }
}: InstallDisplayMediaScreenShareOptions): void {
  if (runtime.platform !== 'linux') {
    return
  }

  let pickerOpen = false

  session.setDisplayMediaRequestHandler((request, callback) => {
    const trusted = () => isTrustedRequest(request, getMainWindow(), rendererUrl)

    if (pickerOpen || linuxOzoneBackend(runtime.env, runtime.argv) !== 'wayland' || !trusted()) {
      callback(null)

      return
    }

    pickerOpen = true
    let settled = false
    const finish = (streams: { video: DesktopCapturerSource } | null) => {
      if (settled) {
        return
      }
      settled = true
      pickerOpen = false
      clearTimeout(timer)
      callback(streams)
    }
    const fail = () => finish(null)
    const timer = setTimeout(fail, SCREEN_SHARE_PICKER_TIMEOUT_MS)

    let requested: Promise<readonly DesktopCapturerSource[]>
    try {
      requested = getSources({ types: ['screen'], thumbnailSize: { height: 0, width: 0 } })
    } catch {
      fail()

      return
    }

    Promise.resolve(requested)
      .then(sources => {
        // Empty means cancellation. More than one means no portal selection
        // happened (for example an X11 fallback), so never pick one.
        const only = sources.length === 1 ? sources[0] : undefined

        if (!only?.id || !trusted()) {
          fail()

          return
        }

        finish({ video: only })
      })
      .catch(fail)
  })
}
