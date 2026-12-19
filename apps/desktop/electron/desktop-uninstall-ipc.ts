import path from 'node:path'

import type { DesktopUninstallIpcDeps } from './desktop-uninstall'
import { ownAppImage } from './relaunch-target'

/**
 * Resolve the on-disk app bundle/dir to remove for the running desktop app,
 * given the path to the running executable (`process.execPath`) and platform.
 *
 *   macOS:   …/Hermes.app/Contents/MacOS/Hermes  → …/Hermes.app
 *   Windows: …\Hermes\Hermes.exe                 → …\Hermes  (install dir)
 *   Linux:   AppImage → APPIMAGE when we run from it; unpacked → the *-unpacked dir
 *
 * Returns null when we can't confidently identify a removable bundle (e.g.
 * running from a dev checkout, or a system-package install we must not rmtree).
 */
export function resolveRemovableAppPath(
  execPath: unknown,
  platform: unknown,
  env: Record<string, string | undefined> = {}
): string | null {
  const exe = String(execPath || '')

  if (!exe) {
    return null
  }

  // Use the path flavor that matches the TARGET platform, not the host running
  // this code — so the Windows branch parses backslash paths correctly even
  // when these pure helpers are unit-tested on Linux/macOS CI.
  const p = platform === 'win32' ? path.win32 : path.posix

  if (platform === 'darwin') {
    // …/Hermes.app/Contents/MacOS/Hermes → strip 3 segments to the .app
    const macOsDir = p.dirname(exe) // …/Contents/MacOS
    const contents = p.dirname(macOsDir) // …/Contents
    const appBundle = p.dirname(contents) // …/Hermes.app

    if (appBundle.endsWith('.app')) {
      return appBundle
    }

    return null
  }

  if (platform === 'win32') {
    // NSIS per-user installs Hermes.exe directly in the install dir.
    const dir = p.dirname(exe)

    if (/[\\/]Hermes$/i.test(dir) || /[\\/]hermes-desktop$/i.test(dir)) {
      return dir
    }

    return null
  }

  // Linux: an AppImage exposes its own path via APPIMAGE, but only trust it
  // when this executable runs from that image (it leaks from AppImage parents).
  const appImage = ownAppImage(exe, env)

  if (appImage) {
    return appImage
  }

  // Unpacked electron-builder tree: …/linux-unpacked/hermes
  const dir = p.dirname(exe)

  if (/-unpacked$/.test(dir)) {
    return dir
  }

  return null
}

type LazyHandler = (event: unknown, payload?: unknown) => Promise<unknown>

const UNINSTALL_CHANNELS = [
  'hermes:uninstall:summary',
  'hermes:uninstall:openAppsSettings',
  'hermes:uninstall:run'
] as const

/**
 * Registers the three `hermes:uninstall:*` IPC channels eagerly while deferring
 * the `./desktop-uninstall` implementation module until first invoke.
 */
export function registerLazyDesktopUninstallIpc(deps: DesktopUninstallIpcDeps): void {
  let handlersPromise: Promise<Map<string, LazyHandler>> | null = null

  const loadHandlers = () => {
    handlersPromise ??= import('./desktop-uninstall').then(({ registerDesktopUninstallIpc }) => {
      const handlers = new Map<string, LazyHandler>()

      registerDesktopUninstallIpc({
        ...deps,
        ipcMain: {
          handle(channel, handler) {
            handlers.set(channel, handler)
          }
        }
      })

      return handlers
    })

    return handlersPromise
  }

  for (const channel of UNINSTALL_CHANNELS) {
    deps.ipcMain.handle(channel, async (event, payload) => {
      const handlers = await loadHandlers()
      const handler = handlers.get(channel)

      if (!handler) {
        throw new Error(`Missing uninstall handler for ${channel}`)
      }

      return handler(event, payload)
    })
  }
}
