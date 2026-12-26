import fs from 'node:fs'
import path from 'node:path'

import { nativeImage, type NativeImage } from 'electron'

/**
 * Validate that a candidate app-icon file exists and decodes as an image.
 *
 * Electron's `new BrowserWindow({ icon })` and `app.dock.setIcon()` decode the
 * file synchronously on the main process and THROW when the bytes are not a
 * decodable image — `statSync().isFile()` only proves the file exists, not that
 * it decodes. A truncated or zero-byte PNG inside a packaged `app.asar` (e.g.
 * interrupted electron-builder run) therefore killed the main process inside
 * `createWindow()` and took the whole app down mid-session: the window never
 * appeared, running turns lost their renderer, and the desktop log showed
 * `Uncaught exception: Error: Failed to load image from path
 * '.../app.asar/public/apple-touch-icon.png' at createWindow`.
 *
 * This helper makes icon resolution fail-soft: a candidate that exists but does
 * not decode is skipped like a missing one, so the app falls through to the
 * next candidate (or starts with the platform default icon) instead of dying.
 * `nativeImage.createFromPath` is Electron's own decoder with the same failure
 * mode, so callers can inject a probe matching their environment; the shipped
 * probe decodes eagerly and treats a thrown error OR an empty image as invalid.
 */
export type IconProbe = (filePath: string) => boolean

/** Eager-decoding default probe: the file must decode to a non-empty image. */
export function decodingFileProbe(filePath: string): boolean {
  try {
    if (!fs.statSync(filePath).isFile()) {
      return false
    }
  } catch {
    return false
  }

  try {
    return !nativeImage.createFromPath(filePath).isEmpty()
  } catch {
    return false
  }
}

/**
 * Pick the first app-icon candidate that exists AND decodes; `undefined` when
 * none do (callers already treat a missing icon as optional — `if (icon)`).
 *
 * Pure over `(candidates, probe)` so the precedence ladder is unit-testable
 * without a running Electron app; the shipped probe injects the real decoder.
 */
export function resolveAppIcon(
  candidates: readonly string[],
  probe: IconProbe = decodingFileProbe
): string | undefined {
  for (const candidate of candidates) {
    if (probe(candidate)) {
      return candidate
    }
  }

  return undefined
}

/** Decode a validated candidate into the image a native API takes. */
export type IconDecoder = (filePath: string) => NativeImage

export interface AppIconResolver {
  /** The first candidate that exists AND decodes; resolved once per process. */
  path: () => string | undefined
  /** The decoded image for `path()`, decoded once per path and reused. */
  image: () => NativeImage | undefined
}

/**
 * Resolve and decode the app icon once for the process.
 *
 * Window factories used to hand the resolved *path* to
 * `new BrowserWindow({ icon })`, which re-reads and re-decodes the PNG on the
 * main thread for every primary, session, browser-popout and instance window.
 * Pass the returned `NativeImage` instead: the decode happens on first use and
 * later windows reuse it. `image()` is keyed by the resolved path, so a dock
 * override resolving a different file never shares the wrong bitmap.
 */
export function createAppIconResolver(
  candidates: readonly string[],
  probe: IconProbe = decodingFileProbe,
  decode: IconDecoder = filePath => nativeImage.createFromPath(filePath)
): AppIconResolver {
  let resolvedPath: string | undefined
  let probed = false
  const decoded = new Map<string, NativeImage>()

  const pathOf = (): string | undefined => {
    if (!probed) {
      resolvedPath = resolveAppIcon(candidates, probe)
      probed = true
    }

    return resolvedPath
  }

  return {
    image: () => {
      const filePath = pathOf()

      if (!filePath) {
        return undefined
      }

      const known = decoded.get(filePath)

      if (known) {
        return known
      }

      const image = decode(filePath)

      decoded.set(filePath, image)

      return image
    },
    path: pathOf
  }
}

/**
 * Build the platform-aware candidate ladder shared by every window factory.
 * Kept next to the resolver so precedence has one home; `appRoot` is injected
 * (packaged `APP_ROOT` vs dev tree) and `unpackedPathFor` maps into
 * `app.asar.unpacked` for builds that leave assets outside the archive.
 */
export function appIconCandidates(opts: {
  isWindows: boolean
  appRoot: string
  resourcesPath?: string
  unpackedPathFor: (p: string) => string
}): string[] {
  const { isWindows, appRoot, resourcesPath, unpackedPathFor } = opts

  return [
    ...(isWindows ? [path.join(resourcesPath ?? '', 'icon.ico'), path.join(appRoot, 'assets', 'icon.ico')] : []),
    // The unpacked on-disk copy first (dist/** is asarUnpack'ed), as resolveWebDist() does: statting
    // any path inside app.asar goes through Electron's asar fs.Stats shim, which emits Node's DEP0180
    // on every packaged launch (#96857). In a dev tree unpackedPathFor is the identity.
    path.join(unpackedPathFor(appRoot), 'dist', 'apple-touch-icon.png'),
    path.join(appRoot, 'public', 'apple-touch-icon.png'),
    path.join(appRoot, 'dist', 'apple-touch-icon.png')
  ]
}

/**
 * Whether to replace the macOS Dock icon at runtime with `app.dock.setIcon()`.
 *
 * A packaged `.app` already carries the Hermes icon in its bundle
 * (electron-builder `build.icon`). Overriding it with a flat PNG at runtime
 * hides that bundle icon for the life of the process, so macOS 26 can't apply
 * the Clear/Tinted Liquid Glass styles to it (#73195). Only a dev run needs the
 * override: there the bundle is the stock Electron.app and the Dock would show
 * the Electron logo.
 */
export function shouldOverrideDockIcon(opts: { platform: NodeJS.Platform; isPackaged: boolean }): boolean {
  return opts.platform === 'darwin' && !opts.isPackaged
}
