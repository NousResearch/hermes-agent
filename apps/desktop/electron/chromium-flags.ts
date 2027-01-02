/**
 * Persisted Chromium switches for the Desktop app: `chromium-flags.json` under
 * userData, read BEFORE app `ready` (switches only apply pre-launch).
 *
 *   { "flags": ["--disable-gpu", "--disable-gpu-compositing"] }
 *
 * The crash page writes it when the user picks "Restart with software
 * rendering", so the choice survives that relaunch and every launch after it,
 * including launches from an icon that carry no command line. Switches set by
 * hand belong in `desktop.electron_flags` (renderer-heap-flags.ts). The file is
 * never written from a renderer.
 *
 * Pure + injectable (fs passed in) so it is testable without Electron.
 */

import fs from 'node:fs'
import path from 'node:path'

import { disableGpuSwitchNeededForReason } from './linux-gpu-fallback'
import type { RecoveryActions } from './renderer-load-error-page'
import { buildDisableGpuRelaunchArgs } from './windows-stack-cookie-fallback'

export const CHROMIUM_FLAGS_FILENAME = 'chromium-flags.json'
export const SOFTWARE_RENDERING_FLAGS = ['--disable-gpu', '--disable-gpu-compositing'] as const

/** Hard cap: a runaway file cannot turn the command line into a novel. */
const MAX_FLAGS = 32

export interface ChromiumFlagsFsLike {
  readFileSync: (file: string, encoding: BufferEncoding) => string
  writeFileSync: (file: string, data: string) => void
  renameSync: (from: string, to: string) => void
  mkdirSync: (dir: string, options: { recursive: boolean }) => unknown
}

export function chromiumFlagsPath(userData: string): string {
  return path.join(userData, CHROMIUM_FLAGS_FILENAME)
}

/**
 * Keep only entries that look like a Chromium switch (`--name` or
 * `--name=value`, no whitespace or control characters). Anything else is
 * dropped rather than passed through: a typo must not become an argv entry
 * that Chromium interprets as a URL or a file path.
 */
export function sanitizeChromiumFlags(raw: unknown): string[] {
  if (!Array.isArray(raw)) {
    return []
  }

  const seen = new Set<string>()
  const flags: string[] = []

  for (const entry of raw) {
    if (typeof entry !== 'string') {
      continue
    }

    const flag = entry.trim()

    if (!/^--[A-Za-z0-9][A-Za-z0-9_-]*(=\S*)?$/.test(flag) || seen.has(flag)) {
      continue
    }

    seen.add(flag)
    flags.push(flag)

    if (flags.length >= MAX_FLAGS) {
      break
    }
  }

  return flags
}

/** Flags from `chromium-flags.json`; a missing or malformed file yields none. */
export function readChromiumFlags(userData: string, fsLike: ChromiumFlagsFsLike = fs): string[] {
  let text: string

  try {
    text = fsLike.readFileSync(chromiumFlagsPath(userData), 'utf8')
  } catch {
    return []
  }

  try {
    const parsed: unknown = JSON.parse(text)
    const flags = parsed && typeof parsed === 'object' ? (parsed as { flags?: unknown }).flags : undefined

    return sanitizeChromiumFlags(flags)
  } catch {
    return []
  }
}

/** Persist `flags` (sanitized, deduped) for every future launch. */
export function writeChromiumFlags(userData: string, flags: readonly string[], fsLike: ChromiumFlagsFsLike = fs): string[] {
  const clean = sanitizeChromiumFlags([...flags])

  fsLike.mkdirSync(userData, { recursive: true })

  // Written during a crash loop: a torn file would read as "no flags", so the
  // old or the new list must always be the one on disk.
  const target = chromiumFlagsPath(userData)
  const temp = `${target}.${process.pid}.tmp`
  fsLike.writeFileSync(temp, `${JSON.stringify({ flags: clean }, null, 2)}\n`)
  fsLike.renameSync(temp, target)

  return clean
}

/** Split `--name=value` into the pair `app.commandLine.appendSwitch` wants. */
export function splitChromiumFlag(flag: string): { name: string; value?: string } {
  const body = flag.replace(/^--/, '')
  const eq = body.indexOf('=')

  return eq === -1 ? { name: body } : { name: body.slice(0, eq), value: body.slice(eq + 1) }
}

/** True when the persisted flags (or the live argv) already turn the GPU off. */
export function hasSoftwareRenderingFlag(flags: readonly string[]): boolean {
  return flags.some(flag => splitChromiumFlag(flag).name === 'disable-gpu')
}

/** Persisted flags plus the software-rendering pair, without duplicates. */
export function withSoftwareRenderingFlags(flags: readonly string[]): string[] {
  return sanitizeChromiumFlags([...flags, ...SOFTWARE_RENDERING_FLAGS])
}

interface FlagHost {
  commandLine: { appendSwitch: (name: string, value?: string) => void }
  disableHardwareAcceleration: () => void
  getPath: (name: 'userData') => string
}

/** Software rendering for a detected remote display (or HERMES_DESKTOP_DISABLE_GPU); must run before app `ready`. */
export function applyRemoteDisplayRendering(app: Omit<FlagHost, 'getPath'>, reason: string | null): void {
  if (!reason) {
    return
  }

  app.disableHardwareAcceleration()
  // Belt-and-suspenders for X11/VNC, where the Viz compositor can still glitch
  // with only --disable-gpu: force compositing onto the CPU too.
  app.commandLine.appendSwitch('disable-gpu-compositing')

  // #97616: disableHardwareAcceleration() alone does NOT stop a GPU child
  // from spawning (it then dies error_code=1002 on AMD/Mesa). For the explicit
  // HERMES_DESKTOP_DISABLE_GPU override, fully spawn-block it. Remote-display
  // detections keep their long-standing compositing-only behavior.
  if (disableGpuSwitchNeededForReason(reason)) {
    app.commandLine.appendSwitch('disable-gpu')
  }

  console.log(
    `[hermes] remote display detected (${reason}); disabling GPU hardware acceleration to prevent flicker`
  )
}

/** Apply the saved switches; must run before app `ready`. True when they turn the GPU off. */
export function applyChromiumFlags(app: FlagHost): boolean {
  const flags = readChromiumFlags(app.getPath('userData'))
  const software = hasSoftwareRenderingFlag(flags)

  for (const flag of flags) {
    const { name, value } = splitChromiumFlag(flag)

    if (value === undefined) {
      app.commandLine.appendSwitch(name)
    } else {
      app.commandLine.appendSwitch(name, value)
    }
  }

  if (flags.length > 0) {
    console.log(`[hermes] applied Chromium flags from ${CHROMIUM_FLAGS_FILENAME}: ${flags.join(' ')}`)
  }

  if (software) {
    app.disableHardwareAcceleration()
  }

  return software
}

/** The crash page's restart buttons (renderer-load-error-page.ts). */
export function crashPageRecovery(options: {
  argv: readonly string[]
  gpuAlreadyOff: boolean
  log: (message: string) => void
  relaunch: (args: string[]) => void
  userData: string
}): RecoveryActions {
  const { argv, gpuAlreadyOff, log, userData } = options

  const relaunch = (args: string[]) => {
    log('[renderer:main] crash page: restarting Hermes')
    options.relaunch(args)
  }

  return {
    restart: () => relaunch([...argv]),
    ...(!gpuAlreadyOff && {
      softwareRendering: () => {
        let saved: string[] = []

        try {
          saved = writeChromiumFlags(userData, withSoftwareRenderingFlags(readChromiumFlags(userData)))
        } catch (error) {
          log(`[renderer:main] could not save ${CHROMIUM_FLAGS_FILENAME}: ${String(error)}`)
        }

        // The saved file applies them. On argv they would outlive it, so only when the save failed.
        relaunch(hasSoftwareRenderingFlag(saved) ? [...argv] : buildDisableGpuRelaunchArgs(argv))
      }
    })
  }
}
