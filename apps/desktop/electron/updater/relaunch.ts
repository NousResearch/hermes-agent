// Electron userData isolates installations that share HERMES_HOME.
// The marker survives a package swap and records the version that started it.
// The separate waiter owns automatic relaunch. Cancelling an update stops
// that waiter and removes its marker, including when startup stays manual.

import * as fs from 'node:fs'
import * as path from 'node:path'

import type { App, BrowserWindow, Dialog, MessageBoxOptions } from 'electron'

import { ROLLED_BACK_LAUNCH } from '../relaunch-target'

import type { RelaunchWaiterHandle } from './relaunch-waiter'

export interface PendingRelaunchMarker {
  schemaVersion: 1
  /** Exact verified macOS build, including canary metadata. */
  targetVersion?: string
  /** Version of the app that wrote the marker (pre-update). */
  fromVersion: string
  /** Wall-clock ms when the update was triggered. */
  startedAt: number
}

const MARKER_FILENAME = 'pending-update-relaunch.json'

function markerPath(app: Pick<App, 'getPath'>): string {
  return path.join(app.getPath('userData'), MARKER_FILENAME)
}

/** Pure: the filename constant, for tests. */
export const PENDING_RELAUNCH_FILENAME = MARKER_FILENAME

/**
 * Register the one-shot post-update relaunch marker. Best-effort — a failure
 * to write never blocks the update; relaunch just stays manual.
 */
export function writePendingRelaunch(
  app: Pick<App, 'getPath'>,
  fromVersion: string,
  writeFile: (file: string, contents: string) => void = (f: string, c: string): void => fs.writeFileSync(f, c),
  targetVersion?: string
): boolean {
  try {
    const marker: PendingRelaunchMarker = { schemaVersion: 1, fromVersion, targetVersion, startedAt: Date.now() }
    writeFile(markerPath(app), JSON.stringify(marker))

    return true
  } catch {
    return false
  }
}

export interface UpdateRelaunchDeps {
  /** Return a ready waiter, or no handle after a safely stopped failure. */
  relaunch: () => RelaunchWaiterHandle | undefined | Promise<RelaunchWaiterHandle | undefined>
}

export interface RelaunchRegistration {
  automatic: boolean
  cancel: () => Promise<void>
}

/** Marker failure permits an update, but failed waiter cleanup must abort it. */
export async function registerUpdateRelaunch(
  app: Pick<App, 'getPath'>,
  fromVersion: string,
  deps: UpdateRelaunchDeps,
  writeFile: (file: string, contents: string) => void = (f: string, c: string): void => fs.writeFileSync(f, c)
): Promise<RelaunchRegistration> {
  const ownsMarker: boolean = writePendingRelaunch(app, fromVersion, writeFile)

  const removeMarker = (): void => {
    if (!ownsMarker) {
      return
    }

    try {
      fs.unlinkSync(markerPath(app))
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
        throw error
      }
    }
  }

  let waiter: RelaunchWaiterHandle | undefined

  try {
    waiter = await deps.relaunch()
  } catch (error) {
    try {
      removeMarker()
    } catch (cleanupError) {
      throw new AggregateError([error, cleanupError], 'Relaunch registration cleanup failed', { cause: error })
    }

    throw error
  }

  let cancellation: Promise<void> | undefined

  return {
    automatic: waiter !== undefined,
    cancel: () => {
      cancellation ??= (async () => {
        const errors: unknown[] = []

        try {
          await waiter?.cancel()
        } catch (error) {
          errors.push(error)
        }

        try {
          removeMarker()
        } catch (error) {
          errors.push(error)
        }

        if (errors.length) {
          throw new AggregateError(errors, 'Relaunch cancellation failed')
        }
      })()

      return cancellation
    }
  }
}

export interface ConsumedRelaunch {
  /** True when this launch IS the post-update relaunch (new version). */
  wasUpdateRelaunch: boolean
  failedTarget?: string
  /** The version the update started from, when the marker was present. */
  fromVersion?: string
}

/** On Linux a box opened before the main window has no parent, so that window then covers it. */
function firstShownWindow(app: Pick<App, 'once'>): Promise<BrowserWindow> {
  return new Promise(resolve => {
    app.once('browser-window-created', (_event, window) => window.once('show', () => resolve(window)))
  })
}

/** The install can fail after the previous process has exited. Never block startup. */
export async function reportFailedUpdate(
  app: Pick<App, 'getVersion' | 'once'>,
  target: string,
  dialog: Pick<Dialog, 'showMessageBox'>,
  openUpdates: () => void,
  offers: { holdFailedStart: (version: string) => void },
  log: (message: string) => void
): Promise<void> {
  const current = app.getVersion()
  const linux = process.platform === 'linux'
  log(`[updates] install did not land: ${current} -> ${target}`)

  // The supervisor also puts the old AppImage back when the user ended the new one's start: not a failure.
  if (linux && !ROLLED_BACK_LAUNCH) {
    return
  }

  try {
    const options: MessageBoxOptions = {
      type: 'warning',
      message: 'Hermes didn’t finish updating',
      detail: linux
        ? `Hermes ${target} did not start, so the previous version, ${current}, is back. Your chats and settings were not changed. Open Updates to try again, or keep using this version until a newer one is out.`
        : `You’re still running ${current}. Open Updates to try again. If it keeps failing, download the latest disk image from the official Hermes site and reinstall the app.`,
      buttons: ['Open Updates', 'Not Now'],
      cancelId: 1
    }

    if (linux) {
      offers.holdFailedStart(target)
    }

    const { response } = linux
      ? await dialog.showMessageBox(await firstShownWindow(app), options)
      : await dialog.showMessageBox(options)

    if (response === 0) {
      openUpdates()
    }
  } catch (error) {
    log(`[updates] Could not show update warning: ${error}`)
  }
}

export interface RelaunchFsDeps {
  existsSync?: (file: string) => boolean
  readFileSync?: (file: string) => string
  unlinkSync?: (file: string) => void
}

/**
 * First-run hook: detect + consume the pending-relaunch marker. Returns
 * wasUpdateRelaunch=true only when the CURRENT version differs from the
 * marker's fromVersion — the same version means the update never landed
 * (cancelled/failed OS install). Only a known, distinct target warrants a warning.
 */
export function consumePendingRelaunch(
  app: Pick<App, 'getPath'>,
  currentVersion: string,
  deps: RelaunchFsDeps = {}
): ConsumedRelaunch {
  const existsSync = deps.existsSync ?? ((file: string) => fs.existsSync(file))
  const readFileSync = deps.readFileSync ?? ((file: string) => fs.readFileSync(file, 'utf8'))
  const unlinkSync = deps.unlinkSync ?? ((file: string) => fs.unlinkSync(file))

  const file: string = markerPath(app)

  if (!existsSync(file)) {
    return { wasUpdateRelaunch: false }
  }

  let fromVersion: string | undefined
  let targetVersion: string | undefined

  try {
    const raw = JSON.parse(readFileSync(file)) as PendingRelaunchMarker
    fromVersion = typeof raw.fromVersion === 'string' ? raw.fromVersion : undefined

    if (raw.schemaVersion === 1 && typeof raw.targetVersion === 'string' && raw.targetVersion) {
      targetVersion = raw.targetVersion
    }
  } catch {
    fromVersion = undefined
  }

  // Consume unconditionally — the marker is one-shot.
  try {
    unlinkSync(file)
  } catch {
    // Only the launch that consumes the marker may show the warning.
    if (targetVersion) {
      return { wasUpdateRelaunch: false }
    }
  }

  if (targetVersion && fromVersion) {
    if (currentVersion === fromVersion && targetVersion !== fromVersion) {
      return { wasUpdateRelaunch: false, fromVersion, failedTarget: targetVersion }
    }

    return { wasUpdateRelaunch: currentVersion === targetVersion && currentVersion !== fromVersion, fromVersion }
  }

  return { wasUpdateRelaunch: fromVersion !== undefined && fromVersion !== currentVersion, fromVersion }
}
