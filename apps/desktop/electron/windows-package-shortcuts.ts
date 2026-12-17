/**
 * Keep per-user `Hermes.lnk` shortcuts working across packaged (MSIX) updates on Windows (#170194).
 *
 * A package lives in `...\WindowsApps\<Name>_<Version>_<Arch>_<ResourceId>_<PublisherId>\`, and the
 * deployment service removes that directory once a newer version is registered. A `Hermes.lnk` whose
 * target is the executable inside one of those directories therefore dies on the next update (blank
 * icon, missing target), and fixing it by hand only lasts until the update after that.
 *
 * This module touches ONLY a `Hermes.lnk` that provably launches this package: its target is the
 * running executable's in-package path under a version directory of the running package's own
 * family, with no arguments. Anything else is left alone.
 *
 * - Start Menu: removed. The package registers its own Start Menu entry, and a Start Menu `.lnk`
 *   carrying the package AUMID shadows it (see windows-source-shortcuts.ts).
 * - Desktop: rewritten to `explorer.exe shell:AppsFolder\<AUMID>`, which names no version and so
 *   survives later updates.
 */
import fs from 'node:fs'
import path from 'node:path'

import type { ShortcutDetails } from 'electron'

import {
  activationShortcut,
  key,
  removeShortcut,
  resolveActivationSafely,
  retargetShortcut,
  type ShortcutCandidate,
  shortcutCandidates,
  type ShortcutHandoffIo
} from './windows-source-shortcuts'

const win = path.win32

// <Name>_<Version>_<Arch>_<ResourceId>_<PublisherId>; the resource id is usually empty.
const PACKAGE_DIR_RE = /^([A-Za-z0-9.-]{3,50})_(\d+(?:\.\d+){3})_([A-Za-z0-9]+)_([^_\\]*)_([a-z0-9]{13})$/i

export interface PackagedExecutable {
  /** `<Name>_<PublisherId>`, lower-cased for comparison. */
  family: string
  /** Lower-cased path of the executable inside its package directory. */
  relative: string
}

/** Read the package family and in-package path from an executable under `WindowsApps`; null otherwise. */
export function packagedExecutable(executable: string | undefined | null): PackagedExecutable | null {
  const parts = win.normalize(String(executable ?? '').trim()).split('\\')
  const index = parts.findIndex(part => part.toLowerCase() === 'windowsapps')
  const match = index < 0 ? null : PACKAGE_DIR_RE.exec(parts[index + 1] ?? '')
  const relative = parts.slice(index + 2).join('\\').toLowerCase()

  return match && relative ? { family: `${match[1]}_${match[5]}`.toLowerCase(), relative } : null
}

/** True when *details* launches *running*'s executable from any version directory of its own family. */
export function isPackageVersionShortcut(details: ShortcutDetails, running: PackagedExecutable): boolean {
  const target = packagedExecutable(details.target)

  return (
    target !== null &&
    target.family === running.family &&
    target.relative === running.relative &&
    String(details.args ?? '').trim() === ''
  )
}

export interface PackageShortcutRepairDeps extends ShortcutHandoffIo {
  platform: NodeJS.Platform
  /** The running executable (`process.execPath`). */
  executable: string
  desktopFolders: string[]
  startMenuFolders: string[]
  exists?: (candidate: string) => boolean
  log: (message: string) => void
}

export interface PackageShortcutRepairResult {
  status: 'not-applicable' | 'none' | 'repaired' | 'partial' | 'unsupported' | 'failed'
  retargeted: string[]
  removed: string[]
  failed: string[]
  error?: string
}

function versionShortcuts(
  deps: PackageShortcutRepairDeps,
  running: PackagedExecutable,
  candidates: ShortcutCandidate[]
): ShortcutCandidate[] {
  const exists = deps.exists ?? fs.existsSync

  return candidates.filter(candidate => {
    try {
      return exists(candidate.path) && isPackageVersionShortcut(deps.readShortcutLink(candidate.path), running)
    } catch {
      return false
    }
  })
}

/**
 * Hand version-pinned `Hermes.lnk` shortcuts off to the registered package. The package query runs
 * only when a known folder holds such a shortcut, so an ordinary launch pays for two file probes.
 */
export async function repairPackageVersionShortcuts(deps: PackageShortcutRepairDeps): Promise<PackageShortcutRepairResult> {
  const result: PackageShortcutRepairResult = { status: 'not-applicable', retargeted: [], removed: [], failed: [] }
  const running = deps.platform === 'win32' ? packagedExecutable(deps.executable) : null

  if (!running) {
    return result
  }

  const pinned = versionShortcuts(deps, running, shortcutCandidates(deps.desktopFolders, deps.startMenuFolders))

  if (pinned.length === 0) {
    return { ...result, status: 'none' }
  }

  const systemRoot = deps.env.SystemRoot || deps.env.windir || ''
  const resolved = await resolveActivationSafely(deps, systemRoot)
  // The family read from the path must be the one Windows has registered: never guess an AUMID.
  const activation =
    'error' in resolved || key(resolved.familyName) === running.family
      ? resolved
      : { error: 'registered package family differs from the running executable' }

  if ('error' in activation) {
    deps.log(
      `[shortcuts] left version-pinned shortcut(s) unchanged (${activation.error}): ${pinned.map(candidate => candidate.path).join(', ')}`
    )

    return { ...result, status: 'unsupported', failed: pinned.map(candidate => candidate.path), error: activation.error }
  }

  // Start Menu removals first, so a package-identity wrapper never coexists with a Start Menu entry.
  const ordered = versionShortcuts(
    deps,
    running,
    shortcutCandidates(
      [...deps.desktopFolders, ...(activation.desktopFolders ?? [])],
      [...deps.startMenuFolders, ...(activation.startMenuFolders ?? [])]
    )
  ).sort((a, b) => Number(a.role === 'desktop') - Number(b.role === 'desktop'))
  const details = activationShortcut(deps, activation, systemRoot)

  for (const { path: shortcut, role } of ordered) {
    const failure = role === 'start-menu' ? removeShortcut(deps, shortcut) : retargetShortcut(deps, shortcut, details)

    if (failure) {
      result.failed.push(shortcut)
      deps.log(`[shortcuts] could not hand off version-pinned shortcut ${shortcut}: ${failure}`)
    } else if (role === 'start-menu') {
      result.removed.push(shortcut)
      deps.log(`[shortcuts] removed version-pinned Start Menu shortcut ${shortcut}; the package provides its own Start Menu entry`)
    } else {
      result.retargeted.push(shortcut)
      deps.log(`[shortcuts] retargeted version-pinned shortcut ${shortcut} to ${details.args}`)
    }
  }

  const succeeded = result.retargeted.length + result.removed.length
  result.status = result.failed.length === 0 ? 'repaired' : succeeded > 0 ? 'partial' : 'failed'

  return result
}
