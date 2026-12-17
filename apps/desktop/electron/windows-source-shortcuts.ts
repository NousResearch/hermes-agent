/**
 * Hand off the installer-created `Hermes.lnk` shortcuts after a successful Windows source -> Stable
 * bundled migration (HACORE-860).
 *
 * `scripts/install.ps1` (New-DesktopShortcuts) wrote `Hermes.lnk` into the per-user Desktop and
 * Start Menu Programs folders, targeting `<checkout>\apps\desktop\release\win-unpacked\Hermes.exe`.
 * After the switch, those entries keep launching the old source build. This
 * module touches ONLY a shortcut that is provably ours (exact installer shape pointing into the
 * migrated source root); custom shortcuts, other checkouts and anything ambiguous are left
 * untouched and logged.
 *
 * - Start Menu: the owned `Hermes.lnk` is removed. The package registers its own Start Menu entry,
 *   and the shell indexes Start Menu `.lnk` files into `shell:AppsFolder` by AUMID, so any Start
 *   Menu shortcut carrying the package AUMID shadows the real package app and turns every
 *   `shell:AppsFolder\<AUMID>` activation into an endless `explorer.exe` relaunch loop.
 * - Desktop: the owned `Hermes.lnk` is rewritten to `explorer.exe shell:AppsFolder\<AUMID>` with NO
 *   `appUserModelId`, so the wrapper never claims the package identity. No versioned WindowsApps
 *   path is written.
 */
import fs from 'node:fs'
import path from 'node:path'

import type { ShortcutDetails } from 'electron'

export const SOURCE_SHORTCUT_NAME = 'Hermes.lnk'
export const SHORTCUT_DESCRIPTION = 'Hermes Agent'

const win = path.win32

export interface PackageActivation {
  familyName: string
  appId: string
  /** Per-user Desktop folders reported by the shell (redirection-aware); optional. */
  desktopFolders?: string[]
  /** Per-user Start Menu Programs folders reported by the shell (redirection-aware); optional. */
  startMenuFolders?: string[]
}

/** Shortcut I/O shared by every hand-off that points a `Hermes.lnk` at the registered package. */
export interface ShortcutHandoffIo {
  env: NodeJS.ProcessEnv
  /** Stable icon file to point at (copied outside the versioned package); null leaves the default. */
  prepareIcon?: () => string | null
  readShortcutLink: (shortcutPath: string) => ShortcutDetails
  writeShortcutLink: (shortcutPath: string, operation: 'replace', options: ShortcutDetails) => boolean
  /** Delete one shortcut file; defaults to `fs.unlinkSync`. A missing file counts as removed. */
  removeShortcut?: (shortcutPath: string) => void
  /** Registered-package identity of the running executable; throws when it cannot be proven. */
  resolveActivation: () => Promise<PackageActivation>
}

export interface SourceShortcutRepairDeps extends ShortcutHandoffIo {
  platform: NodeJS.Platform
  /** Checkout migrated by THIS launch's successful switch; null means no shortcut changes. */
  sourceRoot: string | null
  /** Per-user Desktop folders as resolved in-process (owned shortcuts here are retargeted). */
  desktopFolders: string[]
  /** Per-user Start Menu Programs folders as resolved in-process (owned shortcuts here are removed). */
  startMenuFolders: string[]
  exists?: (candidate: string) => boolean
  log: (message: string) => void
}

export interface SourceShortcutRepairResult {
  status: 'not-applicable' | 'none' | 'repaired' | 'partial' | 'unsupported' | 'failed'
  /** Desktop shortcuts now activating the registered package. */
  retargeted: string[]
  /** Start Menu shortcuts removed (the package provides its own Start Menu entry). */
  removed: string[]
  kept: string[]
  failed: string[]
  error?: string
}

const FAMILY_NAME_RE = /^[A-Za-z0-9.-]{3,50}_[a-z0-9]{13}$/
const APP_ID_RE = /^[A-Za-z][A-Za-z0-9.]{0,63}$/
const WIN_ABS_RE = /^[A-Za-z]:\\/

export function key(value: string | undefined | null): string {
  const raw = String(value ?? '').trim()

  return raw ? win.normalize(raw).replace(/\\+$/, '').toLowerCase() : ''
}

/** Unpacked folders `install.ps1` (Confirm-DesktopArtifact) can point the shortcuts at. */
const INSTALLER_UNPACKED_DIRS = ['win-unpacked', 'win-ia32-unpacked', 'win-arm64-unpacked'] as const

/**
 * Source Desktop re-stamps the Start Menu shortcut on first run with its own
 * description and AUMID, so accept those official values alongside the
 * installer's (measured live on Windows x64).
 */
const OFFICIAL_DESCRIPTIONS = new Set(['', 'Hermes', SHORTCUT_DESCRIPTION])
const OFFICIAL_APP_USER_MODEL_IDS = new Set(['', 'com.nousresearch.hermes'])

function acceptedSourceRoot(root: string | null): string | null {
  return typeof root === 'string' && WIN_ABS_RE.test(root) ? root : null
}

/** True only for the exact shape `install.ps1` New-DesktopShortcuts wrote for *sourceRoot*. */
export function isInstallerSourceShortcut(details: ShortcutDetails, sourceRoot: string, env: NodeJS.ProcessEnv): boolean {
  return INSTALLER_UNPACKED_DIRS.some(dir =>
    matchesInstallerShape(details, win.join(sourceRoot, 'apps', 'desktop', 'release', dir), env)
  )
}

function matchesInstallerShape(details: ShortcutDetails, unpacked: string, env: NodeJS.ProcessEnv): boolean {
  const exe = win.join(unpacked, 'Hermes.exe')
  const allowedCwd = new Set(['', key(env.USERPROFILE), key(unpacked)])
  const allowedIcon = new Set(['', key(exe), key(win.join(unpacked, 'resources', 'icon.ico'))])

  // install.ps1 writes IconLocation `<icon>,0`; any other index is a user customization.
  if (details.iconIndex !== undefined && details.iconIndex !== null && details.iconIndex !== 0) {
    return false
  }

  return (
    key(details.target) === key(exe) &&
    String(details.args ?? '').trim() === '' &&
    OFFICIAL_APP_USER_MODEL_IDS.has(String(details.appUserModelId ?? '').trim()) &&
    allowedCwd.has(key(details.cwd)) &&
    allowedIcon.has(key(details.icon)) &&
    OFFICIAL_DESCRIPTIONS.has(String(details.description ?? '').trim())
  )
}

// Validate the UNC root before joining: Hermes.lnk must never become the share name.
function isUncShortcutFolder(folder: string): boolean {
  if (!folder.startsWith('\\\\')) {
    return false
  }

  const [server, share] = folder.slice(2).split('\\', 2)

  return [server, share].every(part => part && part.trim() && part !== '.' && part !== '..' && !/[/:*?"<>|]/.test(part))
}

export type ShortcutRole = 'desktop' | 'start-menu'

export interface ShortcutCandidate {
  path: string
  role: ShortcutRole
}

/** Folders by role; a path listed as Start Menu wins so a package-AUMID shortcut never lands there. */
export function shortcutCandidates(desktopFolders: readonly string[], startMenuFolders: readonly string[]): ShortcutCandidate[] {
  const seen = new Map<string, ShortcutCandidate>()

  const add = (folders: readonly string[], role: ShortcutRole) => {
    for (const folder of folders) {
      if (typeof folder === 'string' && (WIN_ABS_RE.test(folder) || isUncShortcutFolder(folder))) {
        const candidate = win.join(folder, SOURCE_SHORTCUT_NAME)
        seen.set(key(candidate), { path: candidate, role })
      }
    }
  }

  add(desktopFolders, 'desktop')
  add(startMenuFolders, 'start-menu')

  return [...seen.values()]
}

function ownedShortcuts(
  deps: SourceShortcutRepairDeps,
  sourceRoot: string,
  candidates: ShortcutCandidate[],
  kept: Set<string>
): ShortcutCandidate[] {
  const exists = deps.exists ?? fs.existsSync
  const owned: ShortcutCandidate[] = []

  for (const candidate of candidates) {
    if (!exists(candidate.path)) {
      continue
    }

    try {
      if (isInstallerSourceShortcut(deps.readShortcutLink(candidate.path), sourceRoot, deps.env)) {
        owned.push(candidate)
      } else {
        kept.add(candidate.path)
      }
    } catch {
      kept.add(candidate.path)
    }
  }

  return owned
}

/**
 * Hand off installer-created source `Hermes.lnk` shortcuts to the registered package: remove the
 * Start Menu one, retarget the Desktop one. Acts only right after this launch's
 * successful switch of *sourceRoot*, only on exact installer-shaped
 * shortcuts, and only once the running package identity is proven. A saved preference alone never
 * authorizes a change, so a later reinstall of the same checkout keeps its fresh shortcuts.
 */
export async function repairSourceDesktopShortcuts(deps: SourceShortcutRepairDeps): Promise<SourceShortcutRepairResult> {
  const result: SourceShortcutRepairResult = { status: 'not-applicable', retargeted: [], removed: [], kept: [], failed: [] }
  const sourceRoot = acceptedSourceRoot(deps.sourceRoot)

  if (deps.platform !== 'win32' || !sourceRoot) {
    return result
  }

  const kept = new Set<string>()
  const ownedInProcess = ownedShortcuts(deps, sourceRoot, shortcutCandidates(deps.desktopFolders, deps.startMenuFolders), kept)

  // Always ask the shell too: a redirected (e.g. OneDrive) Desktop or Start Menu folder the
  // in-process lookup missed may hold the only owned shortcut. This runs once, right after this
  // launch's Windows switch, so the package query is not on any repeat path.
  const systemRoot = deps.env.SystemRoot || deps.env.windir || ''
  const activation = await resolveActivationSafely(deps, systemRoot)

  if ('error' in activation) {
    if (ownedInProcess.length === 0) {
      deps.log(`[migration] no source shortcut found in known folders; shell folders unavailable (${activation.error})`)

      return { ...result, status: 'none', kept: [...kept], error: activation.error }
    }

    deps.log(
      `[migration] left source shortcut(s) unchanged; packaged activation unavailable (${activation.error}): ${ownedInProcess
        .map(candidate => candidate.path)
        .join(', ')}`
    )

    return {
      ...result,
      status: 'unsupported',
      kept: [...kept],
      failed: ownedInProcess.map(candidate => candidate.path),
      error: activation.error
    }
  }

  kept.clear()
  // Start Menu removals run before any Desktop rewrite so a package-identity wrapper can never
  // coexist with a Start Menu entry, even briefly.
  const owned = ownedShortcuts(
    deps,
    sourceRoot,
    shortcutCandidates(
      [...deps.desktopFolders, ...(activation.desktopFolders ?? [])],
      [...deps.startMenuFolders, ...(activation.startMenuFolders ?? [])]
    ),
    kept
  ).sort((a, b) => Number(a.role === 'desktop') - Number(b.role === 'desktop'))

  if (owned.length === 0) {
    result.kept = [...kept]

    return { ...result, status: 'none' }
  }

  const details = owned.some(candidate => candidate.role === 'desktop')
    ? activationShortcut(deps, activation, systemRoot)
    : null

  for (const { path: shortcut, role } of owned) {
    if (role === 'start-menu') {
      const failure = removeShortcut(deps, shortcut)

      if (failure) {
        result.failed.push(shortcut)
        deps.log(`[migration] could not remove source Start Menu shortcut ${shortcut}: ${failure}`)
      } else {
        result.removed.push(shortcut)
        deps.log(`[migration] removed source Start Menu shortcut ${shortcut}; the package provides its own Start Menu entry`)
      }

      continue
    }

    const failure = details ? retargetShortcut(deps, shortcut, details) : 'no packaged activation'

    if (failure) {
      result.failed.push(shortcut)
      deps.log(`[migration] could not retarget source shortcut ${shortcut}: ${failure}`)
    } else {
      result.retargeted.push(shortcut)
      deps.log(`[migration] retargeted source shortcut ${shortcut} to ${details?.args}`)
    }
  }

  result.kept = [...kept]

  if (result.kept.length > 0) {
    deps.log(`[migration] kept non-installer Hermes shortcut(s) unchanged: ${result.kept.join(', ')}`)
  }

  const succeeded = result.retargeted.length + result.removed.length
  result.status = result.failed.length === 0 ? 'repaired' : succeeded > 0 ? 'partial' : 'failed'

  return result
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export async function resolveActivationSafely(
  deps: ShortcutHandoffIo,
  systemRoot: string
): Promise<PackageActivation | { error: string }> {
  try {
    if (!WIN_ABS_RE.test(systemRoot)) {
      return { error: 'SystemRoot is not available' }
    }

    const activation = await deps.resolveActivation()

    if (!FAMILY_NAME_RE.test(activation.familyName) || !APP_ID_RE.test(activation.appId)) {
      return { error: 'registered package activation identity is malformed' }
    }

    return activation
  } catch (error) {
    return { error: errorText(error) }
  }
}

export function activationShortcut(
  deps: ShortcutHandoffIo,
  activation: PackageActivation,
  systemRoot: string
): ShortcutDetails & { args: string } {
  const aumid = `${activation.familyName}!${activation.appId}`
  let icon: string | null = null

  try {
    icon = deps.prepareIcon?.() ?? null
  } catch {
    icon = null
  }

  // Deliberately no appUserModelId: an explorer.exe wrapper stamped with the package AUMID can
  // shadow the real package app in shell:AppsFolder and make activation relaunch explorer forever.
  return {
    target: win.join(systemRoot, 'explorer.exe'),
    args: `shell:AppsFolder\\${aumid}`,
    description: SHORTCUT_DESCRIPTION,
    ...(deps.env.USERPROFILE ? { cwd: deps.env.USERPROFILE } : {}),
    ...(icon ? { icon, iconIndex: 0 } : {})
  }
}

/** Replace one owned shortcut and confirm it reads back as the activation; returns a failure or null. */
export function retargetShortcut(deps: ShortcutHandoffIo, shortcut: string, details: ShortcutDetails & { args: string }): string | null {
  try {
    if (!deps.writeShortcutLink(shortcut, 'replace', details)) {
      return 'writeShortcutLink returned false'
    }

    const written = deps.readShortcutLink(shortcut)

    if (key(written.target) !== key(details.target) || String(written.args ?? '').trim() !== details.args) {
      return 'shortcut did not read back as the packaged activation'
    }

    if (String(written.appUserModelId ?? '').trim() !== '') {
      return 'shortcut read back with an AppUserModelID; refusing to leave a package-shadowing wrapper'
    }

    return null
  } catch (error) {
    return errorText(error)
  }
}

/** Delete one owned Start Menu shortcut; a file that is already gone counts as removed. */
export function removeShortcut(deps: ShortcutHandoffIo, shortcut: string): string | null {
  try {
    ;(deps.removeShortcut ?? fs.unlinkSync)(shortcut)

    return null
  } catch (error) {
    if ((error as NodeJS.ErrnoException | null)?.code === 'ENOENT') {
      return null
    }

    return errorText(error)
  }
}

/** Resolve the running executable's registered package and its application id (no guessing). */
export const RESOLVE_PACKAGE_ACTIVATION_PS = String.raw`
$ErrorActionPreference='Stop'
$p=[Console]::In.ReadToEnd() | ConvertFrom-Json
$exe=[IO.Path]::GetFullPath($p.executable)
$packages=@(Get-AppxPackage | Where-Object { $_.InstallLocation -and $exe.StartsWith($_.InstallLocation.TrimEnd('\')+'\', [StringComparison]::OrdinalIgnoreCase) })
if ($packages.Count -ne 1) { throw 'Running executable is not inside exactly one registered package' }
$pkg=$packages[0]
if ($pkg.Status.ToString() -cne 'Ok') { throw 'Registered package is not healthy' }
$manifest=Get-AppxPackageManifest -Package $pkg.PackageFullName
$apps=@($manifest.Package.Applications.Application | Where-Object { [IO.Path]::GetFullPath((Join-Path $pkg.InstallLocation $_.Executable)) -ieq $exe })
if ($apps.Count -ne 1) { throw 'Running executable is not a registered package application' }
@{ familyName=$pkg.PackageFamilyName; appId=$apps[0].Id; desktopFolders=@([Environment]::GetFolderPath('Desktop')); startMenuFolders=@([Environment]::GetFolderPath('Programs')) } | ConvertTo-Json -Compress
`
