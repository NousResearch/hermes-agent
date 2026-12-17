/** Regression for #170194: `Hermes.lnk` pinned to a versioned package directory dies on the next update. */
import type { ShortcutDetails } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import { type PackageShortcutRepairDeps, repairPackageVersionShortcuts } from './windows-package-shortcuts'

const FAMILY = 'NousResearch.HermesBundled_e60prshbsznhj'
const APPS = 'C:\\Program Files\\WindowsApps'
const packageExe = (version: string, name = 'NousResearch.HermesBundled') =>
  `${APPS}\\${name}_${version}_x64__e60prshbsznhj\\app\\Hermes Agent.exe`
const RUNNING = packageExe('2026.8340.2061.0')
const DESKTOP_LNK = 'C:\\Users\\u\\Desktop\\Hermes.lnk'
const PROGRAMS = 'C:\\Users\\u\\AppData\\Roaming\\Microsoft\\Windows\\Start Menu\\Programs'
const PROGRAMS_LNK = `${PROGRAMS}\\Hermes.lnk`
const ACTIVATION_ARGS = `shell:AppsFolder\\${FAMILY}!HermesBundled`

function harness(files: Record<string, ShortcutDetails>) {
  const resolve = vi.fn(async () => ({ familyName: FAMILY, appId: 'HermesBundled' }))
  const deps: PackageShortcutRepairDeps = {
    platform: 'win32',
    env: { USERPROFILE: 'C:\\Users\\u', SystemRoot: 'C:\\Windows' },
    executable: RUNNING,
    desktopFolders: ['C:\\Users\\u\\Desktop'],
    startMenuFolders: [PROGRAMS],
    exists: candidate => candidate in files,
    readShortcutLink: candidate => ({ ...files[candidate] }),
    writeShortcutLink: (candidate, _op, options) => {
      files[candidate] = { ...options }

      return true
    },
    removeShortcut: candidate => {
      delete files[candidate]
    },
    resolveActivation: resolve,
    log: () => undefined
  }

  return { deps, files, resolve }
}

describe('repairPackageVersionShortcuts', () => {
  it('leaves no shortcut naming a version directory, whichever version it was pinned to', async () => {
    // Shapes reported in #170194: the previous version on the Desktop, the package AUMID stamped on both.
    const { deps, files, resolve } = harness({
      [DESKTOP_LNK]: { target: packageExe('2026.8299.1770.0'), appUserModelId: `${FAMILY}!HermesBundled` },
      [PROGRAMS_LNK]: { target: RUNNING, appUserModelId: `${FAMILY}!HermesBundled` }
    })

    const result = await repairPackageVersionShortcuts(deps)

    expect(result).toMatchObject({ status: 'repaired', retargeted: [DESKTOP_LNK], removed: [PROGRAMS_LNK] })
    expect(PROGRAMS_LNK in files).toBe(false)
    expect(files[DESKTOP_LNK]).toMatchObject({ target: 'C:\\Windows\\explorer.exe', args: ACTIVATION_ARGS })
    expect(files[DESKTOP_LNK]).not.toHaveProperty('appUserModelId')
    expect(JSON.stringify(files)).not.toContain('WindowsApps')

    // The repaired shortcut is no longer version-pinned, so later launches do not query the package.
    expect((await repairPackageVersionShortcuts(deps)).status).toBe('none')
    expect(resolve).toHaveBeenCalledTimes(1)
  })

  it('never touches a shortcut that does not provably launch this package', async () => {
    const foreign = {
      [DESKTOP_LNK]: { target: packageExe('2026.8299.1770.0'), args: '--profile work' },
      [PROGRAMS_LNK]: { target: packageExe('2026.8299.1770.0', 'Other.Publisher') }
    }
    const { deps, files, resolve } = harness(structuredClone(foreign))

    expect((await repairPackageVersionShortcuts(deps)).status).toBe('none')
    expect(files).toEqual(foreign)
    expect(resolve).not.toHaveBeenCalled()

    // A registered family that is not the running executable's proves nothing: change nothing.
    const pinned = { [DESKTOP_LNK]: { target: packageExe('2026.8299.1770.0') } }
    const mismatch = harness(structuredClone(pinned))
    mismatch.resolve.mockResolvedValue({ familyName: 'Other.Publisher_e60prshbsznhj', appId: 'HermesBundled' })

    expect((await repairPackageVersionShortcuts(mismatch.deps)).status).toBe('unsupported')
    expect(mismatch.files).toEqual(pinned)
  })
})
