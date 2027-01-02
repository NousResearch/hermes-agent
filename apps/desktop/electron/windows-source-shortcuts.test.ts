import fs from 'node:fs'

import type { ShortcutDetails } from 'electron'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type BundleLaunchGuardsDeps, scheduleSourceShortcutRepair } from './bundle-launch-handoff'
import type { SourceMigrationGuardResult } from './source-migration-guard'
import {
  isInstallerSourceShortcut,
  repairSourceDesktopShortcuts,
  type SourceShortcutRepairDeps
} from './windows-source-shortcuts'

const ROOT = 'C:\\Users\\u\\AppData\\Local\\hermes\\hermes-agent'
const UNPACKED = `${ROOT}\\apps\\desktop\\release\\win-unpacked`
const EXE = `${UNPACKED}\\Hermes.exe`
const DESKTOP = 'C:\\Users\\u\\Desktop'
const PROGRAMS = 'C:\\Users\\u\\AppData\\Roaming\\Microsoft\\Windows\\Start Menu\\Programs'
const ENV = { USERPROFILE: 'C:\\Users\\u', SystemRoot: 'C:\\Windows' }
const FAMILY = 'NousResearch.HermesBundled_e60prshbsznhj'
const ACTIVATION_ARGS = `shell:AppsFolder\\${FAMILY}!HermesBundled`

vi.mock('./updater/channel-native', () => ({
  runChannelPowerShell: vi.fn(async () => ({ stdout: JSON.stringify({ familyName: FAMILY, appId: 'HermesBundled' }) }))
}))

// Exact shapes measured on the switched-over VM (Desktop uses %USERPROFILE%, Start Menu the exe dir).
const desktopShortcut = (): ShortcutDetails => ({
  target: EXE,
  args: '',
  cwd: ENV.USERPROFILE,
  description: 'Hermes Agent'
})
const programsShortcut = (): ShortcutDetails => ({
  target: EXE,
  args: '',
  cwd: UNPACKED,
  icon: `${UNPACKED}\\resources\\icon.ico`
})

function harness(
  files: Record<string, ShortcutDetails>,
  overrides: Partial<SourceShortcutRepairDeps> = {}
): {
  deps: SourceShortcutRepairDeps
  files: Record<string, ShortcutDetails>
  logs: string[]
  resolve: ReturnType<typeof vi.fn>
  writes: string[]
} {
  const logs: string[] = []
  const writes: string[] = []
  const resolve = vi.fn(async () => ({
    familyName: FAMILY,
    appId: 'HermesBundled',
    desktopFolders: [DESKTOP],
    startMenuFolders: [PROGRAMS]
  }))

  const deps: SourceShortcutRepairDeps = {
    platform: 'win32',
    env: ENV,
    sourceRoot: ROOT,
    desktopFolders: [DESKTOP],
    startMenuFolders: [PROGRAMS],
    prepareIcon: () => 'C:\\Users\\u\\AppData\\Roaming\\Hermes\\Hermes.ico',
    exists: candidate => candidate in files,
    readShortcutLink: candidate => {
      if (!(candidate in files)) {
        throw new Error('missing')
      }

      return { ...files[candidate] }
    },
    writeShortcutLink: (candidate, _op, options) => {
      writes.push(candidate)
      files[candidate] = { ...options }

      return true
    },
    removeShortcut: candidate => {
      if (!(candidate in files)) {
        throw Object.assign(new Error('ENOENT: no such file'), { code: 'ENOENT' })
      }

      delete files[candidate]
    },
    resolveActivation: resolve,
    log: message => logs.push(message),
    ...overrides
  }

  return { deps, files, logs, resolve, writes }
}

describe('isInstallerSourceShortcut', () => {
  it('accepts both measured installer shapes', () => {
    expect(isInstallerSourceShortcut(desktopShortcut(), ROOT, ENV)).toBe(true)
    expect(isInstallerSourceShortcut(programsShortcut(), ROOT, ENV)).toBe(true)
  })

  it('accepts the Start Menu shape source Desktop re-stamps on first run (measured live)', () => {
    const stamped: ShortcutDetails = {
      target: EXE,
      args: '',
      cwd: UNPACKED,
      description: 'Hermes',
      icon: '',
      iconIndex: 0,
      appUserModelId: 'com.nousresearch.hermes'
    }

    expect(isInstallerSourceShortcut(stamped, ROOT, ENV)).toBe(true)
    expect(isInstallerSourceShortcut({ ...stamped, appUserModelId: 'com.example.custom' }, ROOT, ENV)).toBe(false)
    expect(isInstallerSourceShortcut({ ...stamped, description: 'My Hermes' }, ROOT, ENV)).toBe(false)
    expect(isInstallerSourceShortcut({ ...stamped, args: '--profile work' }, ROOT, ENV)).toBe(false)
    expect(
      isInstallerSourceShortcut(
        { ...stamped, target: 'D:\\dev\\hermes-agent\\apps\\desktop\\release\\win-unpacked\\Hermes.exe' },
        ROOT,
        ENV
      )
    ).toBe(false)
  })

  it('rejects custom arguments, other checkouts, foreign descriptions and AUMIDs', () => {
    expect(isInstallerSourceShortcut({ ...desktopShortcut(), args: '--profile work' }, ROOT, ENV)).toBe(false)
    expect(
      isInstallerSourceShortcut(
        { ...desktopShortcut(), target: 'D:\\dev\\hermes-agent\\apps\\desktop\\release\\win-unpacked\\Hermes.exe' },
        ROOT,
        ENV
      )
    ).toBe(false)
    expect(isInstallerSourceShortcut({ ...desktopShortcut(), description: 'My Hermes' }, ROOT, ENV)).toBe(false)
    expect(isInstallerSourceShortcut({ ...desktopShortcut(), appUserModelId: 'x!y' }, ROOT, ENV)).toBe(false)
    expect(isInstallerSourceShortcut({ ...desktopShortcut(), cwd: 'C:\\work' }, ROOT, ENV)).toBe(false)
    expect(isInstallerSourceShortcut({ ...desktopShortcut(), icon: 'C:\\icons\\custom.ico' }, ROOT, ENV)).toBe(false)
  })

  it('accepts the ia32 and ARM64 unpacked folders install.ps1 can target, and nothing else', () => {
    for (const dir of ['win-ia32-unpacked', 'win-arm64-unpacked']) {
      const unpacked = `${ROOT}\\apps\\desktop\\release\\${dir}`
      const exe = `${unpacked}\\Hermes.exe`

      expect(isInstallerSourceShortcut({ ...desktopShortcut(), target: exe }, ROOT, ENV)).toBe(true)
      expect(
        isInstallerSourceShortcut(
          { target: exe, args: '', cwd: unpacked, icon: `${unpacked}\\resources\\icon.ico` },
          ROOT,
          ENV
        )
      ).toBe(true)
      // Mixed layouts (icon/cwd from another arch folder) are not installer-made.
      expect(
        isInstallerSourceShortcut(
          { target: exe, args: '', cwd: UNPACKED, icon: `${UNPACKED}\\resources\\icon.ico` },
          ROOT,
          ENV
        )
      ).toBe(false)
    }

    for (const dir of ['win-x64-unpacked', 'win-arm64', 'win-arm64-unpacked-old', 'mac-arm64', 'win']) {
      const exe = `${ROOT}\\apps\\desktop\\release\\${dir}\\Hermes.exe`

      expect(isInstallerSourceShortcut({ ...desktopShortcut(), target: exe }, ROOT, ENV)).toBe(false)
    }
  })
})

const DESKTOP_LNK = `${DESKTOP}\\Hermes.lnk`
const PROGRAMS_LNK = `${PROGRAMS}\\Hermes.lnk`

describe('repairSourceDesktopShortcuts', () => {
  it('removes the owned Start Menu shortcut and retargets the owned Desktop one (no versioned path)', async () => {
    const h = harness({ [DESKTOP_LNK]: desktopShortcut(), [PROGRAMS_LNK]: programsShortcut() })
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result.status).toBe('repaired')
    expect(result.retargeted).toEqual([DESKTOP_LNK])
    expect(result.removed).toEqual([PROGRAMS_LNK])
    expect(result.failed).toEqual([])
    expect(PROGRAMS_LNK in h.files).toBe(false)
    // The Start Menu shortcut is never rewritten, only removed.
    expect(h.writes).toEqual([DESKTOP_LNK])
    expect(h.files[DESKTOP_LNK]).toEqual({
      target: 'C:\\Windows\\explorer.exe',
      args: ACTIVATION_ARGS,
      cwd: ENV.USERPROFILE,
      description: 'Hermes Agent',
      icon: 'C:\\Users\\u\\AppData\\Roaming\\Hermes\\Hermes.ico',
      iconIndex: 0
    })
    expect(JSON.stringify(h.files[DESKTOP_LNK])).not.toMatch(/WindowsApps|hermes-agent/i)
    expect(h.logs.join('\n')).toMatch(/removed source Start Menu shortcut .*package provides its own Start Menu entry/)
  })

  it('never stamps an AppUserModelID on the Desktop explorer.exe wrapper (it would shadow the package in shell:AppsFolder)', async () => {
    const writeShortcutLink = vi.fn((_candidate: string, _op: 'replace', _options: ShortcutDetails) => true)
    const h = harness({ [DESKTOP_LNK]: desktopShortcut() })
    h.deps.writeShortcutLink = (candidate, op, options) => {
      writeShortcutLink(candidate, op, options)
      h.files[candidate] = { ...options }

      return true
    }

    await repairSourceDesktopShortcuts(h.deps)

    expect(writeShortcutLink).toHaveBeenCalledTimes(1)
    const options = writeShortcutLink.mock.calls[0][2]
    expect(options).not.toHaveProperty('appUserModelId')
    expect(options).toMatchObject({ target: 'C:\\Windows\\explorer.exe', args: ACTIVATION_ARGS })
  })

  it('fails the Desktop retarget if the written shortcut reads back with an AppUserModelID', async () => {
    const h = harness({ [DESKTOP_LNK]: desktopShortcut() })
    h.deps.writeShortcutLink = (candidate, _op, options) => {
      h.files[candidate] = { ...options, appUserModelId: `${FAMILY}!HermesBundled` }

      return true
    }

    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result.status).toBe('failed')
    expect(result.failed).toEqual([DESKTOP_LNK])
    expect(h.logs.join('\n')).toMatch(/AppUserModelID/)
  })

  it('removes a Start Menu shortcut source Desktop re-stamped with its own AUMID (measured live)', async () => {
    const stamped: ShortcutDetails = {
      target: EXE,
      args: '',
      cwd: UNPACKED,
      description: 'Hermes',
      icon: '',
      iconIndex: 0,
      appUserModelId: 'com.nousresearch.hermes'
    }

    const h = harness({ [PROGRAMS_LNK]: stamped })
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result).toMatchObject({ status: 'repaired', removed: [PROGRAMS_LNK], retargeted: [] })
    expect(h.writes).toEqual([])
    expect(PROGRAMS_LNK in h.files).toBe(false)
  })

  it('treats a Start Menu shortcut that vanished before removal (ENOENT) as removed', async () => {
    const h = harness({ [PROGRAMS_LNK]: programsShortcut() })
    h.deps.removeShortcut = () => {
      throw Object.assign(new Error('ENOENT: no such file or directory'), { code: 'ENOENT' })
    }

    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result).toMatchObject({ status: 'repaired', removed: [PROGRAMS_LNK], failed: [] })
  })

  it('reports a Start Menu removal failure without blocking the Desktop retarget', async () => {
    const h = harness({ [DESKTOP_LNK]: desktopShortcut(), [PROGRAMS_LNK]: programsShortcut() })
    h.deps.removeShortcut = () => {
      throw Object.assign(new Error('EPERM: operation not permitted'), { code: 'EPERM' })
    }

    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result.status).toBe('partial')
    expect(result.retargeted).toEqual([DESKTOP_LNK])
    expect(result.removed).toEqual([])
    expect(result.failed).toEqual([PROGRAMS_LNK])
    expect(h.files[PROGRAMS_LNK]).toEqual(programsShortcut())
    expect(h.logs.join('\n')).toMatch(/could not remove source Start Menu shortcut .*EPERM/)
  })

  it('reports failed when the only owned shortcut is a Start Menu one that cannot be removed', async () => {
    const h = harness({ [PROGRAMS_LNK]: programsShortcut() })
    h.deps.removeShortcut = () => {
      throw new Error('EBUSY')
    }

    expect((await repairSourceDesktopShortcuts(h.deps)).status).toBe('failed')
  })

  it('is idempotent: a second run finds nothing to do and changes nothing', async () => {
    const h = harness({ [DESKTOP_LNK]: desktopShortcut(), [PROGRAMS_LNK]: programsShortcut() })
    await repairSourceDesktopShortcuts(h.deps)
    const written = { ...h.files[DESKTOP_LNK] }
    const removeShortcut = vi.fn()
    h.deps.removeShortcut = removeShortcut
    h.writes.length = 0
    const again = await repairSourceDesktopShortcuts(h.deps)

    expect(again.status).toBe('none')
    expect(removeShortcut).not.toHaveBeenCalled()
    expect(h.writes).toEqual([])
    expect(h.files[DESKTOP_LNK]).toEqual(written)
  })

  it('does nothing without a current migrated source root', async () => {
    for (const sourceRoot of [null, '', 'relative\\hermes-agent', '/home/u/hermes-agent']) {
      const h = harness({ [DESKTOP_LNK]: desktopShortcut(), [PROGRAMS_LNK]: programsShortcut() }, { sourceRoot })
      const result = await repairSourceDesktopShortcuts(h.deps)

      expect(result.status).toBe('not-applicable')
      expect(h.files[DESKTOP_LNK]).toEqual(desktopShortcut())
      expect(h.files[PROGRAMS_LNK]).toEqual(programsShortcut())
    }
  })

  it('hands off ARM64 installer shortcuts', async () => {
    const unpacked = `${ROOT}\\apps\\desktop\\release\\win-arm64-unpacked`
    const h = harness({
      [DESKTOP_LNK]: { ...desktopShortcut(), target: `${unpacked}\\Hermes.exe` },
      [PROGRAMS_LNK]: {
        target: `${unpacked}\\Hermes.exe`,
        args: '',
        cwd: unpacked,
        icon: `${unpacked}\\resources\\icon.ico`
      }
    })
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result).toMatchObject({ retargeted: [DESKTOP_LNK], removed: [PROGRAMS_LNK] })
    expect(h.files[DESKTOP_LNK]).toMatchObject({ args: ACTIVATION_ARGS })
  })

  it('is a no-op on other platforms', async () => {
    const h = harness({ [DESKTOP_LNK]: desktopShortcut(), [PROGRAMS_LNK]: programsShortcut() }, { platform: 'darwin' })

    expect((await repairSourceDesktopShortcuts(h.deps)).status).toBe('not-applicable')
    expect(h.resolve).not.toHaveBeenCalled()
    expect(PROGRAMS_LNK in h.files).toBe(true)
  })

  it('keeps an unowned Start Menu shortcut (never removed) while repairing the owned Desktop one', async () => {
    const custom = { ...programsShortcut(), args: '--profile work' }
    const h = harness({ [DESKTOP_LNK]: desktopShortcut(), [PROGRAMS_LNK]: custom })
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result.retargeted).toEqual([DESKTOP_LNK])
    expect(result.removed).toEqual([])
    expect(result.kept).toEqual([PROGRAMS_LNK])
    expect(h.files[PROGRAMS_LNK]).toEqual(custom)
    expect(h.logs.some(line => line.includes('kept non-installer'))).toBe(true)
  })

  it('keeps an unowned Desktop shortcut (never rewritten) while removing the owned Start Menu one', async () => {
    const other = {
      ...desktopShortcut(),
      target: 'D:\\dev\\hermes-agent\\apps\\desktop\\release\\win-unpacked\\Hermes.exe'
    }
    const h = harness({ [DESKTOP_LNK]: other, [PROGRAMS_LNK]: programsShortcut() })
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result).toMatchObject({ status: 'repaired', retargeted: [], removed: [PROGRAMS_LNK], kept: [DESKTOP_LNK] })
    expect(h.files[DESKTOP_LNK]).toEqual(other)
    expect(h.writes).toEqual([])
  })

  it('leaves both unowned shortcuts untouched', async () => {
    const desktopCustom = { ...desktopShortcut(), description: 'My Hermes' }
    const programsCustom = { ...programsShortcut(), appUserModelId: 'com.example.custom' }
    const removeShortcut = vi.fn()
    const h = harness({ [DESKTOP_LNK]: desktopCustom, [PROGRAMS_LNK]: programsCustom }, { removeShortcut })
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result.status).toBe('none')
    expect(result.kept.sort()).toEqual([DESKTOP_LNK, PROGRAMS_LNK].sort())
    expect(removeShortcut).not.toHaveBeenCalled()
    expect(h.writes).toEqual([])
  })

  it('fails safely and observably when the registered package cannot be proven (nothing removed or rewritten)', async () => {
    const removeShortcut = vi.fn()
    const h = harness(
      { [DESKTOP_LNK]: desktopShortcut(), [PROGRAMS_LNK]: programsShortcut() },
      {
        removeShortcut,
        resolveActivation: async () => {
          throw new Error('Running executable is not inside exactly one registered package')
        }
      }
    )
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result.status).toBe('unsupported')
    expect(removeShortcut).not.toHaveBeenCalled()
    expect(h.files[DESKTOP_LNK]).toEqual(desktopShortcut())
    expect(h.files[PROGRAMS_LNK]).toEqual(programsShortcut())
    expect(h.logs.join('\n')).toMatch(/left source shortcut\(s\) unchanged; packaged activation unavailable/)
  })

  it('rejects a malformed activation identity instead of guessing', async () => {
    const h = harness(
      { [DESKTOP_LNK]: desktopShortcut(), [PROGRAMS_LNK]: programsShortcut() },
      {
        resolveActivation: async () => ({
          familyName: 'NousResearch.HermesBundled_2026.1.0.0_x64__e60prshbsznhj',
          appId: 'HermesBundled'
        })
      }
    )

    expect((await repairSourceDesktopShortcuts(h.deps)).status).toBe('unsupported')
    expect(h.files[DESKTOP_LNK]).toEqual(desktopShortcut())
    expect(h.files[PROGRAMS_LNK]).toEqual(programsShortcut())
  })

  it('hands off shell-reported UNC shortcuts without probing malformed folders', async () => {
    const desktop = String.raw`\\server\Desktop$`
    const programs = String.raw`\\server\profiles\u\Start Menu\Programs`
    const link = `${desktop}\\Hermes.lnk`
    const menu = `${programs}\\Hermes.lnk`
    const h = harness(
      { [link]: desktopShortcut(), [menu]: programsShortcut() },
      { desktopFolders: [], startMenuFolders: [] }
    )
    h.resolve.mockResolvedValue({
      familyName: FAMILY,
      appId: 'HermesBundled',
      desktopFolders: [desktop, '\\\\', '\\\\server', '\\\\server\\', '\\\\server\\\\Desktop'],
      startMenuFolders: [programs, '\\\\.\\C:\\Programs', '\\\\server\\..\\Programs']
    })
    const exists = vi.spyOn(h.deps, 'exists')
    const read = vi.spyOn(h.deps, 'readShortcutLink')
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result).toMatchObject({ status: 'repaired', removed: [menu], retargeted: [link], failed: [] })
    expect(exists.mock.calls).toEqual([[link], [menu]])
    expect(menu in h.files).toBe(false)
    expect(h.writes).toEqual([link])
    expect(read).toHaveLastReturnedWith(
      expect.objectContaining({ target: 'C:\\Windows\\explorer.exe', args: ACTIVATION_ARGS })
    )
  })

  it('handles shell-reported redirected folders by role once ownership is established', async () => {
    const redirectedDesktop = 'D:\\Redirected\\u\\Desktop'
    const redirectedPrograms = '\\\\server\\u\\Start Menu\\Programs'
    const redirectedProgramsDrive = 'E:\\Roaming\\u\\Start Menu\\Programs'
    const h = harness(
      {
        [PROGRAMS_LNK]: programsShortcut(),
        [`${redirectedDesktop}\\Hermes.lnk`]: desktopShortcut(),
        [`${redirectedProgramsDrive}\\Hermes.lnk`]: programsShortcut()
      },
      {
        resolveActivation: async () => ({
          familyName: FAMILY,
          appId: 'HermesBundled',
          desktopFolders: [redirectedDesktop],
          startMenuFolders: [redirectedProgramsDrive, redirectedPrograms]
        })
      }
    )
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result.retargeted).toEqual([`${redirectedDesktop}\\Hermes.lnk`])
    expect(result.removed.sort()).toEqual([PROGRAMS_LNK, `${redirectedProgramsDrive}\\Hermes.lnk`].sort())
    expect(h.writes).toEqual([`${redirectedDesktop}\\Hermes.lnk`])
  })

  it('treats a folder listed as both Desktop and Start Menu as Start Menu (never stamps a wrapper there)', async () => {
    const h = harness({ [PROGRAMS_LNK]: programsShortcut() }, { desktopFolders: [DESKTOP, PROGRAMS] })
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result).toMatchObject({ removed: [PROGRAMS_LNK], retargeted: [] })
    expect(h.writes).toEqual([])
  })

  it('never deletes or rewrites an otherwise matching shortcut with a customized icon index', async () => {
    expect(isInstallerSourceShortcut({ ...desktopShortcut(), iconIndex: 3 }, ROOT, ENV)).toBe(false)
    expect(isInstallerSourceShortcut({ ...programsShortcut(), iconIndex: 3 }, ROOT, ENV)).toBe(false)
    expect(isInstallerSourceShortcut({ ...programsShortcut(), iconIndex: 0 }, ROOT, ENV)).toBe(true)

    const desktopCustom = { ...desktopShortcut(), iconIndex: 3 }
    const programsCustom = { ...programsShortcut(), iconIndex: 3 }
    const removeShortcut = vi.fn()
    const h = harness({ [DESKTOP_LNK]: desktopCustom, [PROGRAMS_LNK]: programsCustom }, { removeShortcut })
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result.status).toBe('none')
    expect(result.kept.sort()).toEqual([DESKTOP_LNK, PROGRAMS_LNK].sort())
    expect(removeShortcut).not.toHaveBeenCalled()
    expect(h.writes).toEqual([])
    expect(h.files[DESKTOP_LNK]).toEqual(desktopCustom)
    expect(h.files[PROGRAMS_LNK]).toEqual(programsCustom)
  })

  it('discovers and repairs owned shortcuts that exist only in shell-redirected folders', async () => {
    const oneDriveDesktop = 'C:\\Users\\u\\OneDrive\\Desktop'
    const redirectedPrograms = 'E:\\P'
    const h = harness(
      {
        [`${oneDriveDesktop}\\Hermes.lnk`]: desktopShortcut(),
        [`${redirectedPrograms}\\Hermes.lnk`]: programsShortcut()
      },
      {
        resolveActivation: vi.fn(async () => ({
          familyName: FAMILY,
          appId: 'HermesBundled',
          desktopFolders: [oneDriveDesktop],
          startMenuFolders: [redirectedPrograms]
        }))
      }
    )
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(h.deps.resolveActivation).toHaveBeenCalledTimes(1)
    expect(result).toMatchObject({
      status: 'repaired',
      retargeted: [`${oneDriveDesktop}\\Hermes.lnk`],
      removed: [`${redirectedPrograms}\\Hermes.lnk`],
      failed: []
    })
    expect(`${redirectedPrograms}\\Hermes.lnk` in h.files).toBe(false)
    expect(h.files[`${oneDriveDesktop}\\Hermes.lnk`]).toMatchObject({ args: ACTIVATION_ARGS })
  })

  it('reports none (not unsupported) when nothing is owned locally and the shell folders cannot be resolved', async () => {
    const h = harness(
      {},
      {
        resolveActivation: async () => {
          throw new Error('Running executable is not inside exactly one registered package')
        }
      }
    )
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result.status).toBe('none')
    expect(h.writes).toEqual([])
  })

  it('removes Start Menu shortcuts before rewriting any Desktop shortcut', async () => {
    const order: string[] = []
    const h = harness({ [DESKTOP_LNK]: desktopShortcut(), [PROGRAMS_LNK]: programsShortcut() })
    const write = h.deps.writeShortcutLink
    const remove = h.deps.removeShortcut!
    h.deps.writeShortcutLink = (candidate, op, options) => {
      order.push(`write:${candidate}`)

      return write(candidate, op, options)
    }
    h.deps.removeShortcut = candidate => {
      order.push(`remove:${candidate}`)
      remove(candidate)
    }

    // Desktop listed first in every folder source; ordering must still put the Start Menu first.
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result.status).toBe('repaired')
    expect(order).toEqual([`remove:${PROGRAMS_LNK}`, `write:${DESKTOP_LNK}`])
  })

  it('reports a Desktop write that does not read back as the activation', async () => {
    const h = harness({ [DESKTOP_LNK]: desktopShortcut() }, { writeShortcutLink: () => false })
    const result = await repairSourceDesktopShortcuts(h.deps)

    expect(result.status).toBe('failed')
    expect(result.failed).toEqual([DESKTOP_LNK])
  })
})

describe('scheduleSourceShortcutRepair (launch gate)', () => {
  const platform = process.platform

  afterEach(() => {
    Object.defineProperty(process, 'platform', { value: platform })
    vi.unstubAllEnvs()
    vi.restoreAllMocks()
  })

  async function launch(result: SourceMigrationGuardResult | null) {
    Object.defineProperty(process, 'platform', { value: 'win32' })
    vi.stubEnv('SystemRoot', ENV.SystemRoot)
    vi.stubEnv('USERPROFILE', ENV.USERPROFILE)
    const links: Record<string, ShortcutDetails> = {
      [`${DESKTOP}\\Hermes.lnk`]: desktopShortcut(),
      [`${PROGRAMS}\\Hermes.lnk`]: programsShortcut()
    }
    const realExists = fs.existsSync
    vi.spyOn(fs, 'existsSync').mockImplementation(candidate => String(candidate) in links || realExists(candidate))
    const unlinkSync = vi.spyOn(fs, 'unlinkSync').mockImplementation(candidate => {
      delete links[String(candidate)]
    })
    unlinkSync.mockClear()
    const writeShortcutLink = vi.fn((candidate: string, _op: string, options: ShortcutDetails) => {
      links[candidate] = { ...options }

      return true
    })
    const deps = {
      app: { getPath: (key: string) => (key === 'desktop' ? DESKTOP : 'C:\\Users\\u\\AppData\\Roaming') },
      resourcesPath: 'C:\\nowhere',
      shortcuts: { readShortcutLink: (candidate: string) => ({ ...links[candidate] }), writeShortcutLink },
      log: () => undefined
    } as unknown as BundleLaunchGuardsDeps

    await scheduleSourceShortcutRepair(deps, result, 'C:\\Users\\u\\AppData\\Roaming\\Hermes')

    return {
      writes: writeShortcutLink.mock.calls.map(call => call[0]),
      removes: unlinkSync.mock.calls.map(call => String(call[0])),
      links
    }
  }

  it('removes the Start Menu shortcut and retargets the Desktop one only after this launch migrated that checkout', async () => {
    for (const reason of ['migrated-switched-over', 'migrated-deleted', 'migrated-partial'] as const) {
      const outcome = await launch({ action: 'continue', reason, sourceRoot: ROOT })

      expect(outcome.writes).toEqual([DESKTOP_LNK])
      expect(outcome.removes).toEqual([PROGRAMS_LNK])
      expect(outcome.links[DESKTOP_LNK]).not.toHaveProperty('appUserModelId')
      expect(PROGRAMS_LNK in outcome.links).toBe(false)
    }
  })

  it('never touches shortcuts on failed, skipped, dismissed, declined or unknown outcomes, even with a root', async () => {
    const untouched = { writes: [], removes: [] }

    for (const reason of [
      'dismissed',
      'no-source-install',
      'migration-failed',
      'user-declined',
      'live-work-cancelled',
      'cleaned-dangling',
      'not-stable-bundle',
      'error',
      'repair-failed',
      'repaired-launchers',
      'something-new'
    ]) {
      expect(
        await launch({ action: 'continue', reason, sourceRoot: ROOT } as unknown as SourceMigrationGuardResult)
      ).toMatchObject(untouched)
    }

    // A migration success without a current root (e.g. an older guard) authorizes nothing.
    expect(await launch({ action: 'continue', reason: 'migrated-switched-over' })).toMatchObject(untouched)
    expect(await launch(null)).toMatchObject(untouched)
  })
})
