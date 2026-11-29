import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test, vi } from 'vitest'

import {
  launcherTargetsInstallation,
  resolveInstallationLauncher,
  windowsUpdatePrerequisiteError
} from './updater-process'

test('PM update prerequisites use the exact published launcher, not checkout venv files', (): void => {
  const root: string = fs.mkdtempSync(path.join(os.tmpdir(), 'update-launcher-'))

  try {
    fs.mkdirSync(path.join(root, 'pm'))
    fs.mkdirSync(path.join(root, '.hermes', 'bin'), { recursive: true })
    const launcher: string = path.join(root, '.hermes', 'bin', 'hermes.cmd')
    fs.writeFileSync(launcher, '@echo off')
    assert.equal(resolveInstallationLauncher(root, true), launcher)
    assert.equal(windowsUpdatePrerequisiteError(root), null)
    const scripts: string = path.join(root, 'scripts', 'desktop-update')
    fs.mkdirSync(scripts, { recursive: true })
    fs.writeFileSync(path.join(scripts, 'windows.ps1'), '')
    assert.equal(windowsUpdatePrerequisiteError(root), null) // old handoff is a manual transition
    fs.writeFileSync(path.join(scripts, 'runtime.ps1'), '')
    assert.equal(windowsUpdatePrerequisiteError(root), null)
    fs.unlinkSync(launcher)
    assert.equal(resolveInstallationLauncher(root, true), null)
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('earlier PM user-bin launchers are accepted only for the reported source tree', (): void => {
  const base: string = fs.mkdtempSync(path.join(os.tmpdir(), 'old-pm-launcher-'))
  vi.stubEnv('HOME', base)

  try {
    const root: string = path.join(base, 'checkout')
    const other: string = path.join(base, 'other')
    const home: string = path.join(base, 'home')
    fs.mkdirSync(path.join(root, 'hermes_cli'), { recursive: true })
    fs.mkdirSync(path.join(root, 'pm'))
    fs.mkdirSync(other)
    fs.writeFileSync(path.join(root, 'hermes_cli', '_launchers.py'), '')
    fs.mkdirSync(path.join(home, 'bin'), { recursive: true })
    const launcher: string = path.join(home, 'bin', process.platform === 'win32' ? 'hermes.cmd' : 'hermes')

    const body = (reported: string): string =>
      process.platform === 'win32'
        ? `@echo off\r\necho Install directory: ${reported}\r\n`
        : `#!/bin/sh\nprintf '%s\\n' 'Install directory: ${reported}'\n`

    fs.writeFileSync(launcher, body(root), { mode: 0o755 })
    assert.equal(launcherTargetsInstallation(launcher, root), true)
    assert.equal(resolveInstallationLauncher(root, process.platform === 'win32', home), launcher)
    fs.writeFileSync(launcher, body(other), { mode: 0o755 })
    assert.equal(launcherTargetsInstallation(launcher, root), false)
    assert.equal(resolveInstallationLauncher(root, process.platform === 'win32', home), null)
  } finally {
    vi.unstubAllEnvs()
    fs.rmSync(base, { recursive: true, force: true })
  }
})

// The .cmd rung goes through cmd.exe with a fixed argv; a launcher path that
// cmd.exe would re-parse (quote, %var%, &, |, redirection) is refused instead of
// being handed to the shell. Windows-only: POSIX launchers never touch a shell.
test.skipIf(process.platform !== 'win32')(
  'a .cmd launcher path with cmd metacharacters is refused, not executed',
  (): void => {
    const root: string = fs.mkdtempSync(path.join(os.tmpdir(), 'cmd-meta-launcher-'))

    try {
      const launcher: string = path.join(root, 'a&b', 'hermes.cmd')
      fs.mkdirSync(path.dirname(launcher))
      fs.writeFileSync(launcher, `@echo off\r\necho Install directory: ${root}\r\n`)
      assert.equal(launcherTargetsInstallation(launcher, root), false)
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }
)
