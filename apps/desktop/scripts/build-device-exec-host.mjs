import { execFileSync } from 'node:child_process'
import { mkdirSync, renameSync, rmSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { retryHeld } from '../../../scripts/build/frontend-common.mjs'
import { resolveWindowsFrameworkCompiler } from './build-hud-modifier-monitor.mjs'

export const deviceExecHostPath = arch => `native/win32-${arch}/device-exec-host.exe`

export function buildDeviceExecHost({
  source = resolve(import.meta.dirname, '../../..'),
  distDir = resolve(source, 'apps/desktop/dist'),
  arch = process.arch
} = {}) {
  if (process.platform !== 'win32') throw new Error('Build the Windows device command host on Windows.')
  const output = resolve(distDir, deviceExecHostPath(arch))
  const staging = `${output}.${process.pid}.tmp.exe`
  mkdirSync(dirname(output), { recursive: true })
  try {
    execFileSync(resolveWindowsFrameworkCompiler(), [
      '/nologo', '/target:exe', '/platform:anycpu', '/optimize+', '/warnaserror+', `/out:${staging}`,
      resolve(source, 'apps/desktop/electron/native/device-exec-host.cs')
    ], { stdio: 'pipe', timeout: 120_000 })
    retryHeld(() => renameSync(staging, output))
    return output
  } finally {
    rmSync(staging, { force: true })
  }
}
