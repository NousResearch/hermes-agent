import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { expect, test } from 'vitest'

import { runInstalledDesktopSmoke } from '../../tests/install/e2e-assets/desktop-smoke.ts'

const driver = path.resolve(import.meta.dirname, '../../tests/install/e2e-assets/desktop-smoke.ts')

test('an app that dies before Playwright attaches leaves a failed receipt carrying its exit code and stderr', (): void => {
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'desktop-smoke-launch-'))

  try {
    const dir = (name: string): string => {
      const target = path.join(work, name)
      fs.mkdirSync(target)

      return target
    }

    const out = path.join(work, 'out')

    // Node as the "app": it rejects Playwright's Chromium switches and exits before any debugger line.
    const result = spawnSync(process.execPath, [driver, '--exe', process.execPath, '--root', dir('root'), '--origin', 'source',
      '--home', dir('home'), '--user-data', dir('user-data'), '--out', out, '--phase', 'installed',
      '--expect-commit', '0'.repeat(40)], { cwd: work, encoding: 'utf8', timeout: 60_000 })

    expect(result.status).toBe(1)
    const receipt = JSON.parse(fs.readFileSync(path.join(out, 'desktop-chat-installed.json'), 'utf8'))
    expect(receipt.status).toBe('failed')
    expect(receipt.error).toContain('Process failed to launch!')
    expect(receipt.error).toMatch(/<process did exit: exitCode=[1-9]\d*/)
    // Playwright passes --no-sandbox on Linux only; elsewhere node rejects the next switch.
    expect(receipt.error).toMatch(/\]\[err\] .*bad option: --(no-sandbox|remote-debugging-port=0)/)
  } finally {
    fs.rmSync(work, { recursive: true, force: true })
  }
})

test('an app whose main process never answers fails at the launch deadline instead of hanging the job', async (): Promise<void> => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'smoke-ready-deadline-'))
  const root = path.join(workspace, 'source')
  const out = path.join(workspace, 'out')
  const exe = path.join(root, 'fake-desktop')
  let killed = false

  try {
    fs.mkdirSync(root, { recursive: true })
    fs.writeFileSync(exe, '#!/bin/sh\nexit 1\n')
    fs.chmodSync(exe, 0o755)
    // What a "Keychain Not Found" modal leaves behind: Electron attached, but no
    // main-process call (firstWindow, evaluate, close) ever settles.
    const never = (): Promise<never> => new Promise<never>((): void => {})
    const blocked = {
      process: () => ({ stdout: null, stderr: null, kill: (): boolean => { killed = true; return true } }),
      firstWindow: never, windows: () => [], close: never,
      context: () => ({ tracing: { stop: async (): Promise<void> => {} } }),
    }
    const launchBlocked = async (): Promise<never> => blocked as never

    const started = Date.now()
    await expect(runInstalledDesktopSmoke({ exe, root, origin: 'source', home: path.join(workspace, 'home'),
      'user-data': path.join(workspace, 'user-data'), out, phase: 'installed', 'expect-commit': 'a'.repeat(40) },
    launchBlocked, 200)).rejects.toThrow(/did not reach a ready chat within 0s of launch \(stuck at: picking the app window\)/)
    expect(Date.now() - started).toBeLessThan(40_000)
    expect(JSON.parse(fs.readFileSync(path.join(out, 'desktop-chat-installed.json'), 'utf8'))).toMatchObject({ status: 'failed' })
    expect(killed).toBe(true)
  } finally { fs.rmSync(workspace, { recursive: true, force: true }) }
}, 60_000)
