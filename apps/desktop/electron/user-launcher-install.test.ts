import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, test, vi } from 'vitest'

import { createInstalledRuntimeGate, resolvePublishedLauncherInstall } from './backend-resolution'
import { resolveSourceInstallationBackend } from './source-backend'
import { discoverUserLauncherInstall, userLauncherInstallRoot } from './updater-process'

afterEach((): void => {
  vi.unstubAllEnvs()
})

function sourceTree(root: string): void {
  fs.mkdirSync(path.join(root, 'hermes_cli'), { recursive: true })
  fs.mkdirSync(path.join(root, 'pm'))
  fs.writeFileSync(path.join(root, 'hermes_cli', 'main.py'), '')
  fs.writeFileSync(path.join(root, 'hermes_cli', '_launchers.py'), '')
}

function publishLauncher(dir: string, reported: string): string {
  fs.mkdirSync(dir, { recursive: true })
  const launcher: string = path.join(dir, process.platform === 'win32' ? 'hermes.cmd' : 'hermes')

  const body: string =
    process.platform === 'win32'
      ? `@echo off\r\necho Install directory: ${reported}\r\n`
      : `#!/bin/sh\nprintf '%s\\n' 'Install directory: ${reported}'\n`

  fs.writeFileSync(launcher, body, { mode: 0o755 })

  return launcher
}

// The reported machine: setup-hermes.sh published ~/.local/bin/hermes for a
// clone outside ~/.hermes/hermes-agent, and a Finder/Dock launch inherited
// launchd's PATH, which has no ~/.local/bin. Desktop must still find it.
test.skipIf(process.platform === 'win32')(
  'a ~/.local/bin launcher resolves its non-canonical install on a GUI PATH without ~/.local/bin',
  async (): Promise<void> => {
    const base: string = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'user-launcher-')))

    try {
      const home: string = path.join(base, 'home')
      const root: string = path.join(home, 'src', 'hermes-agent')
      sourceTree(root)
      const launcher: string = publishLauncher(path.join(home, '.local', 'bin'), root)
      vi.stubEnv('HOME', home)
      vi.stubEnv('PATH', '/usr/bin:/bin:/usr/sbin:/sbin')

      const found = userLauncherInstallRoot(false, path.join(home, '.hermes'))
      assert.deepEqual(found, { launcher, root })

      const backend = await resolveSourceInstallationBackend(root, ['serve'], {
        isWindows: false,
        hermesHome: path.join(home, '.hermes')
      })

      assert.equal(backend?.command, launcher)
      assert.equal(backend?.root, root)
      assert.deepEqual(backend?.args, ['serve'])
    } finally {
      fs.rmSync(base, { recursive: true, force: true })
    }
  }
)

test('a user-bin launcher is ignored when it reports no Hermes source tree', (): void => {
  const base: string = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'user-launcher-')))

  try {
    const home: string = path.join(base, 'home')
    const hermesHome: string = path.join(home, '.hermes')
    const notSource: string = path.join(base, 'elsewhere')
    fs.mkdirSync(notSource)
    publishLauncher(path.join(hermesHome, 'bin'), notSource)
    vi.stubEnv('HOME', home)
    vi.stubEnv('USERPROFILE', home)
    vi.stubEnv('LOCALAPPDATA', path.join(home, 'AppData', 'Local'))

    assert.equal(userLauncherInstallRoot(process.platform === 'win32', hermesHome), null)

    sourceTree(notSource)
    assert.equal(userLauncherInstallRoot(process.platform === 'win32', hermesHome)?.root, notSource)
  } finally {
    fs.rmSync(base, { recursive: true, force: true })
  }
})

// #79087: a published launcher whose `--version` outlasts the probe budget is an
// install Desktop could not confirm, not a missing one; boot shows Retry for it
// instead of the first-run install card. A launcher that answers with no source
// tree stays "no install".
test.skipIf(process.platform === 'win32')(
  'a user-bin launcher that times out is reported as unknown, not absent',
  (): void => {
    const base: string = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'user-launcher-')))

    try {
      const home: string = path.join(base, 'home')
      const hermesHome: string = path.join(home, '.hermes')
      const launcher: string = path.join(hermesHome, 'bin', 'hermes')
      fs.mkdirSync(path.dirname(launcher), { recursive: true })
      fs.writeFileSync(launcher, '#!/bin/sh\nexec sleep 30\n', { mode: 0o755 })
      vi.stubEnv('HOME', home)
      vi.stubEnv('HERMES_PROBE_TIMEOUT_MS', '200')

      const discovery = discoverUserLauncherInstall(false, hermesHome)
      assert.deepEqual(discovery, { found: null, timedOut: launcher })
      // The boot rung refuses to read this as "not installed"; --ignore-existing still may.
      assert.throws(() => createInstalledRuntimeGate({}, () => {}).refuseUnconfirmed(discovery.timedOut), /Retry/)
      createInstalledRuntimeGate({ HERMES_DESKTOP_IGNORE_EXISTING: '1' }, () => {}).refuseUnconfirmed(
        discovery.timedOut
      )

      publishLauncher(path.dirname(launcher), path.join(base, 'elsewhere'))
      assert.deepEqual(discoverUserLauncherInstall(false, hermesHome), { found: null, timedOut: null })
    } finally {
      fs.rmSync(base, { recursive: true, force: true })
    }
  },
  15_000
)

// #79087 review: discovery proves a historical user-bin launcher reports the
// install, then the rung's identity probe asks the same launcher again. When that
// second `--version` times out, the boot rung must refuse (Retry), not report
// "not usable" and fall through to bootstrap-needed and the installer.
test.skipIf(process.platform === 'win32')(
  'a published launcher that times out on the identity probe is refused, not reinstalled over',
  async (): Promise<void> => {
    const base: string = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'user-launcher-')))

    try {
      const home: string = path.join(base, 'home')
      const hermesHome: string = path.join(home, '.hermes')
      const root: string = path.join(base, 'clone', 'hermes-agent')
      const runs: string = path.join(base, 'runs')
      const launcher: string = path.join(hermesHome, 'bin', 'hermes')
      sourceTree(root)
      fs.mkdirSync(path.dirname(launcher), { recursive: true })
      // Answers discovery, then stalls on every later run (a machine that froze mid-boot).
      fs.writeFileSync(
        launcher,
        `#!/bin/sh\nif [ -e '${runs}' ]; then exec sleep 30; fi\ntouch '${runs}'\nprintf '%s\\n' 'Install directory: ${root}'\n`,
        { mode: 0o755 }
      )
      vi.stubEnv('HOME', home)
      vi.stubEnv('HERMES_PROBE_TIMEOUT_MS', '200')

      await assert.rejects(
        resolvePublishedLauncherInstall(
          createInstalledRuntimeGate({}, () => {}),
          ['serve'],
          {
            activeRoot: path.join(hermesHome, 'hermes-agent'),
            hermesHome,
            isWindows: false,
            log: () => {}
          }
        ),
        /did not answer in time/
      )
    } finally {
      fs.rmSync(base, { recursive: true, force: true })
    }
  },
  15_000
)

test.skipIf(process.platform !== 'linux')(
  'Hermes Light does not take a bundled payload behind a CLI link for a source install',
  async (): Promise<void> => {
    const base: string = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'user-launcher-')))
    vi.stubGlobal('__HERMES_INSTALL_STAMP__', { payload: 'light', tag: 'canary.20270101T000000Z-v1.0.0' })
    vi.resetModules()

    try {
      const light = await import('./backend-resolution')
      const home: string = path.join(base, 'home')
      const hermesHome: string = path.join(home, '.hermes')
      const payload: string = path.join(base, 'bundles', 'k1', 'agent-payload')
      const bundled: string = path.join(payload, 'hermes-agent')
      const clone: string = path.join(base, 'clone')
      sourceTree(bundled)
      sourceTree(clone)
      fs.writeFileSync(path.join(bundled, 'install-stamp.json'), JSON.stringify({ payload: 'bundled' }))
      fs.mkdirSync(path.join(home, '.local', 'bin'), { recursive: true })
      fs.symlinkSync(publishLauncher(path.join(payload, 'bin'), bundled), path.join(home, '.local', 'bin', 'hermes'))
      vi.stubEnv('HOME', home)
      const find = (rung: Pick<typeof light, 'createInstalledRuntimeGate' | 'resolvePublishedLauncherInstall'>) =>
        rung.resolvePublishedLauncherInstall(
          rung.createInstalledRuntimeGate({}, () => {}),
          [],
          {
            activeRoot: path.join(hermesHome, 'hermes-agent'),
            hermesHome,
            isWindows: false,
            log: () => {}
          }
        )

      assert.equal((await find({ createInstalledRuntimeGate, resolvePublishedLauncherInstall }))?.root, bundled)
      assert.equal(await find(light), null)
      publishLauncher(path.join(hermesHome, 'bin'), clone)
      assert.equal((await find(light))?.root, clone)
    } finally {
      vi.unstubAllGlobals()
      vi.resetModules()
      fs.rmSync(base, { recursive: true, force: true })
    }
  }
)
