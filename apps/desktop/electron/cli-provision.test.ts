import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test, type TestContext } from 'vitest'

import {
  provisionCliLinks,
  removeBundleCliLinks,
  shouldProvisionBundledCliLinks,
  wouldReplaceBundledCliLink
} from './cli-provision'

function fixture(): { root: string; binDir: string; source: string } {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-cli-links-'))
  const binDir = path.join(root, 'bin')
  const source = path.join(root, 'new', 'agent-payload', 'bin', 'hermes')

  fs.mkdirSync(path.dirname(source), { recursive: true })
  fs.mkdirSync(binDir)
  fs.writeFileSync(source, 'payload command\n')

  return { root, binDir, source }
}

test.runIf(process.platform !== 'win32')(
  'retiring a bundle removes only its direct CLI links, including dangling ones',
  (): void => {
    const { root, binDir, source }: ReturnType<typeof fixture> = fixture()
    const payload: string = path.dirname(path.dirname(source))
    const target: string = path.join(binDir, 'hermes')

    try {
      provisionCliLinks({ hermes: source }, binDir, (): void => {})
      fs.symlinkSync(path.join(root, 'other/agent-payload/bin/other'), path.join(binDir, 'other'))
      fs.symlinkSync(source, path.join(binDir, 'personal-alias'))
      fs.writeFileSync(path.join(binDir, 'custom'), 'keep')
      fs.rmSync(source)
      removeBundleCliLinks(payload, binDir)
      assert.equal(fs.lstatSync(target, { throwIfNoEntry: false }), undefined)
      assert.deepEqual(fs.readdirSync(binDir).sort(), ['custom', 'other', 'personal-alias'])
      removeBundleCliLinks(payload, binDir)
      assert.equal(fs.readFileSync(path.join(binDir, 'custom'), 'utf8'), 'keep')
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }
)

test('repairs owned dangling CLI links without changing foreign or live entries', context => {
  const { root, binDir, source } = fixture()
  const messages: string[] = []
  const target = path.join(binDir, 'hermes')

  try {
    const oldSource = path.join(root, 'old', 'agent-payload', 'bin', 'hermes')

    try {
      fs.symlinkSync(oldSource, target)
    } catch (error) {
      if (process.platform === 'win32' && (error as NodeJS.ErrnoException).code === 'EPERM') {
        context.skip('Windows symlinks require Developer Mode or elevation')
      }

      throw error
    }

    provisionCliLinks({ hermes: source }, binDir, message => messages.push(message))
    assert.equal(fs.readlinkSync(target), source)
    assert.equal(fs.readFileSync(source, 'utf8'), 'payload command\n')
    assert.deepEqual(fs.readdirSync(binDir), ['hermes'])

    const foreign = path.join(root, 'removed-other-tool', 'hermes')
    const otherName = path.join(root, 'old', 'agent-payload', 'bin', 'other')

    for (const destination of [source, foreign, otherName, 'agent-payload/bin/hermes']) {
      fs.unlinkSync(target)
      fs.symlinkSync(destination, target)
      const original = fs.readlinkSync(target)

      provisionCliLinks({ hermes: source }, binDir, message => messages.push(message))
      assert.equal(fs.readlinkSync(target), original)
      assert.deepEqual(fs.readdirSync(binDir), ['hermes'])
    }

    fs.unlinkSync(target)
    fs.writeFileSync(target, 'user command\n')
    provisionCliLinks({ hermes: source }, binDir, message => messages.push(message))
    assert.equal(fs.readFileSync(target, 'utf8'), 'user command\n')
    fs.unlinkSync(target)
    provisionCliLinks({ hermes: source }, binDir, message => messages.push(message))
    assert.equal(fs.readlinkSync(target), source)
    assert.equal(messages.filter(message => message.includes('linked 1')).length, 2)
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('qualified CLI paths expose their filenames, not shared canonical command keys', (context: TestContext): void => {
  const { root, binDir, source }: ReturnType<typeof fixture> = fixture()

  try {
    const plain: string = path.join(binDir, 'hermes')
    fs.writeFileSync(plain, 'stable command')

    try {
      fs.symlinkSync(source, path.join(binDir, 'probe'))
      fs.unlinkSync(path.join(binDir, 'probe'))
    } catch (error) {
      if (process.platform === 'win32' && (error as NodeJS.ErrnoException).code === 'EPERM') {
        context.skip('Windows symlinks require Developer Mode or elevation')
      }

      throw error
    }

    for (const name of ['hermes-canary', 'hermes-abcdef1', 'hermes-1234567']) {
      const cli: string = path.join(path.dirname(source), name)
      const acp: string = `${cli}-acp`
      fs.writeFileSync(cli, name)
      fs.writeFileSync(acp, `${name}-acp`)
      provisionCliLinks({ hermes: cli, 'hermes-acp': acp }, binDir, (): void => {})
      assert.equal(fs.readlinkSync(path.join(binDir, name)), cli)
      assert.equal(fs.readlinkSync(path.join(binDir, `${name}-acp`)), acp)
    }

    assert.equal(fs.readFileSync(plain, 'utf8'), 'stable command')
    assert.equal(fs.existsSync(path.join(binDir, 'hermes-acp')), false)
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test.runIf(process.platform !== 'win32')(
  'a live link into an older build beside the payload moves forward; another install keeps its link',
  (): void => {
    const root: string = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-cli-links-'))
    const binDir: string = path.join(root, 'bin')

    const command = (store: string, build: string): string =>
      path.join(root, store, build, 'agent-payload', 'bin', 'hermes')

    const current: string = command('bundles', 'build-2')

    try {
      for (const destination of [current, command('bundles', 'build-1'), command('opt', 'Hermes')]) {
        fs.mkdirSync(path.dirname(destination), { recursive: true })
        fs.writeFileSync(destination, destination)
      }

      fs.mkdirSync(binDir)
      fs.symlinkSync(command('bundles', 'build-1'), path.join(binDir, 'hermes'))
      provisionCliLinks({ hermes: current }, binDir, (): void => {})
      assert.equal(fs.readlinkSync(path.join(binDir, 'hermes')), current)

      fs.unlinkSync(path.join(binDir, 'hermes'))
      fs.symlinkSync(command('opt', 'Hermes'), path.join(binDir, 'hermes'))
      provisionCliLinks({ hermes: current }, binDir, (): void => {})
      assert.equal(fs.readlinkSync(path.join(binDir, 'hermes')), command('opt', 'Hermes'))
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }
)

test('a failed link swap preserves its source and target, then provisions later commands', context => {
  const { root, binDir, source } = fixture()
  const target = path.join(binDir, 'hermes')
  const oldSource = path.join(root, 'old', 'agent-payload', 'bin', 'hermes')
  const acpSource = path.join(path.dirname(source), 'hermes-acp')
  const messages: string[] = []
  let swaps = 0

  try {
    try {
      fs.symlinkSync(oldSource, target)
    } catch (error) {
      if (process.platform === 'win32' && (error as NodeJS.ErrnoException).code === 'EPERM') {
        context.skip('Windows symlinks require Developer Mode or elevation')
      }

      throw error
    }

    fs.writeFileSync(acpSource, 'ACP command\n')
    provisionCliLinks({ hermes: source, 'hermes-acp': acpSource }, binDir, message => messages.push(message), {
      ...fs,
      renameSync: (from, to) => {
        swaps += 1
        fs.unlinkSync(from)
        fs.renameSync(from, to)
      }
    })

    assert.equal(swaps, 1)
    assert.equal(fs.readlinkSync(target), oldSource)
    assert.equal(fs.readFileSync(source, 'utf8'), 'payload command\n')
    assert.equal(fs.readlinkSync(path.join(binDir, 'hermes-acp')), acpSource)
    assert.deepEqual(fs.readdirSync(binDir).sort(), ['hermes', 'hermes-acp'])
    assert.ok(messages.some(message => message.includes('hermes') && message.includes('ENOENT')))
    assert.ok(messages.some(message => message.includes('linked 1')))
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

const readOnly = (): never => {
  throw Object.assign(new Error('read-only file system'), { code: 'EROFS' })
}

const writable = (): void => undefined

test('skips CLI links into a translocated or read-only macOS payload', (): void => {
  for (const [payloadRoot, access, location] of [
    ['/Volumes/Hermes Agent/Hermes Agent.app/Contents/Resources/agent-payload', readOnly, 'read-only-volume'],
    [
      '/private/var/folders/aa/bb/T/AppTranslocation/1111/d/Hermes Agent.app/Contents/Resources/agent-payload',
      writable,
      'app-translocation'
    ]
  ] as const) {
    const logs: string[] = []

    assert.equal(
      shouldProvisionBundledCliLinks(payloadRoot, line => logs.push(line), 'darwin', access),
      false
    )
    assert.deepEqual(logs, [`[install] skipping ~/.local/bin CLI symlink provisioning while running from ${location}`])
  }
})

test('links a payload the move prompt flags or a root-owned one, keeps Linux as it was, and never links on Windows', (): void => {
  const permissionDenied = (): never => {
    throw Object.assign(new Error('permission denied'), { code: 'EACCES' })
  }

  const logs: string[] = []
  const log = (line: string): void => void logs.push(line)

  // The prompt offers a move from Downloads, but links into it stay valid until the user moves the app.
  assert.equal(
    shouldProvisionBundledCliLinks(
      '/Users/alice/Downloads/Hermes Agent.app/Contents/Resources/agent-payload',
      log,
      'darwin',
      writable
    ),
    true
  )
  assert.equal(
    shouldProvisionBundledCliLinks(
      '/Applications/Hermes Agent.app/Contents/Resources/agent-payload',
      log,
      'darwin',
      permissionDenied
    ),
    true
  )
  assert.equal(
    shouldProvisionBundledCliLinks('/tmp/.mount_hermes/resources/agent-payload', log, 'linux', readOnly),
    true
  )
  assert.equal(shouldProvisionBundledCliLinks('C:\\Hermes\\resources\\agent-payload', log, 'win32', writable), false)
  assert.deepEqual(logs, [])
})

test(
  'upgrade-only sibling CLI links: replaces an older bundle build, refuses to point backward at an older build',
  { skip: process.platform === 'win32' },
  (): void => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-cli-downgrade-'))
    const binDir = path.join(root, 'bin')
    const bundles = path.join(root, 'bundles')

    const makeBuild = (key: string, tag: string): string => {
      const cmd = path.join(bundles, key, 'agent-payload', 'bin', 'hermes')
      const repoDir = path.join(bundles, key, 'agent-payload', 'hermes-agent')

      fs.mkdirSync(path.dirname(cmd), { recursive: true })
      fs.mkdirSync(repoDir, { recursive: true })
      fs.writeFileSync(cmd, `#!/bin/sh\necho ${tag}\n`, { mode: 0o755 })
      fs.writeFileSync(
        path.join(repoDir, 'install-stamp.json'),
        JSON.stringify({
          schemaVersion: 1,
          distribution: 'desktop-app',
          payload: 'bundled',
          source: 'build',
          tag,
          commit: 'abc1234',
          updateMechanism: 'electron-updater'
        })
      )

      return cmd
    }

    try {
      const older = makeBuild('0.22.0-old', 'v0.22.0')
      const current = makeBuild('0.24.0-cur', 'v0.24.0')
      const newer = makeBuild('0.25.0-new', 'v0.25.0')
      const logs: string[] = []

      fs.mkdirSync(binDir, { recursive: true })
      fs.symlinkSync(current, path.join(binDir, 'hermes'))

      // Downgrade attempt (0.22.0 < 0.24.0) MUST be refused.
      provisionCliLinks({ hermes: older }, binDir, line => logs.push(line))
      assert.equal(fs.readlinkSync(path.join(binDir, 'hermes')), current)
      assert.ok(logs.some(line => line.includes('refusing to downgrade CLI link')))

      // Upgrade (0.25.0 > 0.24.0) MUST succeed.
      provisionCliLinks({ hermes: newer }, binDir, line => logs.push(line))
      assert.equal(fs.readlinkSync(path.join(binDir, 'hermes')), newer)
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }
)

test(
  'wouldReplaceBundledCliLink reports true only when a different bundled build symlink would be replaced',
  { skip: process.platform === 'win32' },
  () => {
    const { root, binDir, source } = fixture()
    const older = path.join(root, 'old', 'agent-payload', 'bin', 'hermes')
    const foreign = path.join(root, 'custom', 'hermes')
    fs.mkdirSync(path.dirname(older), { recursive: true })
    fs.mkdirSync(path.dirname(foreign), { recursive: true })
    fs.writeFileSync(older, 'old\n')
    fs.writeFileSync(foreign, 'foreign\n')
    fs.writeFileSync(path.join(root, 'old', 'agent-payload', 'install-stamp.json'), '{"tag":"v0.24.0"}')
    fs.writeFileSync(path.join(root, 'new', 'agent-payload', 'install-stamp.json'), '{"tag":"v0.25.0"}')

    try {
      const link = path.join(binDir, 'hermes')
      assert.equal(wouldReplaceBundledCliLink({ hermes: source }, binDir), false)

      fs.symlinkSync(source, link)
      assert.equal(wouldReplaceBundledCliLink({ hermes: source }, binDir), false)

      fs.unlinkSync(link)
      fs.symlinkSync(foreign, link)
      assert.equal(wouldReplaceBundledCliLink({ hermes: source }, binDir), false)

      fs.unlinkSync(link)
      fs.symlinkSync(older, link)
      assert.equal(wouldReplaceBundledCliLink({ hermes: source }, binDir), true)

      const errWithCode = (code: string): NodeJS.ErrnoException =>
        Object.assign(new Error(`simulated ${code}`), { code })

      // Non-ENOENT inspection errors fail closed so callers still run compatibility gating.
      assert.equal(
        wouldReplaceBundledCliLink({ hermes: source }, binDir, {
          ...fs,
          lstatSync: (() => {
            throw errWithCode('EIO')
          }) as typeof fs.lstatSync
        }),
        true
      )
      assert.equal(
        wouldReplaceBundledCliLink({ hermes: source }, binDir, {
          ...fs,
          readlinkSync: (() => {
            throw errWithCode('EACCES')
          }) as typeof fs.readlinkSync
        }),
        true
      )
      assert.equal(
        wouldReplaceBundledCliLink({ hermes: source }, binDir, {
          ...fs,
          statSync: (() => {
            throw errWithCode('ELOOP')
          }) as typeof fs.statSync
        }),
        true
      )

      // ENOENT means no link exists yet and does not force a replacement check.
      assert.equal(
        wouldReplaceBundledCliLink({ hermes: source }, binDir, {
          ...fs,
          lstatSync: (() => {
            throw errWithCode('ENOENT')
          }) as typeof fs.lstatSync
        }),
        false
      )
      assert.equal(
        wouldReplaceBundledCliLink({ hermes: source }, binDir, {
          ...fs,
          readlinkSync: (() => {
            throw errWithCode('ENOENT')
          }) as typeof fs.readlinkSync
        }),
        false
      )
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }
)
