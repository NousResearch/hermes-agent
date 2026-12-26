import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  checkAppImageArchiveStateCompat,
  checkBundledPayloadStateCompat,
  checkMacZipArchiveStateCompat,
  checkStateCompat,
  DEFAULT_STATE_COMPAT_TIMEOUT_MS,
  defaultRunStateCompatCommand,
  formatStateCompatBlockDetail,
  formatStateCompatBlockSummary,
  parseStateCompatOutput,
  STATE_COMPAT_BLOCKED_EXIT,
  type StateCompatRunner,
  type StateCompatStamp,
  type TreeProbePayload
} from './state-compat-guard'
import { explainUpdateStop } from './update-stop-remedy'

const REPO_ROOT = path.resolve(import.meta.dirname, '../../..')
const tempDirs: string[] = []
const trackedPidFiles: string[] = []

function makeTempDir(prefix = 'hermes-state-compat-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix))
  tempDirs.push(dir)

  return dir
}

function trackPidFile(pidFile: string): string {
  trackedPidFiles.push(pidFile)

  return pidFile
}

function isPidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0)

    return true
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === 'EPERM'
  }
}

async function waitForPidExit(pid: number, timeoutMs = 2_000): Promise<boolean> {
  const deadline = Date.now() + timeoutMs

  while (Date.now() < deadline) {
    if (!isPidAlive(pid)) {
      return true
    }

    await new Promise(resolve => setTimeout(resolve, 25))
  }

  return !isPidAlive(pid)
}

function readTrackedPid(pidFile: string): number {
  const pid = Number(fs.readFileSync(pidFile, 'utf8').trim())
  expect(Number.isInteger(pid) && pid > 0).toBe(true)

  return pid
}

afterEach(() => {
  while (trackedPidFiles.length > 0) {
    const pidFile = trackedPidFiles.pop()!

    try {
      const pid = Number(fs.readFileSync(pidFile, 'utf8').trim())

      if (Number.isInteger(pid) && pid > 0) {
        process.kill(pid, 'SIGKILL')
      }
    } catch {
      // Missing file or already exited.
    }
  }

  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

function validReport(overrides: Record<string, unknown> = {}): string {
  return JSON.stringify({
    schema: 1,
    compatible: true,
    status: 'compatible',
    stop_class: null,
    target: { state: 'ok', version: '0.30.0', schema_version: 35, features: ['worker_execution'], error: null },
    profiles: [
      {
        profile: 'default',
        home: '/home/u/.hermes',
        db_path: '/home/u/.hermes/state.db',
        status: 'compatible',
        compatible: true,
        blocking_features: [],
        reason: 'compatible'
      }
    ],
    reason: 'all 1 profile(s) compatible with 0.30.0',
    ...overrides
  })
}

function seedStateDb(python: string, dbPath: string, schemaOffset: number, features: string[] = []): void {
  const script = `
import json, sqlite3, sys
from pathlib import Path
from persistence_assembly import store_schema_version
from session_rules.state_compat import FEATURE_MARKER_PREFIX, WRITER_KEY, release_for

db = Path(sys.argv[1])
offset = int(sys.argv[2])
feats = json.loads(sys.argv[3])
db.parent.mkdir(parents=True, exist_ok=True)
schema = max(1, store_schema_version() + offset)
conn = sqlite3.connect(db)
conn.executescript(
    "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER);"
    "DELETE FROM schema_version;"
    "CREATE TABLE IF NOT EXISTS state_meta (key TEXT PRIMARY KEY, value TEXT);"
    "DELETE FROM state_meta;"
)
conn.execute("INSERT INTO schema_version (version) VALUES (?)", (schema,))
for feat in feats:
    conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (f"{FEATURE_MARKER_PREFIX}{feat}", "1"))
conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (WRITER_KEY, json.dumps(release_for(schema, frozenset(feats)).to_record())))
conn.commit()
conn.close()
`
  execFileSync(python, ['-P', '-c', script, dbPath, String(schemaOffset), JSON.stringify(features)], {
    env: { ...process.env, PYTHONPATH: REPO_ROOT }
  })
}

function realPayload(python: string): TreeProbePayload {
  const root = makeTempDir('hermes-payload-')
  const sitePackages = execFileSync(python, ['-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'], {
    encoding: 'utf8'
  }).trim()

  return {
    root,
    repoDir: REPO_ROOT,
    sitePackages,
    storePython: python,
    toolsDir: path.join(root, 'tools')
  }
}

describe('checkStateCompat & parseStateCompatOutput', () => {
  it('passes valid schema: 1 JSON, passes HERMES_HOME and default args without mutating env', async () => {
    const baseEnv: NodeJS.ProcessEnv = { EXISTING: '1', HERMES_HOME: '/original' }
    const origProcessHome = process.env.HERMES_HOME
    const run = vi.fn<StateCompatRunner>(async () => ({
      exitCode: 0,
      signal: null,
      stdout: validReport(),
      stderr: ''
    }))

    const result = await checkStateCompat({
      command: '/opt/hermes/bin/hermes',
      prefixArgs: ['--quiet'],
      hermesHome: '/tmp/target-home',
      baseEnv,
      run
    })

    expect(result).toEqual({
      ok: true,
      status: 'compatible',
      targetVersion: '0.30.0',
      profilesChecked: 1,
      reason: 'all 1 profile(s) compatible with 0.30.0'
    })
    expect(run).toHaveBeenCalledWith(
      '/opt/hermes/bin/hermes',
      ['--quiet', 'update', '--check-state-compat'],
      expect.objectContaining({
        timeoutMs: DEFAULT_STATE_COMPAT_TIMEOUT_MS,
        env: expect.objectContaining({ EXISTING: '1', HERMES_HOME: '/tmp/target-home' })
      })
    )
    expect(baseEnv.HERMES_HOME).toBe('/original')
    expect(process.env.HERMES_HOME).toBe(origProcessHome)
  })

  it.each(['incompatible_downgrade', 'incompatible_upgrade'] as const)(
    'maps exit 4 %s to incompatible_saved_state with explanation, profile names, and features',
    async status => {
      const run: StateCompatRunner = async () => ({
        exitCode: STATE_COMPAT_BLOCKED_EXIT,
        signal: null,
        stdout: validReport({
          compatible: false,
          status,
          stop_class: 'incompatible_saved_state',
          reason: `1 profile(s) blocked (${status}): work`,
          profiles: [
            {
              profile: 'work',
              status,
              compatible: false,
              blocking_features: ['future_alpha', 'future_beta'],
              reason: 'missing features'
            }
          ]
        }),
        stderr: ''
      })

      const result = await checkStateCompat({ command: '/bin/hermes', hermesHome: '/home/u/.hermes', run })

      expect(result.ok).toBe(false)

      if (!result.ok) {
        expect(result.stopClass).toBe('incompatible_saved_state')
        expect(result.explanation).toEqual(explainUpdateStop('incompatible_saved_state'))
        expect(result.reason).toContain('work')
        expect(result.reason).toContain('future_alpha')
        expect(result.reason).toContain('future_beta')
        expect(formatStateCompatBlockDetail(result, 'Paused.')).toContain('future_alpha')
        expect(formatStateCompatBlockSummary(result)).toContain(result.explanation.message)
      }
    }
  )

  it('maps exit 4 unverified to state_compat_unverified with explainUpdateStop copy', async () => {
    const run: StateCompatRunner = async () => ({
      exitCode: STATE_COMPAT_BLOCKED_EXIT,
      signal: null,
      stdout: validReport({
        compatible: false,
        status: 'unverified',
        stop_class: 'state_compat_unverified',
        reason: '1 profile(s) blocked (unverified): default',
        profiles: [{ profile: 'default', status: 'unverified', compatible: false, reason: 'locked' }]
      }),
      stderr: ''
    })

    const result = await checkStateCompat({ command: '/bin/hermes', hermesHome: '/home/u/.hermes', run })
    expect(result.ok).toBe(false)

    if (!result.ok) {
      expect(result.stopClass).toBe('state_compat_unverified')
      expect(result.explanation).toEqual(explainUpdateStop('state_compat_unverified'))
      expect(result.reason).toContain('default')
    }
  })

  it('fails closed on exit 2 unknown flag, bounds stderr, and redacts secrets', async () => {
    const hugeStderr =
      'unrecognized arguments: --check-state-compat Bearer topsecret123 OPENAI_API_KEY=sk-proj-abcdefghij ' +
      'x'.repeat(2000)
    const result = parseStateCompatOutput({
      exitCode: 2,
      signal: null,
      stdout: '',
      stderr: hugeStderr
    })

    expect(result.ok).toBe(false)

    if (!result.ok) {
      expect(result.stopClass).toBe('state_compat_unverified')
      expect(result.reason).toContain('exit 2')
      expect(result.reason).toContain('unrecognized arguments')
      expect(result.reason).not.toContain('topsecret123')
      expect(result.reason).not.toContain('abcdefghij')
      expect(result.reason.length).toBeLessThan(360)
    }
  })

  it.each([
    ['timeout', { exitCode: null, signal: 'SIGTERM' as const, stdout: '', stderr: '', timedOut: true }],
    [
      'spawn ENOENT',
      {
        exitCode: null,
        signal: null,
        stdout: '',
        stderr: '',
        error: Object.assign(new Error('nope'), { code: 'ENOENT' })
      }
    ],
    ['signal kill', { exitCode: null, signal: 'SIGKILL' as const, stdout: validReport(), stderr: '' }],
    ['empty stdout', { exitCode: 0, signal: null, stdout: '   ', stderr: '' }],
    ['corrupt JSON', { exitCode: 0, signal: null, stdout: '{bad', stderr: '' }],
    ['trailing garbage', { exitCode: 0, signal: null, stdout: `${validReport()}\nextra`, stderr: '' }],
    ['array JSON', { exitCode: 0, signal: null, stdout: '[]', stderr: '' }],
    ['schema: 2', { exitCode: 0, signal: null, stdout: validReport({ schema: 2 }), stderr: '' }],
    [
      'missing schema',
      {
        exitCode: 0,
        signal: null,
        stdout: JSON.stringify({ compatible: true, status: 'compatible', profiles: [] }),
        stderr: ''
      }
    ],
    [
      'missing compatible',
      {
        exitCode: 0,
        signal: null,
        stdout: JSON.stringify({ schema: 1, status: 'compatible', profiles: [] }),
        stderr: ''
      }
    ],
    [
      'compatible: false on exit 0',
      {
        exitCode: 0,
        signal: null,
        stdout: validReport({
          compatible: false,
          status: 'incompatible_downgrade',
          stop_class: 'incompatible_saved_state'
        }),
        stderr: ''
      }
    ],
    ['compatible: true on exit 1', { exitCode: 1, signal: null, stdout: validReport(), stderr: '' }],
    [
      'missing profiles',
      {
        exitCode: 0,
        signal: null,
        stdout: JSON.stringify({ schema: 1, compatible: true, status: 'compatible' }),
        stderr: ''
      }
    ],
    ['malformed profile', { exitCode: 0, signal: null, stdout: validReport({ profiles: ['default'] }), stderr: '' }],
    [
      'compatible: true with status unverified',
      { exitCode: 0, signal: null, stdout: validReport({ status: 'unverified' }), stderr: '' }
    ],
    [
      'compatible: true with stop_class set',
      { exitCode: 0, signal: null, stdout: validReport({ stop_class: 'incompatible_saved_state' }), stderr: '' }
    ],
    [
      'compatible: true with incompatible profile status',
      {
        exitCode: 0,
        signal: null,
        stdout: validReport({
          profiles: [{ profile: 'default', status: 'incompatible_downgrade', blocking_features: ['x'] }]
        }),
        stderr: ''
      }
    ],
    [
      'compatible: true with profile compatible=false',
      {
        exitCode: 0,
        signal: null,
        stdout: validReport({ profiles: [{ profile: 'default', status: 'compatible', compatible: false }] }),
        stderr: ''
      }
    ],
    [
      'compatible: true with target.state=error',
      { exitCode: 0, signal: null, stdout: validReport({ target: { state: 'error', error: 'bad' } }), stderr: '' }
    ],
    [
      'compatible: true with missing target',
      { exitCode: 0, signal: null, stdout: validReport({ target: undefined }), stderr: '' }
    ],
    [
      'compatible: true with unknown target.state',
      { exitCode: 0, signal: null, stdout: validReport({ target: { state: 'mystery' } }), stderr: '' }
    ],
    [
      'compatible: true with empty profiles',
      { exitCode: 0, signal: null, stdout: validReport({ profiles: [] }), stderr: '' }
    ],
    [
      'compatible: true with profile missing compatible flag',
      {
        exitCode: 0,
        signal: null,
        stdout: validReport({ profiles: [{ profile: 'default', status: 'compatible' }] }),
        stderr: ''
      }
    ]
  ])('fails closed as state_compat_unverified on %s', (_label, raw) => {
    const result = parseStateCompatOutput(raw)
    expect(result.ok).toBe(false)

    if (!result.ok) {
      expect(result.stopClass).toBe('state_compat_unverified')
    }
  })

  it('fails closed on invalid inputs, throwing runner, and missing bundled payload runtime', async () => {
    const missingCmd = await checkStateCompat({ command: '', hermesHome: '/home/u/.hermes' })
    expect(missingCmd.ok).toBe(false)

    const nulHome = await checkStateCompat({ command: '/bin/hermes', hermesHome: '/home/u/\0bad' })
    expect(nulHome.ok).toBe(false)

    const throwing = await checkStateCompat({
      command: '/bin/hermes',
      hermesHome: '/home/u/.hermes',
      run: async () => {
        throw new Error('runner boom')
      }
    })
    expect(throwing.ok).toBe(false)

    const noRuntime = await checkBundledPayloadStateCompat({
      resourcesPath: '/Applications/Hermes.app/Contents/Resources',
      installStamp: { payload: 'bundled' },
      hermesHome: '/home/u/.hermes'
    })
    expect(noRuntime.ok).toBe(false)
  })
})

// A payload behind the launcher the bundles ship, whose sources no longer match their compiled files:
// only a check that loads the shipped bytecode gets an answer.
function bakedPayload(python: string): { resourcesPath: string; installStamp: StateCompatStamp } {
  const resourcesPath = makeTempDir('hermes-baked-')
  const root = path.join(resourcesPath, 'agent-payload')
  const pkg = path.join(root, 'hermes-agent', 'hermes_cli')
  const storePython = path.join(root, 'tools', 'python', 'bin', 'python3')
  fs.mkdirSync(pkg, { recursive: true })
  fs.mkdirSync(path.join(root, 'venv', 'site-packages'), { recursive: true })
  fs.mkdirSync(path.dirname(storePython), { recursive: true })
  fs.writeFileSync(storePython, `#!/bin/sh\nexec "${python}" "$@"\n`, { mode: 0o755 })
  fs.writeFileSync(path.join(pkg, '__init__.py'), '')
  fs.writeFileSync(
    path.join(pkg, 'update_state_compat.py'),
    `import hermes_cli.uncompiled\ndef run_check_state_compat(args=None):\n    print(${JSON.stringify(validReport())})\n`
  )
  fs.writeFileSync(
    path.join(pkg, 'main.py'),
    'from hermes_cli.update_state_compat import run_check_state_compat as main\n'
  )
  execFileSync(python, ['-m', 'compileall', '-q', '-f', '--invalidation-mode', 'unchecked-hash', pkg])

  fs.writeFileSync(path.join(pkg, 'uncompiled.py'), '')

  for (const module of ['update_state_compat.py', 'main.py']) {
    fs.writeFileSync(path.join(pkg, module), 'raise RuntimeError("compiled from source")\n')
  }

  const writeLauncher = [
    'import sys',
    'from pathlib import Path',
    'from scripts.build.launchers import write_launchers',
    'write_launchers(Path(sys.argv[1]), {"hermes": "hermes_cli.main:main"}, python="tools/python/bin/python3", ' +
      'repo="hermes-agent", site="venv/site-packages", target="linux-x64")'
  ].join('; ')
  execFileSync(python, ['-P', '-c', writeLauncher, root], { env: { ...process.env, PYTHONPATH: REPO_ROOT } })

  return {
    resourcesPath,
    installStamp: {
      payload: 'bundled',
      runtime: {
        repoDir: 'hermes-agent',
        toolsDir: 'tools',
        storePython: 'tools/python/bin/python3',
        sitePackages: 'venv/site-packages',
        commands: { hermes: 'bin/hermes' }
      }
    }
  }
}

function filesUnder(dir: string): string[] {
  return (fs.readdirSync(dir, { recursive: true }) as string[]).sort()
}

describe.skipIf(process.platform === 'win32')('checkBundledPayloadStateCompat on a sealed payload', () => {
  it.each([false, true])(
    'loads the shipped bytecode and writes none (inherited cache folder: %s)',
    async inheritsCacheFolder => {
      const { resourcesPath, installStamp } = bakedPayload(process.env.HERMES_PYTHON ?? 'python3')
      const cache = path.join(makeTempDir('hermes-cache-'), 'cache')
      const baseEnv: NodeJS.ProcessEnv = { ...process.env, XDG_CACHE_HOME: cache }
      delete baseEnv.PYTHONPYCACHEPREFIX

      if (inheritsCacheFolder) {
        baseEnv.PYTHONPYCACHEPREFIX = cache
      }

      const before = filesUnder(resourcesPath)
      const result = await checkBundledPayloadStateCompat({
        resourcesPath,
        installStamp,
        hermesHome: makeTempDir('hermes-home-'),
        baseEnv
      })

      expect(result).toMatchObject({ ok: true, status: 'compatible' })
      expect(filesUnder(resourcesPath)).toEqual(before)
      expect(fs.existsSync(cache)).toBe(false)
    }
  )

  it('gives a slow computer minutes, not seconds, before it reports no answer', async () => {
    const { resourcesPath, installStamp } = bakedPayload(process.env.HERMES_PYTHON ?? 'python3')
    const run = vi.fn<StateCompatRunner>(async () => ({
      exitCode: 0,
      signal: null,
      stdout: validReport(),
      stderr: ''
    }))

    await checkBundledPayloadStateCompat({ resourcesPath, installStamp, hermesHome: '/home/u/.hermes', run })

    expect(run.mock.calls[0]![2].timeoutMs).toBeGreaterThanOrEqual(120_000)
  })
})

describe('defaultRunStateCompatCommand real subprocesses', () => {
  it('captures exit 0 JSON, exit 4 incompatible, ENOENT, timeout, and stdout overflow', async () => {
    const ok = await checkStateCompat({
      command: process.execPath,
      args: ['-e', `process.stdout.write(${JSON.stringify(validReport())})`],
      hermesHome: '/tmp/h'
    })
    expect(ok.ok).toBe(true)

    const enoent = await checkStateCompat({
      command: path.join(makeTempDir(), 'definitely-missing-hermes'),
      hermesHome: '/tmp/h'
    })
    expect(enoent.ok).toBe(false)

    const timedOut = await checkStateCompat({
      command: process.execPath,
      args: ['-e', 'setTimeout(() => {}, 5000)'],
      hermesHome: '/tmp/h',
      timeoutMs: 120
    })
    expect(timedOut.ok).toBe(false)

    if (!timedOut.ok) {
      expect(timedOut.reason).toContain('timed out')
    }

    const overflow = await defaultRunStateCompatCommand(
      process.execPath,
      ['-e', 'process.stdout.write("a".repeat(20000))'],
      { env: process.env, timeoutMs: 5_000, maxBuffer: 1024 }
    )
    expect(overflow.error?.message).toContain('1024')
    expect(parseStateCompatOutput(overflow).ok).toBe(false)
  })

  it.skipIf(process.platform === 'win32')(
    'settles on timeout and kills a grandchild holding stdout/stderr open',
    async () => {
      const dir = makeTempDir('hermes-compat-gc-')
      const pidFile = trackPidFile(path.join(dir, 'gc.pid'))
      const launcher = [
        '(exec sleep 30) &',
        'gp=$!',
        `printf '%s' "$gp" > ${JSON.stringify(`${pidFile}.tmp`)} && mv ${JSON.stringify(`${pidFile}.tmp`)} ${JSON.stringify(pidFile)}`,
        'exit 0'
      ].join('\n')

      const started = Date.now()
      const result = await checkStateCompat({
        command: '/bin/sh',
        args: ['-c', launcher],
        hermesHome: dir,
        timeoutMs: 300
      })
      const elapsed = Date.now() - started

      expect(result.ok).toBe(false)

      if (!result.ok) {
        expect(result.stopClass).toBe('state_compat_unverified')
        expect(result.reason).toContain('timed out')
      }

      expect(elapsed).toBeLessThan(10_000)
      const gcPid = readTrackedPid(pidFile)
      expect(await waitForPidExit(gcPid)).toBe(true)
    },
    12_000
  )

  it.skipIf(process.platform === 'win32')(
    'escalates to SIGKILL when launcher and grandchild ignore SIGTERM while holding stdio open',
    async () => {
      const dir = makeTempDir('hermes-compat-gc-ign-')
      const pidFile = trackPidFile(path.join(dir, 'gc.pid'))
      const launcher = [
        "trap '' TERM",
        "(trap '' TERM; exec sleep 30) &",
        'gp=$!',
        `printf '%s' "$gp" > ${JSON.stringify(`${pidFile}.tmp`)} && mv ${JSON.stringify(`${pidFile}.tmp`)} ${JSON.stringify(pidFile)}`,
        'exec sleep 30'
      ].join('\n')

      const started = Date.now()
      const result = await checkStateCompat({
        command: '/bin/sh',
        args: ['-c', launcher],
        hermesHome: dir,
        timeoutMs: 300
      })
      const elapsed = Date.now() - started

      expect(result.ok).toBe(false)

      if (!result.ok) {
        expect(result.stopClass).toBe('state_compat_unverified')
        expect(result.reason).toContain('timed out')
      }

      expect(elapsed).toBeLessThan(10_000)
      const gcPid = readTrackedPid(pidFile)
      expect(await waitForPidExit(gcPid)).toBe(true)
    },
    12_000
  )

  it.skipIf(process.platform === 'win32')(
    'settles on timeout even when a detached grandchild escapes the process group and keeps stdio open',
    async () => {
      const dir = makeTempDir('hermes-compat-gc-detached-')
      const pidFile = trackPidFile(path.join(dir, 'gc.pid'))
      const script = [
        'const fs = require("node:fs");',
        'const { spawn } = require("node:child_process");',
        'const gc = spawn("sleep", ["30"], { detached: true, stdio: ["ignore", "inherit", "inherit"] });',
        `fs.writeFileSync(${JSON.stringify(`${pidFile}.tmp`)}, String(gc.pid));`,
        `fs.renameSync(${JSON.stringify(`${pidFile}.tmp`)}, ${JSON.stringify(pidFile)});`,
        'gc.unref();',
        'process.exit(0);'
      ].join(' ')

      const started = Date.now()
      const result = await checkStateCompat({
        command: process.execPath,
        args: ['-e', script],
        hermesHome: dir,
        timeoutMs: 500
      })
      const elapsed = Date.now() - started

      expect(result.ok).toBe(false)

      if (!result.ok) {
        expect(result.stopClass).toBe('state_compat_unverified')
        expect(result.reason).toContain('timed out')
      }

      expect(elapsed).toBeLessThan(10_000)
      readTrackedPid(pidFile)
    },
    12_000
  )

  it.skipIf(process.platform === 'win32')(
    'settles on stdout overflow without hanging when a grandchild holds stdout open',
    async () => {
      const dir = makeTempDir('hermes-compat-gc-overflow-')
      const pidFile = trackPidFile(path.join(dir, 'gc.pid'))
      const script = [
        'const fs = require("node:fs");',
        'const { spawn } = require("node:child_process");',
        'const gc = spawn("sleep", ["30"], { stdio: ["ignore", "inherit", "inherit"] });',
        `fs.writeFileSync(${JSON.stringify(`${pidFile}.tmp`)}, String(gc.pid));`,
        `fs.renameSync(${JSON.stringify(`${pidFile}.tmp`)}, ${JSON.stringify(pidFile)});`,
        'process.stdout.write("a".repeat(4096), () => process.exit(0));'
      ].join(' ')

      const started = Date.now()
      const overflow = await defaultRunStateCompatCommand(process.execPath, ['-e', script], {
        env: process.env,
        timeoutMs: 5_000,
        maxBuffer: 1024
      })
      const elapsed = Date.now() - started

      expect(overflow.timedOut).toBe(false)
      expect(overflow.error?.message).toContain('1024')
      expect(elapsed).toBeLessThan(4_000)
      const gcPid = readTrackedPid(pidFile)
      expect(await waitForPidExit(gcPid)).toBe(true)
    },
    10_000
  )

  it('runs real hermes update --check-state-compat via HERMES_PYTHON against compatible and incompatible state.db', async () => {
    const python = process.env.HERMES_PYTHON

    if (!python || !fs.existsSync(python)) {
      return
    }

    const hermesHome = makeTempDir('hermes-home-')
    seedStateDb(python, path.join(hermesHome, 'state.db'), 0, ['worker_execution'])

    const compat = await checkStateCompat({
      command: python,
      prefixArgs: ['-P', '-m', 'hermes_cli.main'],
      hermesHome,
      extraEnv: { PYTHONPATH: REPO_ROOT }
    })
    expect(compat.ok).toBe(true)

    seedStateDb(python, path.join(hermesHome, 'state.db'), 4, ['real_future_feature'])
    const blocked = await checkStateCompat({
      command: python,
      prefixArgs: ['-P', '-m', 'hermes_cli.main'],
      hermesHome,
      extraEnv: { PYTHONPATH: REPO_ROOT }
    })
    expect(blocked.ok).toBe(false)

    if (!blocked.ok) {
      expect(blocked.stopClass).toBe('incompatible_saved_state')
      expect(blocked.reason).toContain('real_future_feature')
    }
  })

  it.skipIf(process.platform === 'win32')(
    'inspects a staged AppImage archive statically and fails closed on symlinks, traversal, or incompatible state',
    async () => {
      const python = process.env.HERMES_PYTHON

      if (!python || !fs.existsSync(python)) {
        return
      }

      const payload = realPayload(python)
      const hermesHome = makeTempDir('hermes-home-')
      const work = makeTempDir('hermes-appimage-')
      const fakeImage = path.join(work, 'Hermes-0.30.0.AppImage')
      const sourceTree = path.join(work, 'src')
      const stampPath = path.join(sourceTree, 'resources', 'install-stamp.json')
      fs.mkdirSync(path.dirname(stampPath), { recursive: true })
      fs.writeFileSync(stampPath, JSON.stringify({ payload: 'bundled', runtime: { repoDir: 'hermes-agent' } }))

      const writeTargetFiles = (schemaVersion: number, features: string[]) => {
        const compatFile = path.join(sourceTree, 'resources/agent-payload/hermes-agent/session_rules/state_compat.py')
        const ddlFile = path.join(sourceTree, 'resources/agent-payload/hermes-agent/persistence/sqlite/_schema_ddl.py')
        fs.mkdirSync(path.dirname(compatFile), { recursive: true })
        fs.mkdirSync(path.dirname(ddlFile), { recursive: true })
        fs.writeFileSync(
          compatFile,
          `STATE_FEATURES = ${features.length > 0 ? `frozenset({${features.map(f => JSON.stringify(f)).join(', ')}})` : 'frozenset()'}\n`
        )
        fs.writeFileSync(ddlFile, `SCHEMA_VERSION = ${schemaVersion}\n`)
      }

      fs.writeFileSync(
        fakeImage,
        `#!/bin/sh
set -eu
if [ "$1" = "--appimage-extract" ]; then
  src="${sourceTree}/$2"
  dst="$PWD/squashfs-root/$2"
  if [ -e "$src" ] || [ -L "$src" ]; then
    mkdir -p "$(dirname "$dst")"
    cp -P "$src" "$dst"
  fi
  exit 0
fi
exit 2
`,
        { mode: 0o755 }
      )

      seedStateDb(python, path.join(hermesHome, 'state.db'), 0, ['worker_execution'])
      writeTargetFiles(40, ['worker_execution'])
      expect((await checkAppImageArchiveStateCompat({ archivePath: fakeImage, payload, hermesHome })).ok).toBe(true)

      // Incompatible downgrade: target lacks worker_execution and has lower schema.
      writeTargetFiles(1, [])
      const downgrade = await checkAppImageArchiveStateCompat({ archivePath: fakeImage, payload, hermesHome })
      expect(downgrade.ok).toBe(false)

      if (!downgrade.ok) {
        expect(downgrade.stopClass).toBe('incompatible_saved_state')
        expect(downgrade.reason).toContain('worker_execution')
      }

      // Pre-D7b AppImage (no state_compat.py): blocks when state.db has a declared feature marker.
      fs.rmSync(path.join(sourceTree, 'resources/agent-payload'), { recursive: true, force: true })
      const preCompatBlocked = await checkAppImageArchiveStateCompat({ archivePath: fakeImage, payload, hermesHome })
      expect(preCompatBlocked.ok).toBe(false)

      // Traversal repoDir in install-stamp.json fails closed.
      fs.writeFileSync(stampPath, JSON.stringify({ payload: 'bundled', runtime: { repoDir: '../escape' } }))
      const traversal = await checkAppImageArchiveStateCompat({ archivePath: fakeImage, payload, hermesHome })
      expect(traversal.ok).toBe(false)

      if (!traversal.ok) {
        expect(traversal.stopClass).toBe('state_compat_unverified')
      }

      // Symlink install-stamp.json fails closed.
      const outside = path.join(work, 'outside.json')
      fs.writeFileSync(outside, JSON.stringify({ payload: 'bundled', runtime: { repoDir: 'hermes-agent' } }))
      fs.unlinkSync(stampPath)
      fs.symlinkSync(outside, stampPath)
      const sym = await checkAppImageArchiveStateCompat({ archivePath: fakeImage, payload, hermesHome })
      expect(sym.ok).toBe(false)
    }
  )

  it('inspects a macOS Squirrel ZIP archive statically and fails closed on duplicates, symlinks, or incompatible state', async () => {
    const python = process.env.HERMES_PYTHON

    if (!python || !fs.existsSync(python)) {
      return
    }

    const payload = realPayload(python)
    const hermesHome = makeTempDir('hermes-home-')
    const work = makeTempDir('hermes-zip-')
    seedStateDb(python, path.join(hermesHome, 'state.db'), 0, ['worker_execution'])

    const buildZip = (zipPath: string, entries: Array<{ name: string; content: string; mode?: number }>) => {
      const script = `
import json, sys, zipfile
zip_path = sys.argv[1]
entries = json.loads(sys.argv[2])
with zipfile.ZipFile(zip_path, "w") as zf:
    for item in entries:
        info = zipfile.ZipInfo(item["name"])
        if "mode" in item:
            info.external_attr = item["mode"] << 16
        zf.writestr(info, item["content"])
`
      execFileSync(python, ['-P', '-c', script, zipPath, JSON.stringify(entries)])
    }

    const stamp = JSON.stringify({ payload: 'bundled', runtime: { repoDir: 'hermes-agent' } })
    const okZip = path.join(work, 'ok.zip')
    buildZip(okZip, [
      { name: 'Hermes Agent.app/Contents/Resources/install-stamp.json', content: stamp },
      {
        name: 'Hermes Agent.app/Contents/Resources/agent-payload/hermes-agent/session_rules/state_compat.py',
        content: 'STATE_FEATURES = frozenset({"worker_execution"})\n'
      },
      {
        name: 'Hermes Agent.app/Contents/Resources/agent-payload/hermes-agent/persistence/sqlite/_schema_ddl.py',
        content: 'SCHEMA_VERSION = 40\n'
      }
    ])
    expect((await checkMacZipArchiveStateCompat({ archivePath: okZip, payload, hermesHome })).ok).toBe(true)

    const badZip = path.join(work, 'bad.zip')
    buildZip(badZip, [
      { name: 'Hermes Agent.app/Contents/Resources/install-stamp.json', content: stamp },
      {
        name: 'Hermes Agent.app/Contents/Resources/agent-payload/hermes-agent/session_rules/state_compat.py',
        content: 'STATE_FEATURES = frozenset()\n'
      },
      {
        name: 'Hermes Agent.app/Contents/Resources/agent-payload/hermes-agent/persistence/sqlite/_schema_ddl.py',
        content: 'SCHEMA_VERSION = 1\n'
      }
    ])
    const badRes = await checkMacZipArchiveStateCompat({ archivePath: badZip, payload, hermesHome })
    expect(badRes.ok).toBe(false)

    if (!badRes.ok) {
      expect(badRes.stopClass).toBe('incompatible_saved_state')
      expect(badRes.reason).toContain('worker_execution')
    }

    const dupZip = path.join(work, 'dup.zip')
    buildZip(dupZip, [
      { name: 'Hermes Agent.app/Contents/Resources/install-stamp.json', content: stamp },
      { name: 'Hermes Agent.app/Contents/Resources/install-stamp.json', content: stamp }
    ])
    const dupRes = await checkMacZipArchiveStateCompat({ archivePath: dupZip, payload, hermesHome })
    expect(dupRes.ok).toBe(false)

    if (!dupRes.ok) {
      expect(dupRes.stopClass).toBe('state_compat_unverified')
    }

    const symZip = path.join(work, 'sym.zip')
    buildZip(symZip, [
      { name: 'Hermes Agent.app/Contents/Resources/install-stamp.json', content: stamp },
      {
        name: 'Hermes Agent.app/Contents/Resources/agent-payload/hermes-agent/session_rules/state_compat.py',
        content: '/etc/passwd',
        mode: 0o120777
      }
    ])
    const symRes = await checkMacZipArchiveStateCompat({ archivePath: symZip, payload, hermesHome })
    expect(symRes.ok).toBe(false)

    if (!symRes.ok) {
      expect(symRes.stopClass).toBe('state_compat_unverified')
    }
  })
})
