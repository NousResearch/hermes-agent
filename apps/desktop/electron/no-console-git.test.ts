import assert from 'node:assert/strict'
import { ChildProcess, execFileSync } from 'node:child_process'
import fs from 'node:fs'
import { connect } from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { buildSync } from 'esbuild'
import { afterAll, beforeAll, expect, test, vi } from 'vitest'

import { windowsGitCandidates, windowsGitEnv } from './git-binary-candidates'
import { registerGitIpc } from './git-ipc'
import {
  CREATE_NO_WINDOW,
  execGit,
  hiddenGitSpawnSpec,
  killTimedGitChildren,
  NO_CONSOLE_GIT_SCRIPT,
  planNoConsoleGitSpawn,
  resolveNoConsolePython,
  setNoConsoleGitRoots,
  simpleGitBinary
} from './no-console-git'
import { binaryRuns } from './select-runnable-binary'

const handlers = vi.hoisted(() => new Map<string, (...args: unknown[]) => Promise<unknown>>())
vi.mock('electron', () => ({
  ipcMain: { handle: (name: string, handler: (...args: unknown[]) => Promise<unknown>) => handlers.set(name, handler) }
}))

const python =
  process.env.HERMES_TEST_PYTHON || process.env.HERMES_PYTHON || (process.platform === 'win32' ? 'python' : 'python3')
const gitArgs = ['-c', 'windows.appendAtomically=false', 'merge-base', '--is-ancestor', 'origin/main', 'HEAD']
const gitBin = 'C:\\Program Files\\Git\\cmd\\git.exe'

// Exercise the production worker, including the timeout, output cap and
// app-quit tests below. It has its own Node module and child process state.
let workerSource: string
beforeAll(() => {
  if (process.platform === 'win32') {
    workerSource = buildSync({
      entryPoints: [fileURLToPath(new URL('./git-worker.ts', import.meta.url))],
      platform: 'node',
      target: 'node20',
      format: 'cjs',
      bundle: true,
      write: false,
      minify: true
    }).outputFiles[0].text
    vi.stubGlobal('__HERMES_GIT_WORKER__', workerSource)
  }
})

afterAll(() => {
  killTimedGitChildren()
  vi.unstubAllGlobals()
})

function registerReads(cwd: string) {
  registerGitIpc({
    resolveGitBinary: async () => 'git',
    resolveGhBinary: async () => process.execPath,
    root: cwd,
    primaryProfileKey: () => 'default',
    windowConnectionRoutes: new Map()
  })
  return (name: string, ...args: string[]) => handlers.get('hermes:git:' + name)!({}, cwd, ...args)
}

test.runIf(process.platform === 'win32')(
  'Windows status and PR lookups return live results without starting children on the caller',
  async () => {
    const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'git-worker-'))
    const git = (...args: string[]) => execFileSync('git', args, { cwd, windowsHide: true, stdio: 'pipe' })
    const invoke = registerReads(cwd)

    try {
      git('init', '-b', 'main')
      fs.writeFileSync(path.join(cwd, 'tracked.txt'), 'first\n')
      // Node stands in for gh. No network or credentials are needed.
      fs.writeFileSync(path.join(cwd, 'auth'), 'process.exit(0)')
      fs.writeFileSync(path.join(cwd, 'pr'), 'console.log(JSON.stringify({url:"https://example.invalid/1",number:1}))')
      git('add', '.')
      git(
        '-c',
        'user.name=Fixture',
        '-c',
        'user.email=test@example.invalid',
        '-c',
        'commit.gpgsign=false',
        'commit',
        '-m',
        'initial'
      )
      const head = git('rev-parse', 'HEAD').toString().trim()
      fs.appendFileSync(path.join(cwd, 'tracked.txt'), 'second\n')
      const launches = vi.spyOn(ChildProcess.prototype, 'emit')
      try {
        expect(await binaryRuns(process.execPath)).toBe(true)
        const [status, ship, diff] = await Promise.all([
          invoke('repoStatus'),
          invoke('review:shipInfo'),
          invoke('fileDiff', 'tracked.txt')
        ])
        expect(status).toMatchObject({ branch: 'main', changed: 1, added: 1 })
        expect(ship).toMatchObject({ ghReady: true, pr: { number: 1 } })
        expect(diff).toContain('+second')
        const current = await execGit('git', ['rev-parse', 'HEAD'], { cwd })
        expect(current.code).toBe(0)
        expect(current.stdout.trim()).toBe(head)
        fs.writeFileSync(path.join(cwd, 'new.txt'), 'new\n')
        expect(await invoke('repoStatus')).toMatchObject({ changed: 2, untracked: 1 })
        expect(launches).not.toHaveBeenCalledWith('spawn')
      } finally {
        launches.mockRestore()
      }
    } finally {
      handlers.clear()
      fs.rmSync(cwd, { recursive: true, force: true })
    }
  },
  60_000
)

// A node "git" that spawns a grandchild owning a TCP listener, then hangs:
// the listener only goes away if the whole tree is killed.
function hangingTreeFixture() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'git-timeout-'))
  const ready = path.join(dir, 'ready.json')
  const fixture = path.join(dir, 'hang.cjs')

  fs.writeFileSync(
    fixture,
    `
    const { spawn } = require('node:child_process');
    const worker = String.raw\`const fs = require('node:fs');
      const server = require('node:net').createServer(socket => socket.end());
      server.listen(0, '127.0.0.1', () => {
        fs.writeFileSync(process.argv[1] + '.tmp', JSON.stringify({ port: server.address().port }));
        fs.renameSync(process.argv[1] + '.tmp', process.argv[1]);
        // A failing test releases its own fixture by removing the marker.
        setInterval(() => { if (!fs.existsSync(process.argv[1])) process.exit(0) }, 250).unref();
      });\`;
    spawn(process.execPath, ['-e', worker, process.argv[2]], { stdio: 'inherit', windowsHide: true });
  `
  )

  if (process.platform === 'win32') {
    const exe = execFileSync(python, ['-c', 'import sys; print(sys.executable)'], {
      encoding: 'utf8',
      windowsHide: true
    }).trim()
    vi.stubEnv('HERMES_DESKTOP_PYTHON', exe)
  }

  const listening = (port: number): Promise<boolean> =>
    new Promise(resolve => {
      const socket = connect(port, '127.0.0.1')

      const done = (alive: boolean) => {
        socket.destroy()
        resolve(alive)
      }

      socket.once('connect', () => done(true))
      socket.once('error', () => done(false))
      socket.setTimeout(2000, () => done(true))
    })

  const port = async (): Promise<number> => {
    await vi.waitFor(() => expect(fs.existsSync(ready)).toBe(true), { timeout: 5000 })

    return JSON.parse(fs.readFileSync(ready, 'utf8')).port
  }

  const cleanup = () => {
    vi.unstubAllEnvs()
    fs.rmSync(dir, { recursive: true, force: true })
  }

  return { args: [fixture, ready], dir, cleanup, listening, port }
}

test('a timed-out git command reaps descendants, including the Windows Python host', async () => {
  const tree = hangingTreeFixture()

  try {
    const success = await execGit(process.execPath, ['-e', 'process.stdout.write("ok")'], { timeoutMs: 5000 })
    expect(success).toMatchObject({ code: 0, stdout: 'ok' })

    const error = await execGit(process.execPath, tree.args, { timeoutMs: 5000 }).catch(error => error)
    const port = await tree.port()
    await vi.waitFor(async () => expect(await tree.listening(port)).toBe(false), { timeout: 3000 })
    expect(error).toMatchObject({ code: 'ETIMEDOUT' })
  } finally {
    tree.cleanup()
  }
}, 20_000)

test('a git command whose output passes its byte limit is killed instead of buffered', async () => {
  // Two-byte characters: the limit counts bytes, not string length.
  const flood = 'setInterval(() => process.stdout.write("é".repeat(32768)), 1)'
  const started = Date.now()

  const error = await execGit(process.execPath, ['-e', flood], { timeoutMs: 15_000, maxOutputBytes: 1024 * 1024 }).catch(
    error => error
  )

  expect(error).toMatchObject({ code: 'EMAXBUFFER' })
  expect(Date.now() - started).toBeLessThan(10_000)

  const small = await execGit(process.execPath, ['-e', 'process.stdout.write("é".repeat(400))'], { maxOutputBytes: 800 })
  expect(small).toMatchObject({ code: 0, stdout: 'é'.repeat(400) })

  const over = await execGit(process.execPath, ['-e', 'process.stdout.write("é".repeat(401))'], { maxOutputBytes: 800 }).catch(
    error => error
  )
  expect(over).toMatchObject({ code: 'EMAXBUFFER' })
}, 20_000)

test('a character split across two output chunks decodes whole', async () => {
  const split = 'process.stdout.write(Buffer.from([0xc3])); setTimeout(() => process.stdout.write(Buffer.from([0xa9])), 50)'

  const result = await execGit(process.execPath, ['-e', split], { maxOutputBytes: 2 })
  expect(result).toMatchObject({ code: 0, stdout: 'é' })
})

test('app quit kills a timed git command still running, descendants included', async () => {
  const tree = hangingTreeFixture()

  try {
    const pending = execGit(process.execPath, tree.args, { timeoutMs: 60_000 }).catch(error => error)
    const port = await tree.port()
    expect(await tree.listening(port)).toBe(true)

    killTimedGitChildren()

    await vi.waitFor(async () => expect(await tree.listening(port)).toBe(false), { timeout: 3000 })
    await pending
  } finally {
    tree.cleanup()
  }
}, 20_000)

test.runIf(process.platform === 'win32')('quit reaps a pending gh read and its descendants', async () => {
  const tree = hangingTreeFixture()
  const invoke = registerReads(tree.dir)
  try {
    fs.writeFileSync(
      path.join(tree.dir, 'auth'),
      `process.argv[2] = ${JSON.stringify(tree.args[1])}; require('./hang.cjs')`
    )
    const pending = invoke('review:shipInfo').catch(error => error)
    const port = await tree.port()
    expect(await tree.listening(port)).toBe(true)
    killTimedGitChildren()
    await vi.waitFor(async () => expect(await tree.listening(port)).toBe(false), { timeout: 3000 })
    expect(await pending).toBeInstanceOf(Error)
  } finally {
    handlers.clear()
    tree.cleanup()
  }
})

test.runIf(process.platform === 'win32')(
  'a worker failure reaps its tree and the next read starts afresh',
  async () => {
    killTimedGitChildren()
    const tree = hangingTreeFixture()
    const trigger = path.join(tree.dir, 'fail')
    try {
      // Crash only once the grandchild is listening. This failure is outside
      // the worker's request handler and never sends the normal quit message.
      vi.stubGlobal(
        '__HERMES_GIT_WORKER__',
        workerSource +
          `
      ;setInterval(() => {
        if (require('node:fs').existsSync(${JSON.stringify(trigger)})) throw new Error('worker fault')
      }, 20)
    `
      )
      const failed = expect(execGit(process.execPath, tree.args, { timeoutMs: 60_000 })).rejects.toThrow('worker fault')
      const port = await tree.port()
      expect(await tree.listening(port)).toBe(true)
      fs.writeFileSync(trigger, '')
      await failed
      await vi.waitFor(async () => expect(await tree.listening(port)).toBe(false), { timeout: 3000 })
      vi.stubGlobal('__HERMES_GIT_WORKER__', workerSource)
      await expect(execGit('git', ['--version'])).resolves.toMatchObject({
        code: 0,
        stdout: expect.stringMatching(/^git version/)
      })
    } finally {
      vi.stubGlobal('__HERMES_GIT_WORKER__', workerSource)
      killTimedGitChildren()
      tree.cleanup()
    }
  }
)

test('windows git spawn uses a CREATE_NO_WINDOW host and does not rewrite git argv', () => {
  const plan = planNoConsoleGitSpawn({
    gitBin,
    args: gitArgs,
    isWindows: true,
    pythonBin: 'C:\\hermes\\venv\\Scripts\\python.exe',
    scriptPath: 'C:\\hermes\\no-console-git.py',
    env: { GIT_TERMINAL_PROMPT: '0', PATH: 'C:\\Windows' }
  })

  assert.equal(plan.command, 'C:\\hermes\\venv\\Scripts\\python.exe')
  assert.deepEqual(plan.args, ['C:\\hermes\\no-console-git.py', ...gitArgs])
  assert.equal(plan.env.HERMES_GIT_ARGV0, JSON.stringify(gitBin))
  assert.equal(plan.env.GIT_TERMINAL_PROMPT, '0')
  assert.equal(plan.env.LANGUAGE, 'C')
  assert.equal(plan.windowsHide, true)
  assert.deepEqual(plan.stdio, ['ignore', 'pipe', 'pipe'])
  assert.equal(plan.creationFlags, CREATE_NO_WINDOW)
  assert.equal(CREATE_NO_WINDOW, 0x08000000)
})

test('non-windows git spawn keeps the git binary and argv', () => {
  const plan = planNoConsoleGitSpawn({
    gitBin: '/usr/bin/git',
    args: ['status', '--porcelain'],
    isWindows: false,
    pythonBin: '/usr/bin/python3',
    scriptPath: '/tmp/host.py'
  })

  assert.equal(plan.command, '/usr/bin/git')
  assert.deepEqual(plan.args, ['status', '--porcelain'])
  assert.equal(plan.creationFlags, 0)
  assert.equal(plan.env.LANGUAGE, 'C')
})

test('bundled Git uses the stamped console Python even with a separate Hermes venv', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-git-pair-'))
  const toolsDir = path.join(dir, 'WindowsApps', 'Hermes', 'agent-payload', 'binary-store')
  const storePython = path.join(toolsDir, 'custom-runtime', 'python.exe')
  const payload = { toolsDir, storePython }
  const external = path.join(dir, '.venv', 'Scripts', 'python.exe')
  const bundled = path.join(toolsDir, 'git-1', 'cmd', 'git.exe')
  const deep = path.join(toolsDir, 'git-1', 'ucrt64', 'bin', 'git.exe')
  const args = ['clone', '--depth', '1', 'https://example.org/plugin.git']
  const spec = (git: string) => hiddenGitSpawnSpec(git, args, { isWindows: true, env: {} })

  try {
    for (const file of [storePython, external, bundled, deep]) {
      fs.mkdirSync(path.dirname(file), { recursive: true })
      fs.writeFileSync(file, '')
    }

    vi.spyOn(os, 'tmpdir').mockReturnValue(dir)
    vi.stubEnv('HERMES_DESKTOP_PYTHON', external)
    setNoConsoleGitRoots([], payload)
    const candidates = windowsGitCandidates(windowsGitEnv({}, toolsDir), fs)
    assert.equal(candidates.find(fs.existsSync), bundled)

    for (const git of [bundled, deep]) {
      const plan = spec(git)
      assert.equal(plan.command, storePython)
      assert.equal(plan.options.env?.HERMES_GIT_ARGV0, JSON.stringify(git))
      assert.ok(fs.existsSync(plan.args[0]))
      assert.deepEqual(plan.args.slice(1), args)
      assert.equal(plan.creationFlags, CREATE_NO_WINDOW)
      assert.equal(plan.options.windowsHide, true)
    }

    assert.equal(hiddenGitSpawnSpec(bundled, args, { isWindows: false }).command, bundled)
    assert.equal(spec(gitBin).command, external)
    assert.equal(spec(path.join(`${toolsDir}-other`, 'git.exe')).command, external)
    setNoConsoleGitRoots([])
    assert.equal(spec(bundled).command, external)

    const pythonw = path.join(toolsDir, 'pythonw.exe')
    fs.writeFileSync(pythonw, '')
    setNoConsoleGitRoots([], { toolsDir, storePython: pythonw })
    assert.equal(spec(bundled).command, external)

    setNoConsoleGitRoots([], payload)
    fs.unlinkSync(storePython)
    assert.equal(spec(bundled).command, external)
    vi.stubEnv('HERMES_DESKTOP_PYTHON', undefined)
    vi.stubEnv('HERMES_DESKTOP_HERMES_ROOT', undefined)
    const direct = spec(bundled)
    assert.equal(direct.command, bundled)
    assert.deepEqual(direct.args, args)
  } finally {
    setNoConsoleGitRoots([])
    vi.unstubAllEnvs()
    vi.restoreAllMocks()
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('missing python does not rewrite git argv', () => {
  const plan = planNoConsoleGitSpawn({
    gitBin: 'git.exe',
    args: gitArgs,
    isWindows: true,
    pythonBin: null,
    scriptPath: 'C:\\hermes\\no-console-git.py'
  })

  assert.equal(plan.command, 'git.exe')
  assert.deepEqual(plan.args, gitArgs)
})

test('simple-git binary is the python host tuple on windows', () => {
  assert.deepEqual(
    simpleGitBinary('git.exe', {
      isWindows: true,
      pythonBin: 'C:\\hermes\\venv\\Scripts\\python.exe',
      scriptPath: 'C:\\hermes\\no-console-git.py'
    }),
    ['C:\\hermes\\venv\\Scripts\\python.exe', 'C:\\hermes\\no-console-git.py']
  )
})

test('python resolver skips pythonw and the WindowsApps stub', () => {
  const python = resolveNoConsolePython({
    isWindows: true,
    env: {
      HERMES_DESKTOP_PYTHON: 'C:\\Users\\me\\AppData\\Local\\Microsoft\\WindowsApps\\python.exe',
      HERMES_DESKTOP_HERMES_ROOT: 'D:\\hermes'
    },
    roots: ['E:\\src'],
    fileExists: () => true
  })

  assert.equal(python, path.win32.join('D:\\hermes', '.venv', 'Scripts', 'python.exe'))
  assert.equal(
    resolveNoConsolePython({
      isWindows: true,
      env: { HERMES_DESKTOP_PYTHON: 'C:\\hermes\\venv\\Scripts\\pythonw.exe' },
      roots: [],
      fileExists: () => true
    }),
    null
  )
  assert.equal(
    resolveNoConsolePython({
      isWindows: true,
      env: { HERMES_DESKTOP_PYTHON: 'C:\\Users\\me\\AppData\\Local\\Microsoft\\WindowsApps\\python.exe' },
      roots: [],
      fileExists: () => true
    }),
    null
  )
})

test('host script forwards git argv unchanged and sets CREATE_NO_WINDOW', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-no-console-git-'))

  try {
    const script = path.join(dir, 'host.py')

    fs.writeFileSync(script, NO_CONSOLE_GIT_SCRIPT)

    const out = execFileSync(python, [script, ...gitArgs], {
      encoding: 'utf8',
      windowsHide: true,
      env: {
        ...process.env,
        HERMES_GIT_ARGV0: JSON.stringify(gitBin),
        HERMES_GIT_DRY_RUN: '1',
        HERMES_GIT_NO_CONSOLE: '1'
      }
    })

    const parsed = JSON.parse(out)

    assert.deepEqual(parsed.argv, [gitBin, ...gitArgs])
    assert.equal(parsed.creationflags, CREATE_NO_WINDOW)
  } finally {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

test.runIf(process.platform === 'win32')(
  'a git request at quit still reaches the promise rejection handler',
  async () => {
    const git = await import('./no-console-git')
    vi.stubGlobal('__HERMES_GIT_WORKER__', workerSource)
    try {
      await git.stopGitWorkerForQuit()
      await expect(
        git.execGit('git', ['status']).then(
          () => 'ok',
          () => 'fallback'
        )
      ).resolves.toBe('fallback')
    } finally {
      vi.unstubAllGlobals()
    }
  }
)
