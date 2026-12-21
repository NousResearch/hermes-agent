import assert from 'node:assert/strict'

import { test } from 'vitest'

import { stopBackendChild } from './backend-child'
import { createLocalBackendLifecycle } from './local-backend-lifecycle'
import { hiddenWindowsChildOptions, windowsShellCommand } from './windows-child-options'

// #74064: cmd.exe truncates a shell:true command line at the first space in
// the executable token, so a spaced install path (C:\Users\John Doe\...) must
// be quoted before it reaches the shell. Direct execution (shell:false) and
// non-Windows platforms are unchanged.
test('windowsShellCommand quotes a spaced Windows shell command', () => {
  const command = String.raw`C:\Users\First Last\AppData\Local\hermes\hermes.cmd`

  assert.equal(windowsShellCommand(command, true, true), `"${command}"`)
})

test('windowsShellCommand leaves direct execution and non-Windows commands unchanged', () => {
  const command = String.raw`C:\Users\First Last\AppData\Local\hermes\hermes.cmd`

  assert.equal(windowsShellCommand(command, false, true), command)
  assert.equal(windowsShellCommand(command, true, false), command)
})

test('windowsShellCommand never double-quotes an already-quoted command', () => {
  const command = String.raw`"C:\Users\First Last\hermes.cmd"`

  assert.equal(windowsShellCommand(command, true, true), command)
})

test('windowsShellCommand passes an empty command through untouched', () => {
  assert.equal(windowsShellCommand('', true, true), '')
})

test('hiddenWindowsChildOptions adds windowsHide:true on Windows when unset', () => {
  assert.deepEqual(hiddenWindowsChildOptions({}, true), { windowsHide: true })
})

test('hiddenWindowsChildOptions preserves an existing windowsHide:false on Windows', () => {
  assert.deepEqual(hiddenWindowsChildOptions({ windowsHide: false }, true), { windowsHide: false })
})

test('hiddenWindowsChildOptions leaves options unchanged off Windows', () => {
  assert.deepEqual(hiddenWindowsChildOptions({}, false), {})
  assert.deepEqual(hiddenWindowsChildOptions({ stdio: 'ignore' }, false), { stdio: 'ignore' })
})

test('hiddenWindowsChildOptions merges windowsHide alongside other options on Windows', () => {
  assert.deepEqual(hiddenWindowsChildOptions({ encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }, true), {
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'ignore'],
    windowsHide: true
  })
})

function makeChild(overrides: Partial<{ pid: number | null; killed: boolean }> = {}) {
  const calls: string[] = []

  return {
    calls,
    child: {
      kill: (signal: string) => {
        calls.push(signal)
      },
      killed: overrides.killed ?? false,
      pid: 'pid' in overrides ? overrides.pid : 1234
    }
  }
}

test('stopBackendChild tree-kills on Windows when the child has a pid', async () => {
  const { child, calls } = makeChild({ pid: 4242 })
  const treeKillCalls: number[] = []

  await stopBackendChild(child, {
    forceKillProcessTree: (pid: number) => {
      treeKillCalls.push(pid)
    },
    isWindows: true
  })

  assert.deepEqual(treeKillCalls, [4242])
  assert.deepEqual(calls, [], 'SIGTERM must not be sent when the Windows tree-kill path is taken')
})

test('stopBackendChild group-SIGTERMs on POSIX (negative pgid) when the child has a pid', async () => {
  const { child, calls } = makeChild({ pid: 4242 })
  const treeKillCalls: number[] = []
  const groupKills: Array<[number, string]> = []

  await stopBackendChild(child, {
    forceKillProcessTree: (pid: number) => {
      treeKillCalls.push(pid)
    },
    isWindows: false,
    killGroup: (pgid, signal) => groupKills.push([pgid, signal])
  })

  assert.deepEqual(groupKills, [[-4242, 'SIGTERM']], 'must signal the whole process group')
  assert.deepEqual(calls, [], 'direct child.kill must not run when the group send succeeds')
  assert.deepEqual(treeKillCalls, [], 'tree-kill must not run off Windows')
})

test('stopBackendChild falls back to direct SIGTERM on POSIX when the group send throws', async () => {
  const { child, calls } = makeChild({ pid: 4242 })

  await stopBackendChild(child, {
    forceKillProcessTree: () => {},
    isWindows: false,
    killGroup: () => {
      throw new Error('ESRCH: no such process group')
    }
  })

  assert.deepEqual(calls, ['SIGTERM'], 'must fall back to signalling the direct child')
})

test('stopBackendChild falls back to SIGTERM on Windows when the pid is not an integer', async () => {
  const { child, calls } = makeChild({ pid: null })
  const treeKillCalls: number[] = []

  await stopBackendChild(child, {
    forceKillProcessTree: (pid: number) => {
      treeKillCalls.push(pid)
    },
    isWindows: true
  })

  assert.deepEqual(calls, ['SIGTERM'])
  assert.deepEqual(treeKillCalls, [])
})

test('stopBackendChild is a no-op for an already-killed child', async () => {
  const { child, calls } = makeChild({ killed: true })
  const treeKillCalls: number[] = []

  await stopBackendChild(child, {
    forceKillProcessTree: (pid: number) => {
      treeKillCalls.push(pid)
    },
    isWindows: true
  })

  assert.deepEqual(calls, [])
  assert.deepEqual(treeKillCalls, [])
})

test('stopBackendChild is a no-op for a null/undefined child', async () => {
  const treeKillCalls: number[] = []

  await assert.doesNotReject(async () => {
    await stopBackendChild(null, {
      forceKillProcessTree: (pid: number) => {
        treeKillCalls.push(pid)
      },
      isWindows: true
    })
    await stopBackendChild(undefined, {
      forceKillProcessTree: (pid: number) => {
        treeKillCalls.push(pid)
      },
      isWindows: true
    })
  })
  assert.deepEqual(treeKillCalls, [])
})

test('stopBackendChild swallows errors thrown by the kill strategy', async () => {
  const child = {
    kill: () => {
      throw new Error('ESRCH: no such process')
    },
    killed: false,
    pid: 99
  }

  await assert.doesNotReject(async () => {
    await stopBackendChild(child, {
      forceKillProcessTree: () => {},
      isWindows: false
    })
  })
})

test('Windows shutdown tree-kills before waiting, and joins an overlapping stop', async (): Promise<void> => {
  const primary = makeChild({ pid: 101 })
  const events: string[] = []
  let exit!: () => void
  let release!: () => void
  const taskkill = new Promise<void>(resolve => {
    release = resolve
  })
  let waiting!: () => void
  const waitStarted = new Promise<void>(resolve => {
    waiting = resolve
  })

  const lifecycle = createLocalBackendLifecycle<typeof primary.child>({
    stopChild: (child: typeof primary.child): Promise<void> =>
      stopBackendChild(child, {
        forceKillProcessTree: (pid: number): Promise<void> => {
          events.push(`tree:${pid}`)
          return taskkill
        },
        isWindows: true
      }),
    waitForExit: (): Promise<void> =>
      new Promise<void>((resolve: () => void): void => {
        events.push('wait')
        waiting()
        exit = resolve
      }),
    cancelSetup: (): void => {}
  })

  const child = lifecycle.spawn((): typeof primary.child => primary.child)
  const stopped = lifecycle.stop(child)
  assert.equal(lifecycle.stop(child), stopped)
  const shutdown = lifecycle.shutdown()
  assert.deepEqual(events, ['tree:101'])
  release()
  await waitStarted
  assert.deepEqual(events, ['tree:101', 'wait'])
  assert.deepEqual(primary.calls, [], 'taskkill must enumerate descendants before the root can exit')
  exit()
  await Promise.all([stopped, shutdown])
})
