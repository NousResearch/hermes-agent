import { describe, expect, it, vi } from 'vitest'

import { finishWindowsCloseStop, type RuntimeLock } from './close-stop-kill'
import {
  createSingleFlightSweep,
  forceKillProcessTreeAsync,
  listWindowsProcessesAsync,
  parseWindowsProcessScanJson,
  prepareWindowsCloseStopKills,
  scanWindowsProcessesAsync,
  WINDOWS_PROCESS_SCAN_MAX_BUFFER,
  WINDOWS_PROCESS_SCAN_TIMEOUT_MS,
  type WindowsProcessExecFile
} from './windows-process-scan'

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void

  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, reject, resolve }
}

describe('parseWindowsProcessScanJson', () => {
  it('normalizes a single PowerShell JSON object into a one-element array', () => {
    const raw = JSON.stringify({
      ProcessId: 4242,
      ExecutablePath: 'C:\\Hermes\\venv\\Scripts\\pythonw.exe',
      CommandLine: 'pythonw.exe -m hindsight_api.main --daemon'
    })

    expect(parseWindowsProcessScanJson(raw)).toEqual([
      {
        ProcessId: 4242,
        ExecutablePath: 'C:\\Hermes\\venv\\Scripts\\pythonw.exe',
        CommandLine: 'pythonw.exe -m hindsight_api.main --daemon'
      }
    ])
  })

  it('preserves a JSON array of process entries and filters non-object elements', () => {
    const raw = JSON.stringify([
      { ProcessId: 101, ExecutablePath: 'C:\\a.exe', CommandLine: 'a.exe' },
      null,
      'stray',
      { ProcessId: 202, ExecutablePath: 'C:\\b.exe', CommandLine: 'b.exe' }
    ])

    expect(parseWindowsProcessScanJson(raw)).toEqual([
      { ProcessId: 101, ExecutablePath: 'C:\\a.exe', CommandLine: 'a.exe' },
      { ProcessId: 202, ExecutablePath: 'C:\\b.exe', CommandLine: 'b.exe' }
    ])
  })

  it('returns an empty array for empty, whitespace, null, primitive, or malformed output', () => {
    expect(parseWindowsProcessScanJson('')).toEqual([])
    expect(parseWindowsProcessScanJson('   \r\n\t  ')).toEqual([])
    expect(parseWindowsProcessScanJson('null')).toEqual([])
    expect(parseWindowsProcessScanJson('42')).toEqual([])
    expect(parseWindowsProcessScanJson('"unexpected"')).toEqual([])
    expect(parseWindowsProcessScanJson('true')).toEqual([])
    expect(parseWindowsProcessScanJson('{truncated-json')).toEqual([])
    expect(parseWindowsProcessScanJson('WARNING: non-json output')).toEqual([])
  })
})

describe('scanWindowsProcessesAsync', () => {
  it('invokes PowerShell asynchronously with hidden window options without blocking the event loop', async () => {
    const pending = deferred<{ stdout: string }>()
    const execFileAsync = vi.fn<WindowsProcessExecFile>(() => pending.promise)

    const scanPromise = scanWindowsProcessesAsync({ execFileAsync, isWindows: true })

    // Verify the main loop stays responsive while PowerShell is pending.
    let timerRan = false
    await new Promise<void>(resolve => {
      setTimeout(() => {
        timerRan = true
        resolve()
      }, 0)
    })

    expect(timerRan).toBe(true)
    expect(execFileAsync).toHaveBeenCalledTimes(1)

    const [file, args, options] = execFileAsync.mock.calls[0]
    expect(file).toBe('powershell')
    expect(args.slice(0, 3)).toEqual(['-NoProfile', '-NonInteractive', '-Command'])
    expect(args[3]).toContain('Get-CimInstance Win32_Process')
    expect(args[3]).toContain('ConvertTo-Json -Compress')
    expect(options).toEqual({
      encoding: 'utf8',
      maxBuffer: WINDOWS_PROCESS_SCAN_MAX_BUFFER,
      timeout: WINDOWS_PROCESS_SCAN_TIMEOUT_MS,
      windowsHide: true
    })

    pending.resolve({
      stdout: JSON.stringify({
        ProcessId: 777,
        ExecutablePath: 'C:\\Hermes\\venv\\Scripts\\hermes.exe',
        CommandLine: 'hermes.exe gateway run'
      })
    })

    await expect(scanPromise).resolves.toEqual([
      {
        ProcessId: 777,
        ExecutablePath: 'C:\\Hermes\\venv\\Scripts\\hermes.exe',
        CommandLine: 'hermes.exe gateway run'
      }
    ])
  })

  it('is a no-op off Windows and does not spawn a child process', async () => {
    const execFileAsync = vi.fn<WindowsProcessExecFile>()

    await expect(scanWindowsProcessesAsync({ execFileAsync, isWindows: false })).resolves.toEqual([])
    expect(execFileAsync).not.toHaveBeenCalled()
  })

  it('propagates subprocess failures so callers can decide fallback handling', async () => {
    const timeoutErr = Object.assign(new Error('Command timed out'), { killed: true })
    const execFileAsync = vi.fn<WindowsProcessExecFile>(() => Promise.reject(timeoutErr))

    await expect(scanWindowsProcessesAsync({ execFileAsync, isWindows: true })).rejects.toBe(timeoutErr)
  })
})

describe('forceKillProcessTreeAsync', () => {
  it('invokes taskkill /PID <pid> /T /F asynchronously with hidden window options', async () => {
    const execFileAsync = vi.fn<WindowsProcessExecFile>(async () => ({ stdout: '' }))

    await forceKillProcessTreeAsync(4242, { execFileAsync, isWindows: true })

    expect(execFileAsync).toHaveBeenCalledTimes(1)
    expect(execFileAsync).toHaveBeenCalledWith('taskkill', ['/PID', '4242', '/T', '/F'], { windowsHide: true })
  })

  it('is a no-op off Windows or for non-positive / non-integer PIDs', async () => {
    const execFileAsync = vi.fn<WindowsProcessExecFile>(async () => ({ stdout: '' }))

    await forceKillProcessTreeAsync(4242, { execFileAsync, isWindows: false })
    await forceKillProcessTreeAsync(0, { execFileAsync, isWindows: true })
    await forceKillProcessTreeAsync(-5, { execFileAsync, isWindows: true })
    await forceKillProcessTreeAsync(12.5, { execFileAsync, isWindows: true })
    await forceKillProcessTreeAsync(Number.NaN, { execFileAsync, isWindows: true })

    expect(execFileAsync).not.toHaveBeenCalled()
  })

  it('propagates non-zero exit-code errors without swallowing them', async () => {
    const accessDenied = Object.assign(new Error('ERROR: Access is denied.'), { code: 1 })
    const notFound = Object.assign(new Error('ERROR: The process "4242" not found.'), { code: 128 })

    const execDenied = vi.fn<WindowsProcessExecFile>(() => Promise.reject(accessDenied))
    const execNotFound = vi.fn<WindowsProcessExecFile>(() => Promise.reject(notFound))

    await expect(forceKillProcessTreeAsync(4242, { execFileAsync: execDenied, isWindows: true })).rejects.toMatchObject(
      {
        code: 1,
        message: 'ERROR: Access is denied.'
      }
    )

    await expect(
      forceKillProcessTreeAsync(4242, { execFileAsync: execNotFound, isWindows: true })
    ).rejects.toMatchObject({
      code: 128,
      message: 'ERROR: The process "4242" not found.'
    })
  })
})

describe('prepareWindowsCloseStopKills', () => {
  it('completes async taskkill before lock inventory and preserves close-stop failures', async () => {
    const events: string[] = []
    const cleared: string[] = []

    const execFileAsync = vi.fn<WindowsProcessExecFile>(async (_file, args) => {
      events.push(`taskkill:${args[1]}`)

      if (args[1] === '4242') {
        throw Object.assign(new Error('Access is denied'), { code: 1 })
      }

      return { stdout: '' }
    })

    const locks: RuntimeLock[] = [
      { path: 'C:\\Users\\me\\.hermes\\gateway.lock', holderPids: [4242], held: true },
      { path: 'C:\\Users\\me\\.hermes\\profiles\\other\\gateway.lock', holderPids: [9001] }
    ]

    const killTree = await prepareWindowsCloseStopKills([4242, 9001], { execFileAsync, isWindows: true })

    const result = finishWindowsCloseStop([4242, 9001], locks, {
      killTree,
      isPidAlive: pid => {
        events.push(`alive:${pid}`)

        return pid === 4242
      },
      clearLock: lockPath => {
        events.push(`clear:${lockPath}`)
        cleared.push(lockPath)
      }
    })

    expect(events.slice(0, 2)).toEqual(['taskkill:4242', 'taskkill:9001'])
    expect(result.taskkillFailures).toEqual([{ pid: 4242, error: 'Access is denied' }])
    expect(result.remainingPids).toEqual([4242])
    expect(result.liveFailure).toBe(true)
    expect(result.retainedLocks).toEqual(['C:\\Users\\me\\.hermes\\gateway.lock'])
    expect(cleared).toEqual(['C:\\Users\\me\\.hermes\\profiles\\other\\gateway.lock'])
  })

  it('records already-gone exit-code-128 errors while clearing stale locks when the PID is dead', async () => {
    const execFileAsync = vi.fn<WindowsProcessExecFile>(() =>
      Promise.reject(Object.assign(new Error('The process "4242" not found'), { code: 128 }))
    )

    const killTree = await prepareWindowsCloseStopKills([4242], { execFileAsync, isWindows: true })
    const result = finishWindowsCloseStop([4242], [{ path: 'stale.lock', holderPids: [4242] }], {
      killTree,
      isPidAlive: () => false,
      clearLock: () => undefined
    })

    expect(result.taskkillFailures).toHaveLength(1)
    expect(result.taskkillFailures[0].pid).toBe(4242)
    expect(result.taskkillFailures[0].error).toMatch(/not found/)
    expect(result.remainingPids).toEqual([])
    expect(result.liveFailure).toBe(false)
    expect(result.clearedLocks).toEqual(['stale.lock'])
  })

  it('is a no-op off Windows', async () => {
    const execFileAsync = vi.fn<WindowsProcessExecFile>()
    const killTree = await prepareWindowsCloseStopKills([4242], { execFileAsync, isWindows: false })

    expect(() => killTree(4242)).not.toThrow()
    expect(execFileAsync).not.toHaveBeenCalled()
  })
})

describe('listWindowsProcessesAsync', () => {
  it('runs package-process-reap enumeration asynchronously and parses pipe-delimited output', async () => {
    const exe = 'C:\\Program Files\\WindowsApps\\Hermes\\app\\tools\\git\\gpg-agent.exe'
    const cmd = 'gpg-agent --daemon | pipe-safe'

    const execFileAsync = vi.fn<WindowsProcessExecFile>(async () => ({
      stdout: [`48236|61728|${exe}|${cmd}`, '4|0||', 'malformed-line', ''].join('\r\n')
    }))

    const running = await listWindowsProcessesAsync({ execFileAsync, isWindows: true })

    expect(execFileAsync).toHaveBeenCalledTimes(1)
    const [file, args, options] = execFileAsync.mock.calls[0]
    expect(file).toBe('powershell.exe')
    expect(args.slice(0, 3)).toEqual(['-NoProfile', '-NonInteractive', '-Command'])
    expect(options).toEqual({
      encoding: 'utf8',
      maxBuffer: WINDOWS_PROCESS_SCAN_MAX_BUFFER,
      timeout: 10_000,
      windowsHide: true
    })

    expect(running).toEqual([
      { pid: 48236, parentPid: 61728, path: exe, commandLine: cmd },
      { pid: 4, parentPid: 0, path: null, commandLine: '' }
    ])
  })

  it('is a no-op off Windows', async () => {
    const execFileAsync = vi.fn<WindowsProcessExecFile>()

    await expect(listWindowsProcessesAsync({ execFileAsync, isWindows: false })).resolves.toEqual([])
    expect(execFileAsync).not.toHaveBeenCalled()
  })

  it('propagates subprocess failures so quit-time reaping can log and skip cleanly', async () => {
    const failure = Object.assign(new Error('powershell timed out'), { killed: true })
    const execFileAsync = vi.fn<WindowsProcessExecFile>(() => Promise.reject(failure))

    await expect(listWindowsProcessesAsync({ execFileAsync, isWindows: true })).rejects.toBe(failure)
  })
})

describe('createSingleFlightSweep', () => {
  it('coalesces overlapping triggers while a sweep is in flight and allows a fresh run after completion', async () => {
    const first = deferred<void>()
    const second = deferred<void>()
    const runs = [first, second]
    let calls = 0

    const sweep = createSingleFlightSweep(() => {
      const current = runs[calls]
      calls += 1

      return current.promise
    })

    expect(sweep.isInFlight()).toBe(false)
    expect(sweep.current()).toBeNull()

    expect(sweep.trigger()).toBe(true)
    expect(sweep.isInFlight()).toBe(true)
    expect(sweep.trigger()).toBe(false)
    expect(sweep.trigger()).toBe(false)
    expect(calls).toBe(0) // deferred by one microtask; still only one scheduled

    const firstPromise = sweep.current()
    first.resolve()
    await firstPromise

    expect(calls).toBe(1)
    expect(sweep.isInFlight()).toBe(false)
    expect(sweep.current()).toBeNull()

    expect(sweep.trigger()).toBe(true)
    expect(sweep.isInFlight()).toBe(true)
    const secondPromise = sweep.current()
    second.resolve()
    await secondPromise

    expect(calls).toBe(2)
    expect(sweep.isInFlight()).toBe(false)
  })

  it('resets the guard after async rejection or synchronous throw so later passes can retry', async () => {
    const errors: unknown[] = []
    let attempt = 0

    const sweep = createSingleFlightSweep(
      () => {
        attempt += 1

        if (attempt === 1) {
          throw new Error('sync boom')
        }

        if (attempt === 2) {
          return Promise.reject(new Error('async boom'))
        }

        return Promise.resolve()
      },
      err => errors.push(err)
    )

    expect(sweep.trigger()).toBe(true)
    await sweep.current()
    expect(sweep.isInFlight()).toBe(false)

    expect(sweep.trigger()).toBe(true)
    await sweep.current()
    expect(sweep.isInFlight()).toBe(false)

    expect(sweep.trigger()).toBe(true)
    await sweep.current()
    expect(sweep.isInFlight()).toBe(false)

    expect(attempt).toBe(3)
    expect(errors.map(err => (err as Error).message)).toEqual(['sync boom', 'async boom'])
  })
})
