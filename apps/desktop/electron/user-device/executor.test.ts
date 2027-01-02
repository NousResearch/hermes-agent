import { existsSync } from 'node:fs'
import { join } from 'node:path'

import { describe, expect, it, vi } from 'vitest'

import { runHere, thisComputer } from './exec.test-helpers'
import { DEVICE_EXEC_CANCEL_EXIT, DEVICE_EXEC_TIMEOUT_EXIT } from './executor'

const base = { ...thisComputer, login: false, timeoutMs: 10_000 }

describe('runDeviceExec on a real bash child', () => {
  it('returns combined output and the exit code', async () => {
    const outcome = await runHere({ ...base, command: 'echo out; echo err >&2; exit 3' }).done

    expect(outcome.exit_code).toBe(3)
    expect(outcome.output).toContain('out\n')
    expect(outcome.output).toContain('err\n')
    expect(outcome.truncated).toBe(false)
  })

  it('pipes stdin and starts in the requested cwd', async () => {
    const outcome = await runHere({ ...base, command: 'pwd; cat', cwd: '/', stdin: 'hello\nworld' }).done

    expect(outcome).toEqual({ exit_code: 0, output: '/\nhello\nworld', truncated: false })
  })

  it('keeps only the tail of oversized output', async () => {
    const outcome = await runHere({ ...base, command: 'seq 1 20000; echo END', outputCap: 1000 }).done

    expect(outcome.truncated).toBe(true)
    expect(Buffer.byteLength(outcome.output)).toBeLessThanOrEqual(1000)
    expect(outcome.output.endsWith('20000\nEND\n')).toBe(true)
  })

  // Git Bash's $! is not a Windows process id. device-exec-windows.test.mjs covers a background job there.
  it.skipIf(thisComputer.isWindows)('returns when the shell exits and leaves a backgrounded job running', async () => {
    const started = Date.now()
    const outcome = await runHere({ ...base, command: 'sleep 30 & echo "bg=$!"; echo ok' }).done
    const pid = Number(/bg=(\d+)/.exec(outcome.output)?.[1])

    try {
      expect(Date.now() - started).toBeLessThan(3000)
      expect(outcome.exit_code).toBe(0)
      expect(outcome.output).toContain('ok\n')
      await new Promise(resolve => setTimeout(resolve, 300))
      expect(() => process.kill(pid, 0)).not.toThrow()
    } finally {
      process.kill(pid, 'SIGKILL')
    }
  })

  it('kills the whole process tree on timeout', async () => {
    const started = Date.now()
    // The grandchild would print after 5s if only the shell were killed.
    const outcome = await runHere({
      ...base,
      command: '(sleep 5; echo leaked) & wait',
      timeoutMs: 300
    }).done

    expect(outcome.exit_code).toBe(DEVICE_EXEC_TIMEOUT_EXIT)
    expect(outcome.output).toContain('timed out')
    expect(Date.now() - started).toBeLessThan(4000)
    expect(outcome.output).not.toContain('leaked')
  })

  it('cancel ends the command early', async () => {
    const running = runHere({ ...base, command: 'echo started; touch started; sleep 30' })

    await vi.waitFor(() => expect(existsSync(join(base.spawnCwd, 'started'))).toBe(true), 10_000)
    running.cancel()

    const outcome = await running.done

    expect(outcome.exit_code).toBe(DEVICE_EXEC_CANCEL_EXIT)
    expect(outcome.output).toContain('started')
  })
})
