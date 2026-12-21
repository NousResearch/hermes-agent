import type * as childProcess from 'node:child_process'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const execFileMock = vi.hoisted(() => vi.fn())

vi.mock('node:child_process', async importOriginal => ({
  ...(await importOriginal<typeof childProcess>()),
  execFile: execFileMock
}))

import { stopInstalledMacApp } from './bundle-process-handoff'

const BUNDLE = '/Applications/Hermes Agent.app'
const GATEWAY_PYTHON = `${BUNDLE}/Contents/Resources/agent-payload/tools/python-3.14.9+20261021-darwin-arm64/bin/python3`
const MAIN = `${BUNDLE}/Contents/MacOS/Hermes Agent`
const HELPER = `${BUNDLE}/Contents/Frameworks/Hermes Agent Helper.app/Contents/MacOS/Hermes Agent Helper`

type ExecCallback = (error: Error | null, result?: { stdout: string; stderr: string }) => void

function answerExec(psOutputs: string[], osascriptFails: boolean): void {
  let psCall = 0

  execFileMock.mockImplementation((file: string, _args: string[], _opts: unknown, callback: ExecCallback) => {
    if (file === '/bin/ps') {
      const stdout = psOutputs[Math.min(psCall, psOutputs.length - 1)] ?? ''
      psCall += 1
      callback(null, { stdout, stderr: '' })

      return
    }

    callback(osascriptFails ? new Error('osascript failed') : null, { stdout: '', stderr: '' })
  })
}

describe('stopInstalledMacApp', () => {
  let kill: ReturnType<typeof vi.spyOn>

  beforeEach(() => {
    execFileMock.mockReset()
    kill = vi.spyOn(process, 'kill').mockImplementation(() => true)
  })

  afterEach(() => {
    kill.mockRestore()
  })

  it('treats a lone detached payload gateway as no running app: no quit request, no signal, no wait', async () => {
    answerExec([`  1357 ${GATEWAY_PYTHON}\n`], true)
    const log = vi.fn()

    await expect(stopInstalledMacApp(BUNDLE, 'Hermes Agent', log)).resolves.toEqual({ stopped: true })

    expect(kill).not.toHaveBeenCalled()
    expect(execFileMock.mock.calls.map(call => call[0])).not.toContain('/usr/bin/osascript')
    expect(log).not.toHaveBeenCalled()
  })

  it('stops the GUI and helpers, leaving the detached gateway out of the SIGTERM rescan and the wait', async () => {
    const withGui = [`  1476 ${MAIN}`, `  1480 ${HELPER}`, `  1357 ${GATEWAY_PYTHON}`].join('\n')
    answerExec([withGui, withGui, `  1357 ${GATEWAY_PYTHON}\n`], true)
    const log = vi.fn()

    await expect(stopInstalledMacApp(BUNDLE, 'Hermes Agent', log)).resolves.toEqual({ stopped: true })

    expect(kill.mock.calls).toEqual([
      [1476, 'SIGTERM'],
      [1480, 'SIGTERM']
    ])
    expect(log).toHaveBeenCalledWith(`[install] requesting graceful quit of running ${BUNDLE} (pids: 1476, 1480)`)
  })
})
