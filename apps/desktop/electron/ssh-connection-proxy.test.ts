import assert from 'node:assert/strict'
import { execFile, spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'

import { test, vi } from 'vitest'

import { runSsh, SSH_ERROR, SshConnection } from './ssh-connection'
import { rememberMaster, stopMaster } from './ssh-master-processes'
import type * as UpdateMarker from './update-marker'
import { processCreateTime } from './update-marker'

vi.mock('./update-marker', async original => {
  const actual = await original<typeof UpdateMarker>()

  return { ...actual, processCreateTime: vi.fn(actual.processCreateTime) }
})

const execFileAsync = promisify(execFile)

test.runIf(process.platform !== 'win32' && fs.existsSync('/usr/bin/ssh'))(
  'runSsh abort and timeout terminate a live local ProxyCommand instead of orphaning it',
  async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ssh-proxy-'))
    const proxy = path.join(dir, 'proxy.cjs')
    // No network or user SSH config: the proxy records its own PID and then
    // waits without ever sending an SSH banner. The safety timer also bounds
    // a failing regression test.
    fs.writeFileSync(
      proxy,
      "require('node:fs').writeFileSync(process.argv[2], String(process.pid)); setTimeout(() => {}, 8000)"
    )
    const quote = (arg: string) => "'" + arg.replaceAll("'", "'\"'\"'") + "'"
    const wait = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))
    const ownedProxyAlive = async (pid: number) => {
      try {
        const { stdout } = await execFileAsync('/bin/ps', ['-p', String(pid), '-o', 'command='])
        return stdout.includes(proxy)
      } catch {
        return false
      }
    }

    try {
      for (const mode of ['abort', 'timeout']) {
        const pidFile = path.join(dir, mode + '.pid')
        const controller = new AbortController()
        const command = [process.execPath, proxy, pidFile].map(quote).join(' ')
        const invocation = runSsh(
          [
            '-F',
            '/dev/null',
            '-o',
            'BatchMode=yes',
            '-o',
            'ConnectTimeout=20',
            '-o',
            'ProxyCommand=' + command,
            'hermes-test-proxy.invalid',
            'true'
          ],
          { command: '/usr/bin/ssh', timeoutMs: mode === 'timeout' ? 2500 : 5000, signal: controller.signal }
        )
        // Attach the rejection handler immediately while waiting for the proxy.
        const rejected = assert.rejects(
          invocation,
          (error: any) => error.kind === (mode === 'abort' ? 'superseded' : SSH_ERROR.TIMEOUT)
        )
        let pid = 0

        try {
          // The file exists a moment before its content does.
          for (let i = 0; i < 200 && !pid; i++) {
            await wait(10)
            pid = fs.existsSync(pidFile) ? Number(fs.readFileSync(pidFile, 'utf8')) : 0
          }
          assert.ok(pid, 'the local ProxyCommand actually started')
          assert.ok(await ownedProxyAlive(pid))

          if (mode === 'abort') {
            controller.abort()
          }

          await rejected
          for (let i = 0; i < 50 && (await ownedProxyAlive(pid)); i++) {
            await wait(20)
          }
          assert.equal(await ownedProxyAlive(pid), false, mode + ' orphaned the proxy')
        } finally {
          controller.abort()
          await rejected.catch(() => {})
          // Base-red cleanup checks the exact private fixture path so it can
          // never terminate an unrelated SSH connection or a reused PID.
          if (!pid && fs.existsSync(pidFile)) {
            pid = Number(fs.readFileSync(pidFile, 'utf8'))
          }

          if (pid > 0 && (await ownedProxyAlive(pid))) {
            process.kill(pid, 'SIGKILL')
          }
        }
      }
    } finally {
      fs.rmSync(dir, { recursive: true, force: true })
    }
  },
  15000
)

const running = async (pids: number[]) =>
  (await Promise.all(pids.map(pid => processCreateTime(pid)))).filter(at => at !== null).length

function stuckMaster() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ssh-stuck-'))
  const [masterFile, proxyFile, ssh] = ['master.pid', 'proxy.pid', 'ssh'].map(name => path.join(dir, name))
  // Dials a master and its proxy, names the master on `-O check` while it lives, and refuses `-O exit`.
  fs.writeFileSync(
    ssh,
    `#!/bin/sh
case "$*" in
  *"-O check"*) kill -0 "$(cat '${masterFile}')" 2>/dev/null || exit 255; echo "Master running (pid=$(cat '${masterFile}'))" >&2;;
  *"-O exit"*) exit 1;;
  *"-M "*) sleep 20 >/dev/null 2>&1 & echo $! > '${masterFile}'; sleep 20 >/dev/null 2>&1 & echo $! > '${proxyFile}';;
esac
`,
    { mode: 0o755 }
  )

  return {
    dir,
    options: { mux: true, controlDir: path.join(dir, 'c'), sshBinary: ssh },
    dialed: () => [masterFile, proxyFile].map(file => Number(fs.readFileSync(file, 'utf8')))
  }
}

// Main removed such a master's socket and left the process, with its ProxyCommand, running for good.
test.runIf(process.platform !== 'win32')('close() stops the master that refuses to exit, and nothing else', async () => {
  const { dir, options, dialed } = stuckMaster()
  const conn: any = new SshConnection({ host: 'hermes-test-stuck.invalid' }, options)
  const next: any = new SshConnection({ host: 'hermes-test-stuck.invalid' }, options)
  const mentions = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 20000)', '--', `ControlPath=${conn.controlPath}`, 'box'])
  const started: number[] = []

  try {
    await conn.open()
    const first = dialed()
    started.push(...first)
    // Another connection to the same machine opens while this one is still closing.
    const closing = conn.close()
    await vi.waitFor(() => assert.equal(next._controlMasters.count(conn.controlPath), 0), { interval: 1 })
    await Promise.all([closing, next.open()])
    started.push(...dialed())

    await vi.waitFor(async () => assert.equal(await running(first), 0), { timeout: 5_000 })
    assert.equal(await running(dialed()), 2, 'the new connection keeps its own processes')
    assert.equal(mentions.exitCode ?? mentions.signalCode, null, 'a command that only mentions the socket keeps running')
  } finally {
    mentions.kill('SIGKILL')
    await next.close()
    await vi.waitFor(async () => assert.equal(await running(started), 0), { timeout: 5_000 })
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test.runIf(process.platform !== 'win32')('a cancel right after the dial succeeded leaves no connection running', async () => {
  const { dir, options, dialed } = stuckMaster()
  const conn: any = new SshConnection({ host: 'hermes-test-cancel.invalid' }, options)
  const controller = new AbortController()
  const note = conn._noteMaster.bind(conn)

  conn._noteMaster = (group?: number) => {
    controller.abort()

    return note(group)
  }

  try {
    await assert.rejects(conn.open({ signal: controller.signal }), (error: any) => error.kind === 'superseded')
    await vi.waitFor(async () => assert.equal(await running(dialed()), 0), { timeout: 5_000 })
  } finally {
    dialed().forEach(pid => {
      try {
        process.kill(pid, 'SIGKILL')
      } catch {
        // already stopped
      }
    })
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test.runIf(process.platform !== 'win32')('a process that got a recorded pid later is left alone', async () => {
  const stranger = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 20000)'])

  try {
    await rememberMaster('/reused', stranger.pid!)
    const startedAt = (await processCreateTime(stranger.pid!))!
    vi.mocked(processCreateTime).mockResolvedValueOnce(startedAt + 60)
    assert.equal(await stopMaster('/reused'), 0)
    await rememberMaster('/same', stranger.pid!)
    assert.equal(await stopMaster('/same'), 1)
  } finally {
    stranger.kill('SIGKILL')
  }
})
