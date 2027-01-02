import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'

import { test } from 'vitest'

import { runSsh, SSH_ERROR } from './ssh-connection'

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
        const command = 'exec ' + [process.execPath, proxy, pidFile].map(quote).join(' ')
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
          for (let i = 0; i < 200 && !fs.existsSync(pidFile); i++) {
            await wait(10)
          }
          assert.ok(fs.existsSync(pidFile), 'the local ProxyCommand actually started')
          pid = Number(fs.readFileSync(pidFile, 'utf8'))
          assert.ok(await ownedProxyAlive(pid))
          if (mode === 'abort') controller.abort()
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
          if (!pid && fs.existsSync(pidFile)) pid = Number(fs.readFileSync(pidFile, 'utf8'))
          if (pid > 0 && (await ownedProxyAlive(pid))) process.kill(pid, 'SIGKILL')
        }
      }
    } finally {
      fs.rmSync(dir, { recursive: true, force: true })
    }
  },
  15000
)
