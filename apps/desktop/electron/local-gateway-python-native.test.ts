import { spawn } from 'node:child_process'
import type * as ChildProcessAPI from 'node:child_process'
import { once } from 'node:events'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { buildSync } from 'esbuild'
import { expect, test, vi } from 'vitest'

import { isStaleLocalGatewayError } from './local-gateway'
import {
  closeGatewayTicketBridges,
  createGatewayTicketResolver,
  holdGatewayTicketBridges,
  mintGatewayTicketWithPython,
  releaseGatewayTicketBridges,
  ticketRuntimeFor
} from './local-gateway-python'

const observed = vi.hoisted(() => ({ helpers: 0 }))
vi.mock('node:child_process', async importOriginal => {
  const actual = await importOriginal<typeof ChildProcessAPI>()

  return { ...actual, spawn: (...args: Parameters<typeof actual.spawn>) => {
    if (Array.isArray(args[1]) && args[1][0] === '-P') { observed.helpers++ }

    return actual.spawn(...args)
  } }
})

test.skipIf(process.platform !== 'win32')(
  'native pipe tickets reuse one helper and revalidate every owner',
  async () => {
    const worker = buildSync({
      entryPoints: [fileURLToPath(new URL('./gateway-ticket-worker.ts', import.meta.url))],
      platform: 'node',
      target: 'node20',
      format: 'cjs',
      bundle: true,
      write: false,
      minify: true
    })
    const home = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), 'ticket-bridge-')))
    const root = path.resolve(import.meta.dirname, '../../..')
    const python = process.env.HERMES_TEST_PYTHON || 'python'
    const env = { ...process.env, PYTHONPATH: root, HERMES_HOME: home, PYTHONUTF8: '1' }

  const code = `
import json, sys
from pathlib import Path
from gateway.runtime_bootstrap_windows import NativeControlServer
counter = 0
def handle(raw, subject):
    global counter
    request = json.loads(raw)
    if request['params']['instance_id'] == 'refused':
        return json.dumps({'protocol':1, 'id':1, 'ok':False}).encode() + b'\\n'
    counter += 1
    return json.dumps({'protocol':1, 'id':1, 'ok':True, 'result':{
        'profile_id':str(Path(sys.argv[1]).resolve()), 'instance_id':'owner',
        'runtime_protocol':1, 'ticket':f'grant-{counter}'}}).encode() + b'\\n'
server = NativeControlServer(Path(sys.argv[1]), handle)
server.start()
print('ready', flush=True)
try:
    sys.stdin.read()
finally:
    server.close()
`

  const server = spawn(python, ['-c', code, home], { env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] })
  server.stderr.resume()

    try {
      await once(server.stdout, 'data')
      vi.stubGlobal('__HERMES_TICKET_WORKER__', worker.outputFiles[0].text)
      // Count the real interpreters independently of the main-thread spawn spy.
      // This startup hook only observes PIDs; the real ticket client still
      // connects to the native server, including its Windows identity checks.
      await fs.writeFile(
        path.join(home, 'sitecustomize.py'),
        `
import os
from pathlib import Path
with Path(__file__).with_name('helpers').open('a') as output:
    print(os.getpid(), file=output)
`
      )
      const pids = async () => (await fs.readFile(path.join(home, 'helpers'), 'utf8')).trim().split(/\s+/).map(Number)
      const helperEnv = { ...env, PYTHONPATH: [home, root].join(path.delimiter), PYTHONDONTWRITEBYTECODE: '1' }
      const endpoint = { profile_id: home, instance_id: 'owner', runtime_protocol: 1, control_home: null }
      const resolveBackend = vi.fn(async () => ({ command: python, env: helperEnv, kind: 'python', shell: false }))
      const mint = createGatewayTicketResolver(resolveBackend, () => root)
      const before = observed.helpers

    const [first, second] = await Promise.all([
      mint(endpoint, 'interactive'),
      mint(endpoint, 'native-http')
    ])

      expect(first).not.toBe(second)
      const initial = await pids()
      expect(initial).toHaveLength(1)
      expect(observed.helpers - before).toBe(0)
      expect(resolveBackend).toHaveBeenCalledOnce()
      await expect(mint({ ...endpoint, instance_id: 'stale' }, 'interactive')).rejects.toThrow('Gateway ticket')
      await expect(mint({ ...endpoint, instance_id: 'refused' }, 'interactive')).rejects.toMatchObject({
        reason: 'invalid_control_response'
      })
      await expect(mint(endpoint, 'interactive')).resolves.toMatch(/^grant-/)
      expect(await pids()).toEqual(initial)
      await holdGatewayTicketBridges()
      await vi.waitFor(
        () => {
          expect(() => process.kill(initial[0], 0)).toThrow(expect.objectContaining({ code: 'ESRCH' }))
        },
        { timeout: 3000 }
      )
      await expect(mint(endpoint, 'native-http')).rejects.toThrow('stopped for an update')
      releaseGatewayTicketBridges()

      // A worker that never reports spawn completion cannot hold all clients
      // indefinitely or poison the next native request for this same runtime.
      vi.stubGlobal(
        '__HERMES_TICKET_WORKER__',
        `
      const { parentPort } = require('node:worker_threads')
      parentPort.once('message', () => parentPort.close())
    `
      )
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
      try {
        const stalled = () =>
          mintGatewayTicketWithPython({ command: python, env: helperEnv }, root, endpoint, 'interactive')
        const failures = Promise.all([stalled(), stalled()].map(request => request.catch((error: unknown) => error)))
        await vi.advanceTimersByTimeAsync(60_000)
        for (const failure of await failures) {
          expect(failure).toMatchObject({ message: 'Gateway ticket helper did not start in time' })
          expect(isStaleLocalGatewayError(failure)).toBe(false)
        }
      } finally {
        vi.useRealTimers()
        vi.stubGlobal('__HERMES_TICKET_WORKER__', worker.outputFiles[0].text)
      }

      await expect(mint(endpoint, 'native-http')).resolves.toMatch(/^grant-/)
      expect(await pids()).toHaveLength(2)
      expect(observed.helpers - before).toBe(0)
      expect(resolveBackend).toHaveBeenCalledTimes(2)

      // Retire the next generation synchronously, before the worker can
      // deliver its first message. No caller may hang or get a stale grant.
      closeGatewayTicketBridges()
      const pending = mintGatewayTicketWithPython({ command: python, env: helperEnv }, root, endpoint, 'interactive')
      const retired = expect(pending).rejects.toThrow('Gateway ticket bootstrap failed')
      await holdGatewayTicketBridges()
      await retired
    } finally {
      const drained = holdGatewayTicketBridges()
      releaseGatewayTicketBridges()
      vi.unstubAllGlobals()
      const stopped = once(server, 'close')
      server.stdin.end()
      await Promise.all([drained, stopped])
      await fs.rm(home, { recursive: true, force: true })
    }
  },
  60_000
)

test.runIf(process.platform === 'win32')(
  'an overflowing cmd launcher cannot keep an update waiting on its child',
  async () => {
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'ticket launcher '))
    const launcher = path.join(root, 'launch.cmd')
    const pidPath = path.join(root, 'pid')
    await fs.writeFile(launcher, '@echo off\r\n"%TICKET_TEST_NODE%" hang.cjs\r\n')
    await fs.writeFile(
      path.join(root, 'hang.cjs'),
      [
        "require('node:fs').writeFileSync('pid', String(process.pid))",
        "process.stdout.write('x'.repeat(65537))",
        'setTimeout(() => process.exit(1), 20000)'
      ].join('\n')
    )
    try {
      const result = ticketRuntimeFor({
        command: launcher,
        shell: true,
        root,
        kind: 'command',
        env: { TICKET_TEST_NODE: process.execPath }
      })
      const done = result.catch((error: unknown) => error)
      await vi.waitFor(async () => expect(Number(await fs.readFile(pidPath, 'utf8'))).toBeGreaterThan(0), {
        timeout: 8000
      })
      const pid = Number(await fs.readFile(pidPath, 'utf8'))
      await vi.waitFor(() => expect(() => process.kill(pid, 0)).toThrow(expect.objectContaining({ code: 'ESRCH' })), {
        timeout: 8000
      })
      expect(await done).toMatchObject({ message: expect.stringContaining('launcher') })
      await holdGatewayTicketBridges()
    } finally {
      releaseGatewayTicketBridges()
      await fs.rm(root, { recursive: true, force: true, maxRetries: 3, retryDelay: 2500 })
    }
  },
  25000
)
