import type * as ChildProcessAPI from 'node:child_process'
import fs from 'node:fs/promises'
import net from 'node:net'
import path from 'node:path'

import { afterEach, expect, test, vi } from 'vitest'

import { closeGatewayTicketBridges, mintGatewayTicketWithPython } from './local-gateway-python'
import { shortSocketTmpDir } from './local-gateway.test-helpers'

// Regression for #163475: the helper is a plain Python runtime, not a per-profile service. Every
// local profile must dial the SAME process (one Windows CreateProcessW per app run, not one per
// profile per five-minute refresh), it must stay warm between refreshes, and one slow mint must
// never take the other profiles down with it. Skipped on Windows: the fake control socket below is
// a POSIX AF_UNIX server (the native pipe path has its own test).
const observed = vi.hoisted(() => ({ helpers: 0 }))
vi.mock('node:child_process', async importOriginal => {
  const actual = await importOriginal<typeof ChildProcessAPI>()

  return {
    ...actual,
    spawn: (...args: Parameters<typeof actual.spawn>) => {
      if (Array.isArray(args[1]) && args[1][0] === '-P') {
        observed.helpers++
      }

      return actual.spawn(...args)
    }
  }
})

const python = process.env.HERMES_TEST_PYTHON || 'python3'
const root = path.resolve(import.meta.dirname, '../../..')
const cwd = root
// HERMES_HOME must be irrelevant to the bridge key: a stale value here would have keyed one
// helper per profile before the fix and must not be consulted by the helper now.
const backend = { command: python, env: { PYTHONPATH: root, HERMES_HOME: '/must-not-win' } }

type Home = { home: string; server: net.Server }

const homes: Home[] = []
let scratch: string[] = []

/** A private profile home whose control socket answers with *ticket*. */
async function serveProfile(ticket: string): Promise<Home> {
  const home = await shortSocketTmpDir('gw-reuse-')

  const server = net.createServer(socket =>
    socket.once('data', chunk => {
      const request = JSON.parse(chunk.toString())

      socket.end(
        JSON.stringify({
          protocol: 1,
          id: 1,
          ok: true,
          result: {
            profile_id: request.params.profile_id,
            instance_id: request.params.instance_id,
            runtime_protocol: 1,
            ticket
          }
        }) + '\n'
      )
    })
  )

  await new Promise<void>(resolve => server.listen(path.join(home, 'gateway.sock'), resolve))
  await fs.chmod(path.join(home, 'gateway.sock'), 0o600)
  const entry = { home, server }

  homes.push(entry)

  return entry
}

function endpoint(home: string) {
  return { profile_id: home, instance_id: 'owner', runtime_protocol: 1, control_home: null }
}

const mint = (home: string) => mintGatewayTicketWithPython(backend, root, endpoint(home), 'native-http')

afterEach(async () => {
  closeGatewayTicketBridges()
  vi.useRealTimers()

  for (const { home, server } of homes.splice(0)) {
    await new Promise<void>(resolve => server.close(() => resolve()))
    await fs.rm(home, { recursive: true, force: true })
  }

  await Promise.all(scratch.splice(0).map(dir => fs.rm(dir, { recursive: true, force: true })))
})

test.skipIf(process.platform === 'win32')('one helper serves every local profile', async () => {
  const [a, b, c] = await Promise.all(['grant-a', 'grant-b', 'grant-c'].map(serveProfile))
  const before = observed.helpers
  const tickets = await Promise.all([mint(a.home), mint(b.home), mint(c.home)])

  expect(tickets).toEqual(['grant-a', 'grant-b', 'grant-c'])
  expect(observed.helpers - before).toBe(1)
})

test.skipIf(process.platform === 'win32')(
  'an idle gap longer than the old 30 s teardown keeps the helper warm',
  async () => {
    const [a, b] = await Promise.all(['grant-a', 'grant-b'].map(serveProfile))

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const before = observed.helpers

    await expect(mint(a.home)).resolves.toBe('grant-a')
    // The desktop refreshes gateway tickets every five minutes; the helper must survive the gap.
    await vi.advanceTimersByTimeAsync(31_000)
    await expect(mint(b.home)).resolves.toBe('grant-b')

    expect(observed.helpers - before).toBe(1)
  }
)

test.skipIf(process.platform === 'win32')(
  'a timed-out mint retires only its caller and keeps the shared helper',
  async () => {
    // A stub helper that stalls one profile and answers the rest: this is the per-request shape a
    // wedged owner would produce without the real script's own 5 s socket bound.
    const dir = await shortSocketTmpDir('gw-wedge-')

    scratch.push(dir)
    const helper = path.join(dir, 'helper.py')
    const wrapper = path.join(dir, 'python')

    await fs.writeFile(
      helper,
      `
import json, sys
stalled = None
while True:
    line = sys.stdin.buffer.readline(65537)
    if not line:
        break
    request = json.loads(line)
    name = request['endpoint']['profile_id'].rsplit('/', 1)[-1]
    if name == 'stalled':
        stalled = request['id']
    elif name == 'release':
        if stalled is not None:
            print(json.dumps({'id': stalled, 'ticket': 'late-grant'}), flush=True)
    else:
        print(json.dumps({'id': request['id'], 'ticket': 'grant-' + name}), flush=True)
`
    )
    await fs.writeFile(wrapper, `#!/bin/sh\nexec "${python}" -u "${helper}"\n`, { mode: 0o755 })

    const stub = { command: wrapper, env: { PYTHONPATH: root } }
    const ask = (name: string) => mintGatewayTicketWithPython(stub, cwd, endpoint(path.join(dir, name)), 'native-http')

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const before = observed.helpers
    const stalled = ask('stalled')
    const verdict = stalled.then(
      () => undefined,
      (error: Error) => error
    )

    await vi.advanceTimersByTimeAsync(10_001)
    await expect(verdict).resolves.toMatchObject({ message: 'Gateway ticket request timed out' })

    // The survivor's mint must still answer through the same warm helper, and the late reply for
    // the retired id must be dropped without desynchronizing the reader.
    await expect(ask('alive')).resolves.toBe('grant-alive')
    ask('release').catch(() => undefined)
    await expect(ask('alive-two')).resolves.toBe('grant-alive-two')
    expect(observed.helpers - before).toBe(1)
  }
)

test.skipIf(process.platform === 'win32')('closeGatewayTicketBridges retires the shared helper', async () => {
  const [a] = await Promise.all([serveProfile('grant-a')])
  const before = observed.helpers

  await expect(mint(a.home)).resolves.toBe('grant-a')
  closeGatewayTicketBridges()
  await expect(mint(a.home)).resolves.toBe('grant-a')

  expect(observed.helpers - before).toBe(2)
})
