import { mkdtempSync, realpathSync, rmSync } from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, test, vi } from 'vitest'

import { type GatewayEndpoint, localGatewayConnection, localGatewayDial } from './local-gateway'

const cleanup: (() => void)[] = []

afterEach(() => {
  for (const undo of cleanup.splice(0)) {
    undo()
  }
})

/** A gateway whose control socket never answers its first `silent` ticket requests. */
async function gateway(silent: number) {
  const home = realpathSync(mkdtempSync(path.join(os.tmpdir(), 'busy-gw-')))
  let asked = 0

  const server = net.createServer(socket => {
    socket.on('error', () => undefined)
    socket.once('data', () => {
      if (++asked > silent) {
        socket.write(JSON.stringify({ id: 1, ok: true, protocol: 1, result: { instance_id: 'owner', profile_id: home, ticket: 't' } }) + '\n')
      }
    })
  })

  const previous = process.umask(0o177)
  await new Promise<void>(resolve => server.listen(path.join(home, 'gateway.sock'), resolve))
  process.umask(previous)
  cleanup.push(() => {
    server.close()
    rmSync(home, { force: true, recursive: true })
  })

  const endpoint: GatewayEndpoint = {
    api_origin: 'http://127.0.0.1:43123', capabilities: ['session-authority-v1'], instance_id: 'owner', profile_id: home, runtime_protocol: 1
  } as unknown as GatewayEndpoint

  return { asked: () => asked, endpoint, home }
}

// #170866: each request that hit a busy gateway forgot it and ran the whole start again.
test.skipIf(process.platform === 'win32')('a gateway too busy for one ticket is asked again, not started again', async () => {
  const { asked, endpoint, home } = await gateway(1)
  const ensure = vi.fn(async () => localGatewayConnection(endpoint))
  const forget = vi.fn()

  const url = await localGatewayDial({ ensure, forget, launchHome: home, prepare: (_base, ticket) => ticket, profile: 'default' })

  expect(url).toBe('t')
  expect(asked()).toBe(2)
  expect(forget).not.toHaveBeenCalled()
  expect(ensure).toHaveBeenCalledOnce()
}, 20_000)
