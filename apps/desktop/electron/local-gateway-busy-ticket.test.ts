import fs from 'node:fs/promises'
import net from 'node:net'
import path from 'node:path'

import { afterEach, expect, test, vi } from 'vitest'

import { type GatewayEndpoint, localGatewayConnection, localGatewayDial } from './local-gateway'
import { closeGatewayTicketBridges, mintGatewayTicketWithPython } from './local-gateway-python'
import { shortSocketTmpDir } from './local-gateway.test-helpers'

const cleanup: (() => Promise<unknown>)[] = []

afterEach(async () => {
  closeGatewayTicketBridges()
  await Promise.all(cleanup.splice(0).map(undo => undo()))
})

/** A healthy gateway busy for `busyMs` from its first ticket request: it answers everything it was asked then. */
async function gateway(busyMs: number, ticket = 'ticket') {
  const home = await shortSocketTmpDir('busy-gw-')
  let free = 0

  const server = net.createServer(socket => {
    socket.on('error', () => undefined)
    socket.once('data', () => {
      free ||= Date.now() + busyMs
      setTimeout(
        () =>
          socket.end(
            JSON.stringify({
              id: 1,
              ok: true,
              protocol: 1,
              result: { instance_id: 'owner', profile_id: home, runtime_protocol: 1, ticket }
            }) + '\n'
          ),
        free - Date.now()
      )
    })
  })

  await new Promise<void>(resolve => server.listen(path.join(home, 'gateway.sock'), resolve))
  await fs.chmod(path.join(home, 'gateway.sock'), 0o600)
  cleanup.push(async () => {
    server.close()
    await fs.rm(home, { force: true, recursive: true })
  })

  const endpoint = {
    api_origin: 'http://127.0.0.1:43123',
    capabilities: ['session-authority-v1'],
    instance_id: 'owner',
    profile_id: home,
    runtime_protocol: 1
  } as unknown as GatewayEndpoint

  return { endpoint, home }
}

// #170866: each request that hit a busy gateway forgot it and ran the whole start again.
test.skipIf(process.platform === 'win32')(
  'a gateway busy for a few seconds is waited for, not started again',
  async () => {
    const { endpoint, home } = await gateway(7000)
    const ensure = vi.fn(async () => localGatewayConnection(endpoint))
    const forget = vi.fn()

    const url = await localGatewayDial({
      ensure,
      forget,
      launchHome: home,
      prepare: (_base, ticket) => ticket,
      profile: 'default'
    })

    expect(url).toBe('ticket')
    expect(forget).not.toHaveBeenCalled()
    expect(ensure).toHaveBeenCalledOnce()
  },
  20_000
)

test.skipIf(process.platform === 'win32')(
  'the Python helper waits for a busy gateway and holds up no other profile',
  async () => {
    const root = path.resolve(import.meta.dirname, '../../..')
    const backend = { command: process.env.HERMES_TEST_PYTHON || 'python3', env: { PYTHONPATH: root } }
    const [busy, idle] = await Promise.all([gateway(7000, 'busy'), gateway(0, 'idle')])
    const answered: string[] = []

    const mint = async ({ endpoint }: { endpoint: GatewayEndpoint }) => {
      answered.push(await mintGatewayTicketWithPython(backend, root, endpoint, 'native-http'))
    }

    await Promise.all([mint(busy), mint(busy), mint(idle)])

    expect(answered).toEqual(['idle', 'busy', 'busy'])
  },
  20_000
)
