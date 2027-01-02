// @vitest-environment node
import { isRelayGatewayCloseCode, WS_CLOSE_GATEWAY_LOST, WS_CLOSE_GATEWAY_UNAVAILABLE } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { type FixtureSocket, listen, publicUrl, readyFrame, shut, transportOpened } from '../test/ws-gateway-fixture'

import { HermesGateway } from './client'

type ClosableFixtureSocket = FixtureSocket & { close(code?: number, reason?: string): void }

describe('HermesGateway SessionRelay close codes (4513 / 4514)', () => {
  it('surfaces 4513 gateway_unavailable before protocol readiness while keeping the transport-error prefix', async () => {
    const server = await listen()
    server.on('connection', (socket: ClosableFixtureSocket) => {
      socket.close(WS_CLOSE_GATEWAY_UNAVAILABLE, 'gateway_unavailable: starting')
    })

    const client = new HermesGateway()
    const opened = transportOpened(client)

    try {
      const connectPromise = client.connect(publicUrl(server))
      connectPromise.catch(() => {})
      await opened

      await expect(connectPromise).rejects.toThrow(
        'Hermes gateway connection closed before protocol readiness (code 4513: gateway_unavailable: starting)'
      )
      expect(client.lastSocketClose).toEqual({
        code: WS_CLOSE_GATEWAY_UNAVAILABLE,
        reason: 'gateway_unavailable: starting'
      })
      expect(isRelayGatewayCloseCode(client.lastSocketClose?.code)).toBe(true)
    } finally {
      await shut(client, server)
    }
  })

  it('surfaces 4514 gateway_lost on an open socket while keeping the transport-error prefix', async () => {
    const server = await listen()
    let peer: ClosableFixtureSocket | undefined
    server.on('connection', (socket: ClosableFixtureSocket) => {
      peer = socket
      socket.send(readyFrame({ session_authority: true }))
    })

    const client = new HermesGateway()

    try {
      await client.connect(publicUrl(server))
      const inFlight = client.request('gateway.ping')
      peer?.close(WS_CLOSE_GATEWAY_LOST, 'gateway_lost')

      await expect(inFlight).rejects.toThrow('Hermes gateway connection closed (code 4514: gateway_lost)')
      expect(client.lastSocketClose).toEqual({
        code: WS_CLOSE_GATEWAY_LOST,
        reason: 'gateway_lost'
      })
      expect(client.connectionState).toBe('closed')
    } finally {
      await shut(client, server)
    }
  })
})
