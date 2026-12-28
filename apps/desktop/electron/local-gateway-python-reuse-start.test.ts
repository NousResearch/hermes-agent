import { afterEach, expect, test } from 'vitest'

import { isStaleLocalGatewayError } from './local-gateway'
import { closeGatewayTicketBridges, createGatewayTicketResolver } from './local-gateway-python'

const endpoint = { profile_id: '/h', instance_id: 'owner', runtime_protocol: 1 }

afterEach(() => { closeGatewayTicketBridges() })

// #170866: main re-ran the whole start for this, once per request, although the gateway was healthy.
test('a missing Hermes Python runtime is not a gone gateway', async () => {
  const mint = createGatewayTicketResolver(async () => ({ command: 'hermes', kind: 'command' }), () => '.')
  const failure = await mint(endpoint, 'interactive').catch((error: unknown) => error)

  expect((failure as Error).message).toContain('requires the installed Hermes Python runtime')
  expect(isStaleLocalGatewayError(failure)).toBe(false)
})
