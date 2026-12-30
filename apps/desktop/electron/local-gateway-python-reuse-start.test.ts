import { afterEach, expect, test, vi } from 'vitest'

import { isStaleLocalGatewayError } from './local-gateway'
import { closeGatewayTicketBridges, createGatewayTicketResolver } from './local-gateway-python'

const endpoint = { profile_id: '/h', instance_id: 'owner', runtime_protocol: 1 }

afterEach(() => {
  closeGatewayTicketBridges()
})

// #170866: main re-ran the whole start for this, once per request, although the gateway was healthy.
test('a missing Hermes Python runtime is not a gone gateway', async () => {
  const mint = createGatewayTicketResolver(
    async () => ({ command: 'hermes', kind: 'command' }),
    () => '.'
  )
  const failure = await mint(endpoint, 'interactive').catch((error: unknown) => error)

  expect((failure as Error).message).toContain('requires the installed Hermes Python runtime')
  expect(isStaleLocalGatewayError(failure)).toBe(false)
})

// #175814: the first ticket used to repeat the runtime probes the start had just finished.
test('the first ticket uses the runtime the start resolved, until an update retires it', async () => {
  const resolveBackend = vi.fn(async () => ({ command: null, kind: 'probed' }))
  const mint = createGatewayTicketResolver(resolveBackend, () => '.')

  mint.reuse({ command: process.execPath, kind: 'python' })
  // Node rejects the helper's Python arguments, so the mint fails in the helper: past runtime resolution.
  await expect(mint(endpoint, 'interactive')).rejects.toThrow('Gateway ticket bootstrap failed')
  expect(resolveBackend).not.toHaveBeenCalled()

  closeGatewayTicketBridges()
  await expect(mint(endpoint, 'interactive')).rejects.toThrow('requires the installed Hermes Python runtime')
  expect(resolveBackend).toHaveBeenCalledOnce()
})
