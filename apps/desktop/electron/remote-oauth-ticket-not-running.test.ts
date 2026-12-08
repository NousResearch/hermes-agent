import { expect, it } from 'vitest'

import { cloudMachineNotRunningError } from './cloud-auth-errors'
import { resolveRemoteOauthTicket } from './remote-oauth-ticket'

// A stopped Cloud machine reaches the renderer as itself, never as a "could not reach" the
// renderer would wait out (and retry) as a cold start.
it('a stopped Cloud machine keeps its own reason through the ticket mint', async () => {
  const stopped = cloudMachineNotRunningError('STOPPED')

  await expect(
    resolveRemoteOauthTicket('http://127.0.0.1:49622', {}, {
      hasNativeSession: () => true,
      mintGatewayWsTicket: async () => {
        throw stopped
      }
    } as never)
  ).rejects.toBe(stopped)
  expect(stopped.message).toBe('This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again.')
})
