import { expect, it } from 'vitest'

import { createGatewayCloudMachines, type LocalGatewayRequest } from './cloud-gateway-machines'
import { normalizeRemoteBaseUrl } from './connection-config'

// A machine the gateway's cached listing names stopped may have been started since: before the
// user's dial is told "stopped", the gateway re-lists it from the Portal (POST .../refresh), and a
// machine now running is dialed.
it('confirms a cached stopped listing with a fresh one before refusing the dial', async () => {
  const URL = 'https://m1.cloud.example.test'
  const paths: string[] = []
  const answer = (status: string) => ({
    accounts: [
      {
        account: { id: 'u1:org1' },
        machines: [{ id: 'm1', dashboardUrl: URL, status, isSleeping: false }],
        state: 'ready',
        error: null,
        listedAt: 1
      }
    ]
  })
  const call = async (path: string, _request: LocalGatewayRequest) => {
    paths.push(path)

    // The gateway's cache still says stopped; only a refresh asks the Portal.
    return answer(path === '/api/cloud/machines/refresh' ? 'RUNNING' : 'STOPPED')
  }
  const machines = createGatewayCloudMachines({
    localGateway: () => call,
    rowIdsFor: url =>
      normalizeRemoteBaseUrl(url) === normalizeRemoteBaseUrl(URL)
        ? { accountId: 'u1:org1', machineId: 'm1', connectionId: 'night-owl' }
        : null,
    normalizeBaseUrl: normalizeRemoteBaseUrl,
    nowMs: () => 1_000_000,
    background: () => false
  })

  await expect(machines.confirmedMachineId(URL)).resolves.toBe('m1')
  expect(paths).toContain('/api/cloud/machines/refresh')
})
