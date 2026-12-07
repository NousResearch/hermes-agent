import { expect, it } from 'vitest'

import { isCloudDiscoveryUnavailable, isCloudMachineNotRunning } from './cloud-auth-errors'
import { createGatewayCloudMachines, type LocalGatewayRequest } from './cloud-gateway-machines'
import { normalizeRemoteBaseUrl } from './connection-config'

// "Stopped" is said only on a FRESH listing's word: a refresh that failed, or one whose account
// discovery errored, confirms nothing (the gateway falls back to its old cache on both), so the
// user's dial hears "could not confirm", never a stale "stopped".
const URL = 'https://m1.cloud.example.test'
const listed = (status: string, state = 'ready') => ({
  accounts: [
    {
      account: { id: 'u1:org1' },
      machines: [{ id: 'm1', dashboardUrl: URL, status, isSleeping: false }],
      state,
      error: state === 'error' ? 'portal down' : null,
      listedAt: 1
    }
  ]
})

function machinesWith(refresh: () => unknown) {
  const call = async (path: string, _request: LocalGatewayRequest) =>
    path === '/api/cloud/machines/refresh' ? refresh() : listed('STOPPED')

  return createGatewayCloudMachines({
    localGateway: () => call,
    rowIdsFor: url =>
      normalizeRemoteBaseUrl(url) === normalizeRemoteBaseUrl(URL)
        ? { accountId: 'u1:org1', machineId: 'm1', connectionId: 'night-owl' }
        : null,
    normalizeBaseUrl: normalizeRemoteBaseUrl,
    nowMs: () => 1_000_000,
    background: () => false
  })
}

it('a failed or errored refresh is "could not confirm", never a stale stopped', async () => {
  for (const refresh of [
    () => {
      throw new Error('503: gateway busy')
    },
    () => listed('STOPPED', 'error')
  ]) {
    const error = await machinesWith(refresh).confirmedMachineId(URL).catch(e => e)

    expect(isCloudDiscoveryUnavailable(error)).toBe(true)
    expect(isCloudMachineNotRunning(error)).toBe(false)
  }

  // A fresh, current listing that still says stopped is believed.
  const stopped = await machinesWith(() => listed('STOPPED')).confirmedMachineId(URL).catch(e => e)
  expect(isCloudMachineNotRunning(stopped)).toBe(true)
})
