import { afterEach, describe, expect, test, vi } from 'vitest'

import { resolveProfileApiRequest, resolveProfileBackendRoute } from './connection-config'
import {
  assertLocalGatewayAction,
  createStaleGatewayRestarter,
  type GatewayEndpoint,
  gatewayOwnerProfile,
  isLocalGatewayEndpoint,
  localGatewayDial,
  mintLocalGatewayTicket,
  nativeGatewayHttpHeaders,
  restartLocalGatewayBehind,
  routedGatewayEndpoint,
  routedTicketEndpoint
} from './local-gateway'
import { PrimaryProfilePin } from './primary-profile-pin'

// An endpoint another host advertised over SSH: its paths and origin are that host's. Every
// local-only action must refuse it before touching this machine (socket, disk, owner restart).
const local: GatewayEndpoint = {
  profile_id: '/home/me/.hermes',
  instance_id: 'inst-1',
  authority_epoch: 1,
  runtime_protocol: 1,
  api_origin: 'http://127.0.0.1:4567',
  capabilities: ['session-authority-v1'],
  supervisor: 'none'
}

const remote: GatewayEndpoint = { ...local, transport: 'ssh' }
const REFUSED = /not on this machine/

test('default uses its own gateway when a named primary owns its socket', () => {
  const pin = new PrimaryProfilePin()
  const named = { ...local, profile_id: local.profile_id + '/profiles/work' }
  const options = () => ({ primaryProfile: pin.booted, localPrimaryOwner: pin.localOwner })
  pin.pin('work', gatewayOwnerProfile(named))

  for (const path of ['/api/config', '/api/local-models/hardware']) {
    expect(resolveProfileApiRequest('default', path, options())).toEqual({
      backendProfile: 'default',
      requestPath: path
    })
  }
  expect(resolveProfileBackendRoute('default', options()).backend).toBe('pool')
  expect(resolveProfileBackendRoute('work', options()).backend).toBe('primary')
  expect(resolveProfileBackendRoute(null, options()).backend).toBe('primary')

  // The same launch profile served by the root multiplexer shares its socket.
  pin.pin('work', gatewayOwnerProfile({ ...named, control_home: local.profile_id }))
  expect(resolveProfileBackendRoute('default', options()).backend).toBe('primary')
  expect(resolveProfileApiRequest('default', '/api/config', options()).backendProfile).toBeNull()
  pin.clear()
  expect(pin.localOwner).toBeNull()
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe('local-only gateway actions refuse a remote endpoint', () => {
  test('the locality predicate', () => {
    expect(isLocalGatewayEndpoint(local)).toBe(true)
    expect(isLocalGatewayEndpoint(remote)).toBe(false)
    expect(isLocalGatewayEndpoint(undefined)).toBe(false)
    expect(isLocalGatewayEndpoint({ ...remote, profile_id: '/x' })).toBe(false)
    expect(() => assertLocalGatewayAction(local, 'x')).not.toThrow()
    expect(() => assertLocalGatewayAction(remote, 'x')).toThrow(REFUSED)
  })

  test('control-socket minting refuses before it reads anything on disk', async () => {
    await expect(mintLocalGatewayTicket(remote, 'interactive')).rejects.toThrow(REFUSED)
    await expect(mintLocalGatewayTicket(remote, 'native-http')).rejects.toThrow(REFUSED)
  })

  test('local profile routing and resolution refuse', async () => {
    expect(() => routedGatewayEndpoint(remote, 'work', '/home/me/.hermes')).toThrow(REFUSED)
    await expect(routedTicketEndpoint(remote, 'work', '/home/me/.hermes')).rejects.toThrow(REFUSED)
    // The same routes still work for this machine's endpoint.
    expect(routedGatewayEndpoint(local, 'work', '/home/me/.hermes').profile_id).toBe('/home/me/.hermes/profiles/work')
  })

  test('the baseUrl === api_origin rule never accepts a remote endpoint, even when the origins match', async () => {
    // A remote descriptor takes the remote path (its own host's ticket command); with none
    // attached that is a gone owner, never the local control socket.
    const descriptor = { baseUrl: remote.api_origin, gatewayEndpoint: remote }

    await expect(nativeGatewayHttpHeaders(descriptor, `${remote.api_origin}/api/config`)).rejects.toThrow(
      'Gateway ticket channel is closed'
    )
  })

  test('a local dial never mints locally for a remote descriptor', async () => {
    const mint = vi.fn(async () => 'ticket')

    await expect(
      localGatewayDial({
        ensure: async () => ({ baseUrl: remote.api_origin, gatewayEndpoint: remote }),
        forget: () => undefined,
        launchHome: '/home/me/.hermes',
        mint,
        prepare: (_origin, ticket) => ticket,
        profile: ''
      })
    ).rejects.toThrow('Gateway ticket channel is closed')
    expect(mint).not.toHaveBeenCalled()
  })

  test('the owner restart is never run for a remote endpoint', async () => {
    const restart = vi.fn(async () => undefined)

    expect(() => gatewayOwnerProfile(remote)).toThrow(REFUSED)
    expect(await restartLocalGatewayBehind({ gatewayEndpoint: remote }, restart)).toBe(false)
    expect(await restartLocalGatewayBehind({}, restart)).toBe(false)
    expect(await restartLocalGatewayBehind(null, restart)).toBe(false)
    expect(restart).not.toHaveBeenCalled()

    expect(await restartLocalGatewayBehind({ gatewayEndpoint: local }, restart)).toBe(true)
    expect(restart).toHaveBeenCalledWith('default')
  })

  test('the stale-owner restarter refuses a remote endpoint', async () => {
    const restart = vi.fn(async () => undefined)
    const restarter = createStaleGatewayRestarter(restart, () => undefined)

    await expect(restarter(remote, { gateway: 'a', client: 'b' })).rejects.toThrow(REFUSED)
    expect(restart).not.toHaveBeenCalled()
  })
})
