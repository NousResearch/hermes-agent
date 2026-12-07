// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { parkCloudPrimaryBoot } from '@/app/gateway/hooks/cloud-primary'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'

// A pop-out opened onto Cloud machine B while the app's primary is Cloud machine A: B's failed first
// dial (asleep, unreachable) parks the pop-out on B, its own machine. Taking A (another window's
// machine) would point its prompt, park and redial at the wrong machine.

afterEach(() => {
  $connectionsRegistry.set(null)
  $primaryGatewayRoute.set({ connectionId: null, mode: null })
  window.history.replaceState(null, '', '/')
})

const cloudRow = (id: string) => ({ cloudAccountId: 'acct', cloudMachineId: `m-${id}`, id, kind: 'remote', label: id })

it("a pop-out's failed first dial parks on its own Cloud machine, never the app's Cloud primary", () => {
  $connectionsRegistry.set({ connections: [cloudRow('owl'), cloudRow('lark')], primary: 'owl' } as never)
  window.history.replaceState(null, '', '/?win=secondary&connectionId=lark&profile=default')

  expect(parkCloudPrimaryBoot(new Error('Could not reach the remote Hermes gateway'), () => true)).toBe(true)
  expect($primaryGatewayRoute.get().connectionId).toBe('lark')
})

it('a pop-out opened onto a machine that is not a Cloud row keeps its own recovery', () => {
  $connectionsRegistry.set({
    connections: [cloudRow('owl'), { id: 'box', kind: 'remote', label: 'Box' }],
    primary: 'owl'
  } as never)
  window.history.replaceState(null, '', '/?win=secondary&connectionId=box&profile=default')

  expect(parkCloudPrimaryBoot(new Error('Could not reach the remote Hermes gateway'), () => true)).toBe(false)
  expect($primaryGatewayRoute.get().connectionId).toBeNull()
})
