import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { StableNavigateContext } from '@/app/stable-navigate'
import { en } from '@/i18n/en'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { setPrimaryGatewayConnectionId } from '@/store/gateway'
import { setGatewayState } from '@/store/session'

import { ActiveMachineStatusPanel } from './portal-gateway-menu-panel'

const copy = en.shell.gatewayMenu

// The status snapshot's REST read: the panel's connection row is what this test reads.
vi.mock('@/api/config', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getStatus: vi.fn(() => new Promise(() => undefined))
}))

afterEach(() => {
  cleanup()
  $connectionsRegistry.set(null)
  setGatewayState('idle')
})

// A Cloud machine as the window's primary, parked on its Sign in again prompt: no live connection
// yet, so the status must key on the primary ROW (the saved Cloud row), and read Connected like the
// sidebar does, never Offline.
it("the parked Cloud primary's popover reads Connected, from its saved row", () => {
  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' },
      { id: 'local', kind: 'local', label: 'This device' }
    ],
    primary: 'night-owl'
  } as never)
  setPrimaryGatewayConnectionId('night-owl', 'remote')
  setGatewayState('idle')

  render(
    <StableNavigateContext.Provider value={() => undefined}>
      <ActiveMachineStatusPanel name="Night owl" onClose={() => undefined} />
    </StableNavigateContext.Provider>
  )

  expect(screen.getByText(copy.connected)).toBeTruthy()
  expect(screen.queryByText(copy.offline)).toBeNull()
})

// "This device" (a null id) in a window whose primary is a Cloud machine reads its OWN reach, never
// the Cloud primary's status.
it('"This device" reads its own reach, not the Cloud primary\'s, in a Cloud-primary window', async () => {
  const { MachineStatusPanel } = await import('./portal-gateway-menu-panel')
  const { $fleetRoster } = await import('@/store/fleet-roster')

  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' },
      { id: 'local', kind: 'local', label: 'This device' }
    ],
    primary: 'night-owl'
  } as never)
  ;($fleetRoster as unknown as { set: (value: unknown) => void }).set({
    sources: [{ connectionId: 'local', error: 'ECONNREFUSED', kind: 'local', label: 'This device', reachable: false }]
  })
  setGatewayState('closed')

  render(
    <StableNavigateContext.Provider value={() => undefined}>
      <MachineStatusPanel connectionId={null} label="This device" onClose={() => undefined} />
    </StableNavigateContext.Provider>
  )

  expect(screen.getByText(copy.offline)).toBeTruthy()
  expect(screen.queryByText(copy.connected)).toBeNull()
  ;($fleetRoster as unknown as { set: (value: unknown) => void }).set(null)
})
