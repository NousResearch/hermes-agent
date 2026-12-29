// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

// A Nous sign-in is the user's request to reach the machine whose refused login asked for it: it
// redials only a window parked on that refusal. A window whose Cloud machine is merely asleep
// (never refused, never clicked) stays asleep: background never wakes.

const reconnectGateway = vi.hoisted(() => vi.fn(async (): Promise<void> => undefined))

vi.mock(import('@/store/gateway-reconnect'), async importOriginal => ({
  ...(await importOriginal()),
  reconnectGateway
}))

const { $connectionsRegistry } = await import('@/store/connection-registry-state')
const { CloudSignInRequiredError } = await import('@/lib/browser-transport')
const refusalOf = (connectionId: string) => new CloudSignInRequiredError(connectionId, 'cloud_scope_required')
const { setGatewayState } = await import('@/store/session')
const { redialAfterNousSignIn } = await import('@/store/window-machine-redial')

afterEach(() => {
  $connectionsRegistry.set(null)
  vi.clearAllMocks()
})

it('a sign-in redials the window parked on its refusal, never a merely asleep one', async () => {
  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' }
    ],
    primary: 'night-owl'
  } as never)
  setGatewayState('closed')

  // This window's Night owl is asleep; the refusal the sign-in lifted was another machine's.
  await redialAfterNousSignIn(new Set(['lark']))
  expect(reconnectGateway).not.toHaveBeenCalled()

  reconnectGateway.mockImplementation(async () => void setGatewayState('open'))
  await redialAfterNousSignIn(new Set(['night-owl']))
  expect(reconnectGateway).toHaveBeenCalledOnce()
})

// The user pressed Sign in to Nous, then cancelled: the refusal mark must not swallow their next
// click. Each new open makes one real attempt; a refusal it meets stops only that attempt.
it('after a cancelled sign-in, the next click dials the machine again', async () => {
  const { markCloudSignInRefused } = await import('@/lib/cloud-signin-refusal')
  const { redialParkedCloudWindowMachine } = await import('@/store/window-machine-redial')

  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' }
    ],
    primary: 'night-owl'
  } as never)
  setGatewayState('closed')
  markCloudSignInRefused('night-owl', refusalOf('night-owl'))
  reconnectGateway.mockImplementation(async () => void setGatewayState('open'))

  await redialParkedCloudWindowMachine()
  expect(reconnectGateway).toHaveBeenCalledOnce()
})

// The agent open on a parked Cloud machine whose redial meets the refused login stops with that
// refusal, so the opener (Bot Mode's row click) shows only the Sign in again prompt, never a second
// "Could not open … gateway is not connected" toast beside it.
it('an open whose redial meets the refusal rejects with that refusal', async () => {
  const { markCloudSignInRefused } = await import('@/lib/cloud-signin-refusal')
  const { redialWindowMachineForUserOpen } = await import('@/store/window-machine-redial')

  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' }
    ],
    primary: 'night-owl'
  } as never)
  setGatewayState('closed')
  const refusal = refusalOf('night-owl')
  // The redial's dial meets the refused login: the host raises its prompt (and marks it).
  reconnectGateway.mockImplementation(async () => {
    markCloudSignInRefused('night-owl', refusal)
    setGatewayState('closed')
  })

  await expect(redialWindowMachineForUserOpen('night-owl')).rejects.toBe(refusal)
})
