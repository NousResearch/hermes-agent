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
  markCloudSignInRefused('night-owl')
  reconnectGateway.mockImplementation(async () => void setGatewayState('open'))

  await redialParkedCloudWindowMachine()
  expect(reconnectGateway).toHaveBeenCalledOnce()
})
