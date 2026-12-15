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

  expect(parkCloudPrimaryBoot(new Error('Timed out connecting to Hermes backend after 8000ms'), () => true)).toBe(true)
  expect($primaryGatewayRoute.get().connectionId).toBe('lark')
})

it('a pop-out opened onto a machine that is not a Cloud row keeps its own recovery', () => {
  $connectionsRegistry.set({
    connections: [cloudRow('owl'), { id: 'box', kind: 'remote', label: 'Box' }],
    primary: 'owl'
  } as never)
  window.history.replaceState(null, '', '/?win=secondary&connectionId=box&profile=default')

  expect(parkCloudPrimaryBoot(new Error('Timed out connecting to Hermes backend after 8000ms'), () => true)).toBe(false)
  expect($primaryGatewayRoute.get().connectionId).toBeNull()
})

// A pop-out onto an SSH box or a hand-added OAuth machine is not a Cloud machine: its first dial
// never asks to wake, keeps the ordinary budget and never says "Waking <name>…". With no saved rows
// yet it waits for them (bounded) and, still without them, starts as an ordinary window.
it('a pop-out onto a machine that is not a confirmed Cloud row is never woken nor said to be', async () => {
  const { startupDial, startupRoute } = await import('@/app/gateway/hooks/cloud-primary')
  const { $notifications } = await import('@/store/notifications')

  window.history.replaceState(null, '', '/?win=secondary&connectionId=ssh-box&profile=default')

  for (const registry of [null, { connections: [{ id: 'ssh-box', kind: 'ssh', label: 'Box' }], primary: 'local' }]) {
    $connectionsRegistry.set(registry as never)
    const first = await startupDial(() => Promise.resolve('dialed'), 45_000)

    expect(first.budgetMs).toBe(45_000)
    expect(await first.dial).toBe('dialed')
    expect(startupRoute({ connectionId: 'ssh-box' }, true)).toEqual({ connectionId: 'ssh-box' })
    expect($notifications.get().some(notice => /Waking/.test(notice.message ?? ''))).toBe(false)
  }
})
