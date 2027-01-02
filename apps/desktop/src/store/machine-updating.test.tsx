// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { ComposerConnectionNotice } from '@/app/chat/composer/connection-notice'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { recordDialFailure } from '@/store/gateway-dial-failures'
import { gatewayState } from '@/store/gateway-registry-state'
import { $notifications, clearNotifications } from '@/store/notifications'
import { setGatewayState } from '@/store/session'
import { redialWindowMachineForUserOpen } from '@/store/window-machine-redial'

const REFUSAL = new Error(
  "Error invoking remote method 'hermes:connection:for': Error: Hermes on “studio” is being updated. Its chats open again when the update finishes."
)

const titles = () => $notifications.get().map(notice => notice.title)

afterEach(() => {
  cleanup()
  setGatewayState('open')
  gatewayState().dialFailures.clear()
  gatewayState().activeKey = ''
  $connectionsRegistry.set(null)
  clearNotifications()
})

it('the window says its own machine is updating until it is connected again, whatever the user opens meanwhile', async () => {
  $connectionsRegistry.set({
    connections: [{ id: 'studio', kind: 'ssh', label: 'studio' }],
    primary: 'studio'
  } as never)
  gatewayState().activeKey = 'studio-scope'
  setGatewayState('closed')

  // Another machine's dial says nothing about the one the window is on.
  recordDialFailure({ connectionId: 'attic', scope: 'attic-scope' }, REFUSAL)
  expect(titles()).toEqual([])

  recordDialFailure({ connectionId: 'studio', scope: 'studio-scope' }, REFUSAL)
  recordDialFailure({ connectionId: 'studio', scope: 'studio-scope' }, REFUSAL)
  expect(titles()).toEqual(['Hermes on studio is being updated'])

  render(<ComposerConnectionNotice machine="studio" onRetry={() => undefined} />)
  expect(screen.getByRole('status').textContent).toBe('Hermes on studio is being updated')
  expect(screen.queryByRole('button')).toBeNull()

  await expect(redialWindowMachineForUserOpen('studio')).rejects.toBe(REFUSAL)

  setGatewayState('open')
  expect(titles()).toEqual([])
  await expect(redialWindowMachineForUserOpen('studio')).resolves.toBeUndefined()
})
