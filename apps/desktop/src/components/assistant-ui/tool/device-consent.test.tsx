// @vitest-environment jsdom
import type { UserDeviceState } from '@hermes/shared'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { en } from '@/i18n/en'
import { $activeSessionId } from '@/store/session'
import { $deviceConsents, $userDevice, parkDeviceConsent } from '@/store/user-device'

import { DeviceConsentStack } from './device-consent'

const copy = en.assistant.approval.device

afterEach(() => {
  cleanup()
  $deviceConsents.set([])
  $userDevice.set(null)
  $activeSessionId.set(null)
})

it('promises a lasting answer only where the answer is kept', () => {
  const ask = (connectionId: null | string) =>
    parkDeviceConsent({
      agent: { connectionId, profile: 'coder' },
      gone: () => false,
      params: { device_id: 'device-1', profile: 'coder', session_id: 's1', summary: 'ls', tool: 'terminal' },
      requestId: 'srq-1',
      sessionId: 's1',
      settled: () => undefined,
      summary: 'ls'
    })

  $activeSessionId.set('s1')
  $userDevice.set({ agents: {}, boundToGateway: true, descriptor: {} as UserDeviceState['descriptor'] })
  ask('spark')
  const view = render(<DeviceConsentStack />)
  expect(screen.getByText(copy.askBody)).toBeTruthy()

  // Hermes Light on a gateway it has no saved connection for: there is no setting to turn back on.
  view.unmount()
  ask(null)
  render(<DeviceConsentStack />)
  expect(screen.getByText(copy.askBodyUnsaved)).toBeTruthy()
  expect(screen.queryByText(copy.askBody)).toBeNull()
})
