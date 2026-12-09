// @vitest-environment jsdom
import { userDeviceAgentKey } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopAgentRoster } from '@/global'
import { $fleetRoster } from '@/store/fleet-roster'
import { $userDevice } from '@/store/user-device'

import { AgentUserDeviceSetting } from './user-device-setting'

const descriptor = {
  arch: 'x64',
  cwd: '/home/me',
  device_id: 'dev-1',
  home: '/home/me',
  hostname: 'pc',
  os: 'linux' as const,
  os_version: 'Linux',
  shell: '/bin/bash',
  shell_available: true,
  temp_dir: '/tmp',
  username: 'me'
}

// A managed SSH connection whose `remoteProfile` serves the Desktop's `mara` as `default` on the box:
// the box's requests and its `off_profiles` name `default`.
const roster = {
  agents: [
    { connectionId: 'box', connectionKind: 'ssh', connectionLabel: 'Box', handle: 'mara', profile: 'mara', targetProfile: 'default' }
  ],
  sources: []
} as unknown as DesktopAgentRoster

const backendAgent = { connectionId: 'box', profile: 'default' }

describe('Execution on this computer for an SSH alias', () => {
  const setMode = vi.fn(async (agent: unknown, mode: string) => ({
    agents: { [userDeviceAgentKey(agent as typeof backendAgent)]: mode },
    descriptor
  }))

  beforeEach(() => {
    // Radix Select scrolls its options into view; jsdom has no layout.
    HTMLElement.prototype.scrollIntoView ??= () => undefined
    setMode.mockClear()
    $fleetRoster.set(roster)
    $userDevice.set({ agents: { [userDeviceAgentKey(backendAgent)]: 'off' }, descriptor })
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
      userDevice: {
        onChanged: () => () => undefined,
        setMode,
        state: async () => $userDevice.get()
      }
    }
  })

  afterEach(() => {
    cleanup()
    $fleetRoster.set(null)
    $userDevice.set(null)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('reads and saves the setting under the profile the backend names, not the Desktop name', async () => {
    await act(async () => {
      render(<AgentUserDeviceSetting owner={{ connectionId: 'box', profile: 'mara' }} />)
    })

    const trigger = screen.getByRole('combobox', { name: 'Execution on this computer' })

    expect(trigger.textContent).toBe('Off')

    await act(async () => {
      fireEvent.click(trigger)
    })
    await act(async () => {
      fireEvent.click(await screen.findByRole('option', { name: 'Always allow' }))
    })

    expect(setMode).toHaveBeenCalledWith(backendAgent, 'always')
  })
})
