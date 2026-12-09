// @vitest-environment jsdom
import { userDeviceAgentKey } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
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

// A managed SSH connection pinned to the box's `default` profile: the Desktop's `mara` is served as
// `default` there, and the box's requests and `off_profiles` name `default`. No roster row names `mara`.
const registry = {
  connections: [{ host: 'box.lan', id: 'box', kind: 'ssh', label: 'Box', remoteProfile: 'default' }],
  primary: 'local',
  version: 1
} as unknown as DesktopConnectionsRegistry

const owner = { connectionId: 'box', profile: 'mara' }

describe('Execution on this computer for an SSH alias', () => {
  const setMode = vi.fn(async (agent: unknown, mode: string) => ({
    agents: { [userDeviceAgentKey(agent as typeof owner)]: mode },
    descriptor
  }))

  beforeEach(() => {
    // Radix Select scrolls its options into view; jsdom has no layout.
    HTMLElement.prototype.scrollIntoView ??= () => undefined
    setMode.mockClear()
    $fleetRoster.set({ agents: [], sources: [] } as never)
    $userDevice.set({ agents: {}, descriptor })
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
      userDevice: { onChanged: () => () => undefined, setMode, state: async () => $userDevice.get() }
    }
  })

  afterEach(() => {
    cleanup()
    $connectionsRegistry.set(null)
    $fleetRoster.set(null)
    $userDevice.set(null)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it("saves Off under the profile the connection's route serves, not the Desktop name", async () => {
    $connectionsRegistry.set(registry)

    await act(async () => {
      render(<AgentUserDeviceSetting owner={owner} />)
    })
    await act(async () => {
      fireEvent.click(screen.getByRole('combobox', { name: 'Execution on this computer' }))
    })
    await act(async () => {
      fireEvent.click(await screen.findByRole('option', { name: 'Off' }))
    })

    expect(setMode).toHaveBeenCalledWith({ connectionId: 'box', profile: 'default' }, 'off')
  })

  it('saves nothing while the connection is not known yet', async () => {
    await act(async () => {
      render(<AgentUserDeviceSetting owner={owner} />)
    })

    expect(screen.getByRole('combobox', { name: 'Execution on this computer' })).toHaveProperty('disabled', true)
  })
})
