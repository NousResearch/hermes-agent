// @vitest-environment jsdom
import { createHash } from 'node:crypto'

import { userDeviceAgentKey } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $userDevice, deviceDeclaration } from '@/store/user-device'

import { userDeviceTargetKey } from '../../../electron/user-device/target'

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

describe('Remote execution for an SSH alias', () => {
  const setMode = vi.fn(async (agent: unknown, mode: string) => ({
    defaultMode: $userDevice.get()!.defaultMode,
    agents: { [userDeviceAgentKey(agent as typeof owner)]: mode },
    descriptor
  }))

  beforeEach(() => {
    setMode.mockReset()
    $fleetRoster.set({ agents: [], sources: [] } as never)
    $userDevice.set({ agents: {}, defaultMode: 'unset', descriptor })
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
      userDevice: { onChanged: () => () => undefined, setMode, state: async () => $userDevice.get() }
    }
  })

  afterEach(() => {
    cleanup()
    clearNotifications()
    $connectionsRegistry.set(null)
    $fleetRoster.set(null)
    $userDevice.set(null)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it("reads Off until asked, and saves On under the profile the connection's route serves, not the Desktop name", async () => {
    $connectionsRegistry.set(registry)

    await act(async () => {
      render(<AgentUserDeviceSetting owner={owner} />)
    })
    expect(screen.getByRole('switch', { name: 'Remote execution' }).getAttribute('aria-checked')).toBe('false')
    expect(screen.getByText(/Not asked yet/)).toBeTruthy()

    await act(async () => {
      fireEvent.click(screen.getByRole('switch', { name: 'Remote execution' }))
    })

    expect(setMode).toHaveBeenCalledWith({ connectionId: 'box', profile: 'default' }, 'on')
    expect(screen.queryByText(/Not asked yet/)).toBeNull()
    await act(async () => {
      fireEvent.click(screen.getByRole('switch', { name: 'Remote execution' }))
    })
    expect(setMode).toHaveBeenLastCalledWith({ connectionId: 'box', profile: 'default' }, 'off')
    expect(await deviceDeclaration('box')).toMatchObject({ off_profiles: ['default'] })
  })

  it('offers the all-agents switch in Desktop: off, this agent reads Off without the first-use note', async () => {
    const setMayAsk = vi.fn(async (mayAsk: boolean) => ({ ...$userDevice.get()!, mayAsk }))

    Object.assign(window.hermesDesktop!.userDevice!, { setMayAsk })
    $connectionsRegistry.set(registry)
    $userDevice.set({ agents: {}, defaultMode: 'unset', descriptor, mayAsk: true })

    await act(async () => {
      render(<AgentUserDeviceSetting owner={owner} />)
    })
    const all = screen.getByRole('switch', { name: 'Remote agents may ask to use this computer' })

    expect(all.getAttribute('aria-checked')).toBe('true')
    await act(async () => {
      fireEvent.click(all)
    })
    expect(setMayAsk).toHaveBeenCalledWith(false)
    await waitFor(() => expect(all.getAttribute('aria-checked')).toBe('false'))
    expect(screen.getByRole('switch', { name: 'Remote execution' }).getAttribute('aria-checked')).toBe('false')
    expect(screen.queryByText(/Not asked yet/)).toBeNull()
    expect(await deviceDeclaration('box')).toEqual({ connection_id: 'box', device_id: 'dev-1', mode: 'off' })
  })

  it('starts Off in Lite and opts in only the SSH backend profile', async () => {
    $connectionsRegistry.set(registry)
    $userDevice.set({ agents: {}, defaultMode: 'off', descriptor })

    await act(async () => {
      render(<AgentUserDeviceSetting owner={owner} />)
    })
    const toggle = screen.getByRole('switch', { name: 'Remote execution' })

    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(screen.queryByText(/Not asked yet/)).toBeNull()
    expect(screen.queryByRole('switch', { name: /may ask/ })).toBeNull()
    await act(async () => {
      fireEvent.click(toggle)
    })
    await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('true'))
    expect(setMode).toHaveBeenCalledWith(
      { connectionId: 'box', profile: 'default' },
      'on',
      createHash('sha256').update(userDeviceTargetKey(registry.connections[0])).digest('hex')
    )
    expect(await deviceDeclaration('box')).toMatchObject({ on_profiles: ['default'] })
    await act(async () => {
      fireEvent.click(toggle)
    })
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(await deviceDeclaration('box')).toMatchObject({ mode: 'off' })
  })

  it('shows the Light gateway and keeps execution off when main asks for a refresh', async () => {
    const target = {
      id: 'box',
      kind: 'remote' as const,
      label: 'Box',
      url: 'https://box.test/gateway',
      cloudAccountId: 'team',
      cloudMachineId: 'first'
    }
    const row = { ...target, tokenPreview: 'preview', tokenSet: true }
    const replacement = { ...row, url: 'https://new.test/gateway', cloudMachineId: 'second' }
    const list = vi.fn(async () => ({ ...registry, connections: [replacement] }))
    Object.assign(window.hermesDesktop!, { connections: { list } })
    $connectionsRegistry.set({ ...registry, connections: [row] })
    $userDevice.set({ agents: {}, defaultMode: 'off', descriptor })
    setMode.mockRejectedValueOnce(new Error('The gateway connection changed. Refresh settings and try again.'))

    await act(async () => {
      render(<AgentUserDeviceSetting owner={owner} />)
    })
    expect(screen.getByText(/box\.test\/gateway/)).toBeTruthy()
    const toggle = screen.getByRole('switch', { name: 'Remote execution' })
    fireEvent.click(toggle)
    await waitFor(() => expect($notifications.get()[0]?.message).toMatch(/refresh/i))
    expect(setMode).toHaveBeenCalledWith(owner, 'on', createHash('sha256').update(userDeviceTargetKey(target)).digest('hex'))
    const refresh = $notifications.get()[0].action
    expect(refresh?.label).toBe('Refresh')
    await act(async () => {
      refresh!.onClick()
    })
    expect(screen.getByText(/new\.test\/gateway/)).toBeTruthy()
    expect(setMode).toHaveBeenCalledTimes(1)
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(await deviceDeclaration('box')).toMatchObject({ mode: 'off' })
  })

  it('offers an independent tool install before granting Lite execution', async () => {
    $connectionsRegistry.set(registry)
    $userDevice.set({ agents: {}, defaultMode: 'off', descriptor })
    const ripgrep = vi.fn(async (action: string) => ({
      status: action === 'install' ? 'installed' : 'missing', version: '15.2.0'
    }))
    Object.assign(window.hermesDesktop!.userDevice!, { ripgrep })

    await act(async () => {
      render(<AgentUserDeviceSetting owner={owner} />)
    })
    expect(screen.getByRole('switch').getAttribute('aria-checked')).toBe('false')
    fireEvent.click(screen.getByRole('button', { name: 'Install' }))
    await screen.findByRole('button', { name: 'Remove' })
    expect(ripgrep.mock.calls.flat()).toEqual(['state', 'install'])
    expect(setMode).not.toHaveBeenCalled()
    expect(screen.getByRole('switch').getAttribute('aria-checked')).toBe('false')
  })

  it('cannot opt in from a stale settings page after a Lite connection was removed', async () => {
    $connectionsRegistry.set({ ...registry, connections: [] })
    $userDevice.set({ agents: {}, defaultMode: 'off', descriptor })

    await act(async () => {
      render(<AgentUserDeviceSetting owner={owner} />)
    })
    expect(screen.queryByRole('switch', { name: 'Remote execution' })).toBeNull()
  })

  it('saves nothing while the connection is not known yet', async () => {
    await act(async () => {
      render(<AgentUserDeviceSetting owner={owner} />)
    })

    expect(screen.getByRole('switch', { name: 'Remote execution' })).toHaveProperty('disabled', true)
  })
})
