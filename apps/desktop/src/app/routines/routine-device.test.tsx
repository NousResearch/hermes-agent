// @vitest-environment jsdom
import { userDeviceAgentKey } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ApiClient from '@/api/client'
import type { DesktopConnectionsRegistry } from '@/global'
import type { CronJob } from '@/hermes'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $keepAwakeMode } from '@/store/keep-awake'
import { $connection } from '@/store/session'
import { $userDevice } from '@/store/user-device'

import { probeFreshness, unattendedGaps } from './routine-device'
import { RoutineDeviceCard } from './routine-device-card'
import { routineDeviceCopy } from './routine-device-copy'
import type { RoutineSource } from './routine-source'

// The HTTP seam every cron call goes through: the request Desktop would send is what is asserted.
const wire = vi.hoisted(() => ({ hermesApi: vi.fn() }))

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<typeof ApiClient>()),
  hermesApi: wire.hermesApi
}))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

const copy = routineDeviceCopy('en')
const DEVICE = 'laptop-7f3a9c21'

const descriptor = {
  arch: 'x64',
  cwd: '/home/me',
  device_id: DEVICE,
  home: '/home/me',
  hostname: 'my-laptop',
  os: 'linux' as const,
  os_version: 'Linux',
  shell: '/bin/bash',
  shell_available: true,
  temp_dir: '/home/me/tmp',
  username: 'me'
}

const registry = {
  connections: [{ id: 'box', kind: 'url', label: 'Homelab', url: 'https://box.lan' }],
  primary: 'local',
  version: 1
} as unknown as DesktopConnectionsRegistry

const job = {
  deliver: 'local',
  enabled: true,
  id: 'job-tidy',
  name: 'Tidy downloads',
  profile: 'default',
  prompt: 'Tidy ~/Downloads',
  schedule: { expr: '0 3 * * *', kind: 'cron' },
  state: 'scheduled'
} as CronJob

const source = {
  connectionId: 'box',
  createScope: () => ({}),
  error: null,
  jobs: [job],
  loading: false,
  mutate: async (change: (isCurrent: () => boolean) => Promise<unknown>) => change(() => true),
  refresh: async () => undefined,
  scopeFor: () => ({ connectionId: 'box', profile: 'default' })
} as unknown as RoutineSource

describe('routine device model', () => {
  it('names every unattended gap here, and only judges this computer', () => {
    const base = { agentOn: true, bridge: true, staysAwake: true, staysOpen: true, thisComputer: true }

    expect(unattendedGaps(base)).toEqual([])
    expect(unattendedGaps({ ...base, agentOn: false, staysAwake: false, staysOpen: false })).toEqual([
      'agentOff',
      'appCloses',
      'sleeps'
    ])
    expect(unattendedGaps({ ...base, bridge: false })).toEqual(['noBridge'])
    expect(unattendedGaps({ ...base, staysOpen: false, thisComputer: false })).toEqual(['otherComputer'])
  })

  it('reads the last check as never, fresh or stale', () => {
    const now = Date.parse('2026-12-17T12:00:00Z')

    expect(probeFreshness(null, now)).toBe('never')
    expect(probeFreshness({ checked_at: '2026-12-17T11:00:00Z', connected: true }, now)).toBe('connected')
    expect(probeFreshness({ checked_at: '2026-12-17T11:00:00Z', connected: false }, now)).toBe('missing')
    expect(probeFreshness({ checked_at: '2026-12-15T11:00:00Z', connected: true }, now)).toBe('stale')
  })
})

describe('Routines ▸ Where it runs', () => {
  beforeEach(() => {
    wire.hermesApi.mockReset()
    $fleetRoster.set({ agents: [], sources: [] } as never)
    $connectionsRegistry.set(registry)
    $keepAwakeMode.set('off')
    $userDevice.set({
      agents: { [userDeviceAgentKey({ connectionId: 'box', profile: 'default' })]: 'off' },
      descriptor
    })
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
      minimizeToTray: {
        get: async () => ({ available: true, enabled: false }),
        onChanged: () => () => undefined,
        set: async () => ({ available: true, enabled: false })
      },
      userDevice: { onChanged: () => () => undefined, state: async () => $userDevice.get() }
    }
  })

  afterEach(() => {
    cleanup()
    $userDevice.set(null)
    $connectionsRegistry.set(null)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('warns before requiring this computer, then sends requires_device on the update route', async () => {
    wire.hermesApi.mockResolvedValue({ ...job, requires_device: DEVICE })
    render(<RoutineDeviceCard job={job} source={source} />)

    expect(await screen.findByText('Homelab')).toBeTruthy()
    expect(screen.getByText(copy.needsNothing)).toBeTruthy()

    await act(async () => {
      fireEvent.click(screen.getByRole('checkbox'))
    })

    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText(copy.warnTitle)).toBeTruthy()
    expect(within(dialog).getByText(copy.gaps.appCloses)).toBeTruthy()
    expect(within(dialog).getByText(copy.gaps.sleeps)).toBeTruthy()
    expect(within(dialog).getByText(/This computer is Off for/)).toBeTruthy()
    expect(wire.hermesApi).not.toHaveBeenCalled()

    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: copy.requireAnyway }))
    })

    expect(wire.hermesApi).toHaveBeenCalledTimes(1)
    const request = wire.hermesApi.mock.calls[0][0] as { body?: unknown; method?: string; path: string }
    expect(request.method).toBe('PUT')
    expect(request.path).toMatch(/^\/api\/cron\/jobs\/job-tidy/)
    expect(request.body).toEqual({ updates: { requires_device: DEVICE } })
  })

  it('names the machine this window is switched onto, not "the agent’s machine"', () => {
    $connection.set({ connectionId: 'box', mode: 'remote' } as never)

    try {
      render(<RoutineDeviceCard job={job} source={{ ...source, connectionId: null }} />)
      expect(screen.getByText('Homelab')).toBeTruthy()
      expect(screen.queryByText(copy.hostAgentMachine)).toBeNull()
    } finally {
      $connection.set(null)
    }
  })

  it('shows the required computer and how fresh its last check is', () => {
    const checked = new Date(Date.now() - 5 * 60_000).toISOString()

    const needing = {
      ...job,
      device_probe: { checked_at: checked, connected: false, device_id: DEVICE, last_seen_at: null },
      requires_device: DEVICE
    } as CronJob

    render(<RoutineDeviceCard job={needing} source={source} />)

    expect(screen.getByText(copy.needsThisComputer)).toBeTruthy()
    expect(screen.getByText(/^Not connected · /)).toBeTruthy()
    expect(screen.getByText(copy.neverSeen)).toBeTruthy()
    expect((screen.getByRole('checkbox') as HTMLButtonElement).getAttribute('data-state')).toBe('checked')
  })
})
