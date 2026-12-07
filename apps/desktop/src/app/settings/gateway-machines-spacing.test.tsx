import { act, cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import { GatewaySettings } from './gateway-settings'

// The managed SSH update section owns its own store coverage (store/managed-updates.test.ts).
vi.mock('./managed-updates-section', () => ({ ManagedUpdatesSection: () => null }))

const list = vi.fn()
const getConnectionConfig = vi.fn()
const saveConnectionConfig = vi.fn()

const localConnection = {
  cloudOrg: '',
  envOverride: false,
  mode: 'local',
  remoteAuthMode: 'token',
  remoteOauthConnected: false,
  remoteTokenPreview: null,
  remoteTokenSet: false,
  remoteUrl: ''
}

beforeEach(() => {
  act(() => $shellChoice.set(true))
  list.mockResolvedValue({
    connections: [{ id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false }],
    primary: 'local',
    secureTokenStorage: true,
    version: 2
  })
  getConnectionConfig.mockResolvedValue(localConnection)
  saveConnectionConfig.mockResolvedValue(localConnection)
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      cloud: {
        discover: vi.fn().mockResolvedValue({ agents: [], org: null }),
        status: vi.fn().mockResolvedValue({ portalBaseUrl: 'https://portal.nousresearch.com', signedIn: true })
      },
      connections: { list },
      getConnectionConfig,
      saveConnectionConfig
    }
  })
})

afterEach(() => {
  cleanup()
  act(() => $shellChoice.set(null))
  Reflect.deleteProperty(window, 'hermesDesktop')
  vi.clearAllMocks()
})

describe('Machines page layout', () => {
  it('keeps Saved connections and the Advanced disclosure in the page overview rhythm', async () => {
    const { container } = render(<GatewaySettings />)

    const saved = await screen.findByRole('heading', { name: 'Saved connections' })
    const overview = saved.closest('.global-settings-overview')

    expect(overview, 'Saved connections must sit in the overview stack').not.toBeNull()
    // One page-level overview wraps the connection form, Saved connections and the tail — not a
    // second tail-only stack pushed down by an mt-9.
    expect(container.querySelectorAll('.global-settings-overview')).toHaveLength(1)
    expect(overview!.className).not.toContain('mt-9')
    expect(within(overview as HTMLElement).getByText('Advanced')).toBeTruthy()
  })

  it('gives the devices subpage the same overview rhythm', async () => {
    const { container } = render(<GatewaySettings subpage="devices" />)

    const saved = await screen.findByRole('heading', { name: 'Saved connections' })
    expect(saved.closest('.global-settings-overview'), 'devices subpage must sit in the overview stack').not.toBeNull()
    expect(container.querySelectorAll('.global-settings-overview')).toHaveLength(1)
  })
})
