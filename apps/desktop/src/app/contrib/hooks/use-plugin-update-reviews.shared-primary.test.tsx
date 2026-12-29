import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import {
  closeSecondaryGateways,
  configureGatewayRegistry,
  ensureGatewayForAgent,
  setPrimaryGateway,
  setPrimaryGatewayConnectionId
} from '@/store/gateway'
import { clearNotifications } from '@/store/notifications'
import { $activePluginReviews, $pluginUpdateReviews } from '@/store/plugin-update-reviews'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

import { usePluginUpdateReviews } from './use-plugin-update-reviews'

// The real gateway registry: on one multiplexed gateway every agent rides the primary socket, so showing another
// agent moves neither the socket nor the registry's own route profile.

const descriptor = (profile: string) =>
  ({ connectionId: 'local', mode: 'local', profile, registryScoped: true, sharedPrimary: true }) as HermesConnection

const originalDesktop = window.hermesDesktop

/** The one gateway: each profile has its own plugin waiting. */
const request = vi.fn(async (method: string, params?: Record<string, unknown>) =>
  method === 'plugins.manage'
    ? {
        plugins: [
          {
            description: '',
            key: `${params?.profile}-only`,
            name: `${params?.profile}-only`,
            source: 'git',
            status: 'enabled',
            update_review_status: 'needs_review',
            update_target: 'b',
            version: '1'
          }
        ]
      }
    : {}
)

beforeEach(() => {
  window.hermesDesktop = {
    getConnection: async (profile: string) => descriptor(profile),
    getConnectionFor: async ({ profile }: { profile: string }) => descriptor(profile)
  } as unknown as typeof window.hermesDesktop
  configureGatewayRegistry({
    onActiveConnectionChanged: connection => $connection.set(connection),
    onActiveRouteChanged: profile => $activeGatewayProfile.set(profile),
    onEvent: vi.fn(),
    primaryConnection: () => descriptor('default')
  })
  setPrimaryGateway({ connectionState: 'open', request } as never, 'default')
  setPrimaryGatewayConnectionId('local', 'local')
  $activeGatewayProfile.set('default')
  $connection.set(descriptor('default'))
  $pluginUpdateReviews.set({})
  $gatewayState.set('open')
})

afterEach(() => {
  cleanup()
  clearNotifications()
  closeSecondaryGateways()
  $gatewayState.set('idle')
  $connection.set(null)
  $activeGatewayProfile.set('default')
  window.hermesDesktop = originalDesktop
})

it('follows the shown agent when it switches on a shared gateway, and back', async () => {
  const shown = () => {
    const active = $activePluginReviews.get()

    return [active?.owner.profile, active?.reviews.map(review => review.name)]
  }

  renderHook(usePluginUpdateReviews)
  await vi.waitFor(() => expect(shown()).toEqual(['default', ['default-only']]))

  await act(async () => void (await ensureGatewayForAgent('local', 'beta')))
  await vi.waitFor(() => expect(shown()).toEqual(['beta', ['beta-only']]))

  await act(async () => void (await ensureGatewayForAgent('local', 'default')))
  await vi.waitFor(() => expect(shown()).toEqual(['default', ['default-only']]))
})
