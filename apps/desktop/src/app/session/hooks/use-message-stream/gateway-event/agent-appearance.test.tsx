import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { AgentOrb } from '@/components/ui/agent-orb'
import * as gateway from '@/store/gateway'
import { keepRoute } from '@/store/gateway-kept-routes'
import { $portalAgentPhotos, setPortalAgentAvatar } from '@/store/portal-agent-avatar'

import { handleLifecycleEvent } from './lifecycle'
import type { GatewayEventContext } from './types'

let dropRoute: (() => void) | undefined

afterEach(() => {
  dropRoute?.()
  cleanup()
  vi.restoreAllMocks()
  $portalAgentPhotos.set({})
  delete window.document.documentElement.dataset.hermesDesktopHost
})

it('shows the remote avatar without switching machines', async () => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  dropRoute = keepRoute('mini', 'default')
  const local = `data:image/png;base64,${btoa('hub')}`
  const remote = `data:image/png;base64,${btoa('mini')}`
  setPortalAgentAvatar('default', { image: local }, 'local')
  vi.spyOn(gateway, 'activeGatewayConnectionId').mockReturnValue('local')
  vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(async (id, _profile, method) => {
    if (method === 'profiles.list') {
      return { profiles: [{ name: 'default', has_avatar: true }] }
    }

    if (method === 'profiles.get_asset') {
      return { found: true, data: id === 'mini' ? remote : local }
    }
  })
  const hub = render(<AgentOrb connectionId="local" profile="default" />)
  const mini = render(<AgentOrb connectionId="mini" profile="default" />)

  handleLifecycleEvent({
    deps: {} as GatewayEventContext['deps'],
    event: { connectionId: 'mini', profile: 'default', type: 'gateway.ready', payload: {} },
    explicitSid: '',
    fromActiveSource: () => false,
    isActiveEvent: false,
    occurredAt: Date.now() / 1000,
    payload: {},
    scheduleConfigRefresh: vi.fn(),
    sessionId: null
  })

  await waitFor(() => expect(mini.container.querySelector('img')?.src).toBe(remote))
  expect(hub.container.querySelector('img')?.src).toBe(local)
})
