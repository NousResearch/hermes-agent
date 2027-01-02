import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// One identity across renders: the tab reloads its list whenever this function changes.
const { requestGateway } = vi.hoisted(() => ({ requestGateway: async () => ({ plugins: [] }) }))

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({ useGatewayRequest: () => ({ requestGateway }) }))

import { queryClient } from '@/lib/query-client'
import { $agentPluginsStatus } from '@/store/agent-plugins'
import { closePluginInstallRequest } from '@/store/plugin-install-request'
import { $gatewayState } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { PluginInstallModal } from '../../settings/plugin-install-modal'
import { parseCatalog } from '../catalog/catalog-data'
import { $catalogCardView } from '../catalog/store'

import { PluginsTab } from './plugins-tab'

const weatherEntry = {
  name: 'weather-plugin',
  repo: 'https://github.com/example/weather-plugin',
  sha: 'a'.repeat(40),
  subdir: '',
  tier: 'community',
  category: 'weather',
  description: 'Local weather forecasts'
}

beforeEach(() => {
  $shellChoice.set(true)
  $gatewayState.set('open')
  // Install stays disabled until the installed list is in.
  $agentPluginsStatus.set('ready')
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
  queryClient.clear()
  vi.stubGlobal('hermesDesktop', {
    probePluginRepo: async () => ({ ok: true, agent: true, agentName: 'weather-plugin', desktop: false, warnings: [] })
  })
})

afterEach(() => {
  cleanup()
  closePluginInstallRequest()
  $shellChoice.set(null)
  $gatewayState.set('idle')
  vi.unstubAllGlobals()
})

describe('focus when a detail closes', () => {
  const openDetail = async () => {
    $catalogCardView.set(true)
    queryClient.setQueryData(['public-catalog', 'plugins'], parseCatalog('plugins', [weatherEntry]))
    render(
      <MemoryRouter initialEntries={['/capabilities?tab=plugins']}>
        <QueryClientProvider client={queryClient}>
          <div data-page-surface="">
            <PluginsTab profile="workbot" />
          </div>
          <PluginInstallModal />
        </QueryClientProvider>
      </MemoryRouter>
    )
    const card = (await screen.findAllByRole('button', { name: weatherEntry.name }))[0]
    card.focus()
    fireEvent.click(card)

    return { card, detail: await screen.findByRole('dialog', { name: weatherEntry.name }) }
  }

  afterEach(() => void Reflect.deleteProperty(Element.prototype, 'animate'))

  it.each(['sliding out', 'reduced motion'])(
    'moves into the install dialog that replaced it (%s), then back to the card',
    async motion => {
      const running: (() => void)[] = []

      // jsdom has no Web Animations, which is the reduced-motion path. These run until the test ends them.
      if (motion === 'sliding out') {
        const animate = () => {
          const animation = {
            cancel() {},
            onfinish: null as (() => void) | null,
            pause() {},
            play() {},
            playState: 'running'
          }
          running.push(() => animation.onfinish?.())

          return animation
        }

        Object.defineProperty(Element.prototype, 'animate', { configurable: true, value: animate })
      }

      const { card, detail } = await openDetail()
      fireEvent.click(within(detail).getByRole('button', { name: `Install ${weatherEntry.name}` }))
      expect(detail.isConnected).toBe(motion === 'sliding out')
      act(() => running.forEach(end => end()))
      expect(detail.isConnected).toBe(false)
      // Radix hands focus back in a task of its own after the unmount.
      await act(() => new Promise<void>(done => void setTimeout(done)))

      const install = screen.getByRole('dialog')
      expect(install.contains(install.ownerDocument.activeElement)).toBe(true)

      fireEvent.keyDown(install, { key: 'Escape' })
      await waitFor(() => expect(install.isConnected).toBe(false))
      await waitFor(() => expect(card.ownerDocument.activeElement).toBe(card))
    }
  )

  it('goes straight back to the card when nothing replaced it', async () => {
    const { card, detail } = await openDetail()
    fireEvent.keyDown(detail, { key: 'Escape' })
    await waitFor(() => expect(detail.isConnected).toBe(false))
    await waitFor(() => expect(card.ownerDocument.activeElement).toBe(card))
  })
})
