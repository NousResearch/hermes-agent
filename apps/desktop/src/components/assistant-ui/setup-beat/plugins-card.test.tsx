import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $agentPlugins, $agentPluginsProfile } from '@/store/agent-plugins'
import type * as GatewayStore from '@/store/gateway'

import { PluginsCard } from './plugins-card'

const OWNER = { connectionId: null, profile: 'default' }

const PRESENCE = [
  { aliases: ['weather-old'], disclosure: '', name: 'weather', sentence: '', state: 'none', title: 'Weather' },
  { disclosure: '', name: 'notes', sentence: '', state: 'none', title: 'Notes' }
]

vi.mock('@/components/assistant-ui/use-connection-owner', () => ({ useConnectionOwner: () => OWNER }))
// One function for every render, as the real hook gives: the card reloads the plugin list when it changes.
const requestGateway = vi.fn(async (): Promise<unknown> => ({ plugins: $agentPlugins.get() }))

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({ useGatewayRequest: () => ({ requestGateway }) }))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  requestGatewayForAgent: async () => ({ presence: PRESENCE })
}))

afterEach(() => {
  cleanup()
  $agentPlugins.set([])
})

it('answers with a plugin that was installed before its catalog entry was renamed', async () => {
  $agentPluginsProfile.set('default')
  $agentPlugins.set([
    { catalog_name: 'weather-old', description: '', name: 'forecast', source: 'git', status: 'enabled', version: '1' }
  ])
  const onContinue = vi.fn()

  render(
    <QueryClientProvider client={new QueryClient()}>
      <I18nProvider configClient={null} initialLocale="en">
        <PluginsCard names={['weather', 'notes']} onContinue={onContinue} />
      </I18nProvider>
    </QueryClientProvider>
  )

  await screen.findByText('Weather')
  fireEvent.click(screen.getByRole('button', { name: 'Continue' }))
  expect(onContinue).toHaveBeenCalledWith(['weather'], ['Weather'])
})
