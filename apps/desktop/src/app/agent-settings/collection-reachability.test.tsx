import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { type ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ActionsCollection, BrowserCollection } from './collection-page'

vi.mock('../capabilities/toolsets/toolsets-data', () => ({
  toolsetsQueryKey: () => ['toolsets'],
  useToolsetsQuery: () => ({
    data: [
      {
        configured: true,
        description: 'Search the web',
        enabled: true,
        label: 'Search',
        name: 'search',
        tools: ['web_search']
      }
    ],
    isError: false,
    isPending: false,
    refetch: vi.fn()
  })
}))

vi.mock('./settings-editor', () => ({
  AgentToolKeys: ({ owner }: { owner: { profile: string } }) => (
    <div data-testid="agent-tool-keys">Tool API keys for {owner.profile}</div>
  )
}))

vi.mock('../settings/vault-settings', () => ({
  VaultSettings: ({ after }: { after?: ReactNode }) => (
    <div data-testid="vault-settings">
      Website logins
      {after}
    </div>
  )
}))

vi.mock('../settings/browser-real-profile-panel', () => ({
  BrowserRealProfilePanel: () => <div data-testid="browser-real-profile">Use My Real Browser Profile</div>
}))

vi.mock('../settings/config-settings', () => ({
  ConfigSettings: () => <div data-testid="browser-network">Browser network</div>
}))

afterEach(cleanup)

function mount(children: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{children}</MemoryRouter>
    </QueryClientProvider>
  )
}

describe('collection reachability', () => {
  it('keeps the tool API keys reachable at the bottom of Actions', () => {
    mount(<ActionsCollection owner={{ connectionId: 'local', profile: 'default' }} />)

    const keys = screen.getByTestId('agent-tool-keys')
    expect(keys).toBeTruthy()
    expect(screen.getByText('Tool API keys for default')).toBeTruthy()
    // Keys are the page's everyday configuration; only the toolset plumbing stays folded.
    expect(keys.closest('details')).toBeNull()
  })

  it('shows the real browser profile on Website logins, outside any Advanced fold', () => {
    const view = mount(<BrowserCollection owner={{ connectionId: 'local', profile: 'default' }} />)

    expect(screen.getByTestId('vault-settings')).toBeTruthy()
    expect(screen.getByTestId('browser-real-profile')).toBeTruthy()
    // Private-URL network switches live in Settings > Network, not on an agent's logins page.
    expect(screen.queryByTestId('browser-network')).toBeNull()
    expect(view.container.querySelector('details')).toBeNull()
  })
})
