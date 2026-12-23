import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { createRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'
import type { HermesApiRequest } from '@/global'
import { queryClient } from '@/lib/query-client'
import { $shellChoice } from '@/store/shell-variant'

import type { ConfigSettings as ConfigSettingsType } from './config-settings'
import { SettingsOwnerContext } from './profile-scope'

const config = { model_context_length: 0, delegation: { max_iterations: 50 } }

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual<typeof ConfigApi>('@/api/config')),
  profileScopeKey: (scope?: unknown) => (typeof scope === 'string' && scope.trim()) || 'default',
  getHermesConfigRecord: async () => structuredClone(config),
  getHermesConfigSchema: async () => ({
    fields: {
      model_context_length: { type: 'number', description: 'Context window' },
      'delegation.max_iterations': { type: 'number', description: 'Max iterations' }
    }
  }),
  saveHermesConfig: async () => ({ ok: true }),
  getElevenLabsVoices: async () => ({ available: false }),
  setApiRequestProfile: () => {}
}))

vi.mock('../hooks/use-on-profile-switch', () => ({ useOnProfileSwitch: () => {} }))

// The main-model picker needs a live model catalog; the agent page files the section's rows in its
// Advanced disclosure, which is all this test reads.
vi.mock('./model-settings', () => ({
  ModelSettings: ({ advancedChildren, defaultsExtra }: { advancedChildren?: ReactNode; defaultsExtra?: ReactNode }) => (
    <div>
      {defaultsExtra}
      {advancedChildren}
    </div>
  ),
  ModelSettingsSkeleton: () => null,
  prefetchModelSettings: () => () => {}
}))

let ConfigSettings: typeof ConfigSettingsType

beforeAll(async () => {
  ;({ ConfigSettings } = await import('./config-settings'))
}, 60_000)

beforeEach(() => {
  queryClient.clear()
  $shellChoice.set(true)
  window.hermesDesktop = {
    ...window.hermesDesktop,
    api: async (request: HermesApiRequest) => {
      if (request.path === '/api/delegation/routing') {
        return {
          configured: 'default',
          blocked_reason: null,
          backends: [
            { name: 'default', label: 'default', description: '', available: true, reason: '', builtin: true }
          ],
          model_map: { options: [], default: null },
          profile_routes: { profiles: [], default: null },
          profiles: ['default']
        }
      }

      if (request.path.startsWith('/api/model/options')) {
        return { providers: [] }
      }

      throw new Error('404: Not Found')
    }
  } as typeof window.hermesDesktop
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

it("files the main model's context window above the Subagent defaults heading, not under it", async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  render(
    <MemoryRouter>
      <QueryClientProvider client={client}>
        <SettingsOwnerContext.Provider value={{ connectionId: 'local', profile: 'default' }}>
          <ConfigSettings activeSectionId="model" agentLayout agentModel importInputRef={createRef()} />
        </SettingsOwnerContext.Provider>
      </QueryClientProvider>
    </MemoryRouter>
  )

  const heading = await screen.findByText('Subagent defaults')
  const contextWindow = globalThis.document.getElementById('setting-field-model_context_length')!
  const subagentRow = globalThis.document.getElementById('setting-field-delegation.max_iterations')!

  const follows = (a: Node, b: Node) => Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING)

  expect(follows(contextWindow, heading)).toBe(true)
  expect(follows(heading, subagentRow)).toBe(true)
})
