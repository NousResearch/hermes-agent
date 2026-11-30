import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const { requestGateway } = vi.hoisted(() => ({ requestGateway: vi.fn() }))
vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({ useGatewayRequest: () => ({ requestGateway }) }))
vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getProfiles: async () => ({ profiles: [] })
}))

import { queryClient } from '@/lib/query-client'
import {
  $pluginInstallRequest,
  closePluginInstallRequest,
  openPluginInstallRequest
} from '@/store/plugin-install-request'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'

import { PluginInstallModal } from './plugin-install-modal'

const SHA = 'a'.repeat(40)
const HASH = 'b'.repeat(64)

const capabilities = {
  declared: ['conversation.cards', 'llm.session_fork', 'skills.catalog'],
  supported: ['conversation.cards', 'llm.session_fork'],
  unsupported: ['skills.catalog'],
  hash: HASH,
  descriptions: {
    'conversation.cards': 'Post display-only cards',
    'llm.session_fork': 'Reads session and memory; spends tokens'
  }
}

const installs = () =>
  requestGateway.mock.calls.filter(([method, params]) => method === 'plugins.manage' && params?.action === 'install')

beforeEach(() => {
  vi.clearAllMocks()
  queryClient.clear()
  closePluginInstallRequest()
  $activeGatewayProfile.set('default')
  $connection.set({ mode: 'remote' } as NonNullable<ReturnType<typeof $connection.get>>)
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  requestGateway.mockImplementation(async (_method, params) =>
    params?.action === 'inspect'
      ? { ok: true, agent: true, desktop: false, agent_name: 'demo', sha: SHA, warnings: [], capabilities }
      : params?.action === 'install'
        ? { ok: true, plugin_name: 'demo', enabled: true }
        : { plugins: [] }
  )
})
afterEach(() => {
  cleanup()
  closePluginInstallRequest()
  delete window.document.documentElement.dataset.hermesDesktopHost
})

function open(catalog = true) {
  render(
    <MemoryRouter>
      <QueryClientProvider client={queryClient}>
        <PluginInstallModal />
      </QueryClientProvider>
    </MemoryRouter>
  )
  act(() =>
    openPluginInstallRequest({
      repo: 'example/demo',
      ...(catalog ? { catalogName: 'demo' } : {}),
      sha: SHA,
      profile: 'research'
    })
  )
}

it('discloses powers outside Advanced and sends only the explicitly selected subset', async () => {
  open()
  const cards = await screen.findByRole('checkbox', { name: /conversation.cards/ })
  expect((cards as HTMLInputElement).checked).toBe(false)
  expect(screen.getByText('Reads session and memory; spends tokens')).toBeTruthy()
  expect(screen.getByText(/not available on this Hermes/)).toBeTruthy()
  expect(screen.queryByRole('checkbox', { name: /skills.catalog/ })).toBeNull()
  fireEvent.click(cards)
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await waitFor(() => expect(installs()).toHaveLength(1))
  expect(installs()[0][1]).toMatchObject({
    profile: 'research',
    capability_consent: { sha: SHA, hash: HASH, approved: ['conversation.cards'] }
  })
  await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
})

it('declining all capabilities still installs with an explicit empty approval', async () => {
  open()
  await screen.findByRole('checkbox', { name: /conversation.cards/ })
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await waitFor(() => expect(installs()).toHaveLength(1))
  expect(installs()[0][1]).toMatchObject({ capability_consent: { approved: [] } })
})

it('refuses to submit a capability review for a different custom pin', async () => {
  open(false)
  await screen.findByRole('checkbox', { name: /conversation.cards/ })
  const pin = screen.getByRole('textbox', { name: /pin/i })
  fireEvent.change(pin, { target: { value: 'c'.repeat(40) } })
  expect((screen.getByRole('button', { name: /^Install$/ }) as HTMLButtonElement).disabled).toBe(true)
})

it('waits for a late disclosure to paint before an install click can grant it', async () => {
  let resolve!: (value: unknown) => void

  const pending = new Promise(done => {
    resolve = done
  })

  requestGateway.mockImplementation(async (_method, params) =>
    params?.action === 'inspect' ? pending : { plugins: [] }
  )
  open()
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await act(async () => resolve({ ok: true, agent: true, desktop: false, sha: SHA, capabilities }))
  await screen.findByRole('checkbox', { name: /conversation.cards/ })
  expect(installs()).toHaveLength(0)
})

it.each(['profile', 'connection'])('invalidates the review after an active %s switch', async kind => {
  open()
  fireEvent.click(await screen.findByRole('checkbox', { name: /conversation.cards/ }))
  act(() =>
    kind === 'profile'
      ? $activeGatewayProfile.set('other')
      : $connection.set({ mode: 'local' } as NonNullable<ReturnType<typeof $connection.get>>)
  )
  await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
  expect(installs()).toHaveLength(0)
})
