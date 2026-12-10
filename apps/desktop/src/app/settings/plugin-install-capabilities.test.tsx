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
  declared: ['conversation.cards', 'llm.session_fork'],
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
  vi.unstubAllGlobals()
  closePluginInstallRequest()
  delete window.document.documentElement.dataset.hermesDesktopHost
})

function open(catalog = true, force = false) {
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
      force,
      profile: 'research'
    })
  )
}

it('lists risk descriptions without checkboxes and Install sends one bound decision', async () => {
  open()
  await screen.findByText('conversation.cards')
  expect(screen.getByText('Reads session and memory; spends tokens')).toBeTruthy()
  expect(screen.queryAllByRole('checkbox')).toHaveLength(0)
  expect(screen.queryByText(/skills.catalog/)).toBeNull()
  expect(screen.queryByText(/on by default|can be turned off/i)).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await waitFor(() => expect(installs()).toHaveLength(1))
  expect(installs()[0][1]).toMatchObject({
    profile: 'research',
    capability_consent: { sha: SHA, hash: HASH }
  })
  expect(installs()[0][1].capability_consent).toEqual({ sha: SHA, hash: HASH })
  await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
})

it('Cancel makes no install or consent write', async () => {
  open()
  await screen.findByText('conversation.cards')
  fireEvent.click(screen.getByRole('button', { name: /^Cancel$/ }))
  await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
  expect(installs()).toHaveLength(0)
})

it('refuses to submit a capability review for a different custom pin and explains the mismatch', async () => {
  open(false)
  await screen.findByText('conversation.cards')
  const pin = screen.getByRole('textbox', { name: /pin/i })
  const requested = 'c'.repeat(40)
  fireEvent.change(pin, { target: { value: requested } })
  await waitFor(() => expect(screen.getByRole('alert').textContent).toContain(requested))
  expect(screen.getByRole('alert').textContent).toMatch(/review|inspect/i)
  expect((screen.queryByRole('button', { name: /^Install$/ }) as HTMLButtonElement | null)?.disabled ?? true).toBe(true)
})

it('re-inspects a custom pin and replaces the list with the new revisions declaration', async () => {
  const requested = 'c'.repeat(40)

  const revised = {
    ...capabilities,
    hash: 'd'.repeat(64),
    declared: ['conversation.cards', 'llm.side_question'],
    descriptions: { 'conversation.cards': 'Post display-only cards', 'llm.side_question': 'Ask a side question' }
  }

  let resolve!: (value: unknown) => void

  const pending = new Promise(done => {
    resolve = done
  })

  requestGateway.mockImplementation(async (_method, params) =>
    params?.action === 'inspect'
      ? params.ref
        ? pending
        : { ok: true, agent: true, desktop: false, sha: SHA, capabilities }
      : params?.action === 'install'
        ? { ok: true, plugin_name: 'demo' }
        : { plugins: [] }
  )
  open(false)
  await screen.findByText('conversation.cards')
  fireEvent.change(screen.getByRole('textbox', { name: /pin/i }), { target: { value: requested } })
  await waitFor(() =>
    expect(requestGateway).toHaveBeenCalledWith(
      'plugins.manage',
      expect.objectContaining({ action: 'inspect', ref: requested }),
      expect.any(Number)
    )
  )
  expect(screen.queryByText('conversation.cards')).toBeNull()
  await act(async () => resolve({ ok: true, agent: true, desktop: false, sha: requested, capabilities: revised }))
  expect(await screen.findByText('conversation.cards')).toBeTruthy()
  expect(screen.getByText('llm.side_question')).toBeTruthy()
  expect(screen.queryByText('llm.session_fork')).toBeNull()
  expect((screen.getByRole('button', { name: /^Install$/ }) as HTMLButtonElement).disabled).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await waitFor(() => expect(installs()).toHaveLength(1))
  expect(installs()[0][1]).toMatchObject({
    ref: requested,
    capability_consent: { sha: requested, hash: revised.hash }
  })
})

it('drops a late pin review after editing to an invalid pin, then re-reviews when cleared', async () => {
  const requested = 'c'.repeat(40)
  let resolve!: (value: unknown) => void

  const pending = new Promise(done => {
    resolve = done
  })

  requestGateway.mockImplementation(async (_method, params) =>
    params?.action === 'inspect'
      ? params.ref
        ? pending
        : { ok: true, agent: true, desktop: false, sha: SHA, capabilities }
      : { plugins: [] }
  )
  open(false)
  await screen.findByText('conversation.cards')
  const pin = screen.getByRole('textbox', { name: /pin/i })
  fireEvent.change(pin, { target: { value: requested } })
  fireEvent.change(pin, { target: { value: 'bad' } })
  await act(async () => resolve({ ok: true, agent: true, desktop: false, sha: requested, capabilities }))
  expect(screen.queryByText('conversation.cards')).toBeNull()
  expect((screen.getByRole('button', { name: /^Install$/ }) as HTMLButtonElement).disabled).toBe(true)
  fireEvent.change(pin, { target: { value: '' } })
  expect(await screen.findByText('conversation.cards')).toBeTruthy()
})

it('names the exact pin and inspection failure without installing', async () => {
  const requested = 'c'.repeat(40)
  requestGateway.mockImplementation(async (_method, params) =>
    params?.action === 'inspect'
      ? params.ref
        ? { ok: false, error: 'Git fetch failed: unknown revision' }
        : { ok: true, agent: true, desktop: false, sha: SHA, capabilities }
      : { plugins: [] }
  )
  open(false)
  await screen.findByText('conversation.cards')
  fireEvent.change(screen.getByRole('textbox', { name: /pin/i }), { target: { value: requested } })
  await waitFor(() => {
    expect(screen.getByRole('alert').textContent).toContain(requested)
    expect(screen.getByRole('alert').textContent).toContain('unknown revision')
  })
  expect(installs()).toHaveLength(0)
  expect(screen.queryByRole('button', { name: /^Install$/ })).toBeNull()
})

it('refuses a pin mismatch even when the inspected revision declares no capabilities', async () => {
  requestGateway.mockImplementation(async (_method, params) =>
    params?.action === 'inspect' ? { ok: true, agent: true, desktop: false, sha: SHA, warnings: [] } : { plugins: [] }
  )
  open(false)
  const pin = await screen.findByRole('textbox', { name: /pin/i })
  await waitFor(() =>
    expect((screen.getByRole('button', { name: /^Install$/ }) as HTMLButtonElement).disabled).toBe(false)
  )
  fireEvent.change(pin, { target: { value: 'c'.repeat(40) } })
  await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('c'.repeat(40)))
  expect(screen.queryByRole('button', { name: /^Install$/ })).toBeNull()
})

it('keeps catalog inspection bound to the catalog entry with no arbitrary pin input', async () => {
  open()
  await screen.findByText('conversation.cards')
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }))
  expect(screen.queryByRole('textbox', { name: /pin/i })).toBeNull()
  const inspections = requestGateway.mock.calls.filter(([, params]) => params?.action === 'inspect')
  expect(inspections.every(([, params]) => params.catalog_name === 'demo' && !params.ref)).toBe(true)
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
  await screen.findByText('conversation.cards')
  expect(installs()).toHaveLength(0)
})

it.each(['profile', 'connection'])('invalidates the review after an active %s switch', async kind => {
  open()
  await screen.findByText('conversation.cards')
  act(() =>
    kind === 'profile'
      ? $activeGatewayProfile.set('other')
      : $connection.set({ mode: 'local' } as NonNullable<ReturnType<typeof $connection.get>>)
  )
  await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
  expect(installs()).toHaveLength(0)
})

it.each([
  ['browser', true, false],
  ['browser', false, false],
  ['browser', true, true],
  ['browser', false, true],
  ['electron', true, false],
  ['electron', false, false],
  ['electron', true, true],
  ['electron', false, true]
] as const)('discloses one install decision on %s, catalog=%s, force=%s', async (host, catalog, force) => {
  if (host === 'electron') {
    delete window.document.documentElement.dataset.hermesDesktopHost
    vi.stubGlobal('hermesDesktop', {
      probePluginRepo: vi.fn(async () => ({
        ok: true,
        agent: true,
        desktop: false,
        sha: SHA,
        declaredCapabilities: capabilities.declared
      }))
    })
  }

  open(catalog, force)
  await screen.findByText('conversation.cards')
  expect(screen.queryAllByRole('checkbox')).toHaveLength(0)
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await waitFor(() => expect(installs()).toHaveLength(1))
  expect(installs()[0][1]).toMatchObject({
    force,
    capability_consent: { sha: SHA, hash: HASH }
  })
})

it('does not replace the current review when an older inspection arrives late', async () => {
  const older = 'c'.repeat(40)
  const newer = 'd'.repeat(40)
  let resolve!: (value: unknown) => void

  const pending = new Promise(done => {
    resolve = done
  })

  requestGateway.mockImplementation(async (_method, params) =>
    params?.action === 'inspect'
      ? params.ref === older
        ? pending
        : {
            ok: true,
            agent: true,
            desktop: false,
            sha: params.ref || SHA,
            capabilities: { ...capabilities, hash: params.ref ? 'e'.repeat(64) : HASH }
          }
      : params?.action === 'install'
        ? { ok: true, plugin_name: 'demo' }
        : { plugins: [] }
  )
  open(false)
  await screen.findByText('conversation.cards')
  const pin = screen.getByRole('textbox', { name: /pin/i })
  fireEvent.change(pin, { target: { value: older } })
  await waitFor(() =>
    expect(requestGateway).toHaveBeenCalledWith(
      'plugins.manage',
      expect.objectContaining({ action: 'inspect', ref: older }),
      expect.any(Number)
    )
  )
  fireEvent.change(pin, { target: { value: newer } })
  await screen.findByText('conversation.cards')
  await act(async () => resolve({ ok: true, agent: true, desktop: false, sha: older, capabilities }))
  expect(screen.queryAllByRole('checkbox')).toHaveLength(0)
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await waitFor(() => expect(installs()).toHaveLength(1))
  expect(installs()[0][1]).toMatchObject({
    ref: newer,
    capability_consent: { sha: newer, hash: 'e'.repeat(64) }
  })
})

it('replaces an earlier install failure with the new pins inspection failure', async () => {
  const pin = 'c'.repeat(40)
  requestGateway.mockImplementation(async (_method, params) =>
    params?.action === 'inspect'
      ? params.ref
        ? { ok: false, error: 'Git fetch failed: unknown revision' }
        : { ok: true, agent: true, desktop: false, sha: SHA, capabilities }
      : params?.action === 'install'
        ? { ok: false, error: 'Install failed: already exists' }
        : { plugins: [] }
  )
  open(false)
  await screen.findByText('conversation.cards')
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('already exists'))
  fireEvent.change(screen.getByRole('textbox', { name: /pin/i }), { target: { value: pin } })
  await waitFor(() => {
    expect(screen.getByRole('alert').textContent).toContain(pin)
    expect(screen.getByRole('alert').textContent).toContain('unknown revision')
  })
  expect(screen.getByRole('alert').textContent).not.toContain('already exists')
  expect(installs()).toHaveLength(1)
})

it('starts a new dialog with a fresh disclosure', async () => {
  open()
  await screen.findByText('conversation.cards')
  act(() => closePluginInstallRequest())
  act(() => openPluginInstallRequest({ repo: 'example/demo', catalogName: 'demo', sha: SHA, profile: 'research' }))
  expect(await screen.findByText('conversation.cards')).toBeTruthy()
})
