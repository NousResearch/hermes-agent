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

it('pre-checks supported declarations and submits only the subset left checked', async () => {
  open()
  const cards = await screen.findByRole('checkbox', { name: /conversation.cards/ })
  expect((cards as HTMLInputElement).checked).toBe(true)
  expect(screen.getByText('Reads session and memory; spends tokens')).toBeTruthy()
  expect(screen.getByText(/not available on this Hermes/)).toBeTruthy()
  expect(screen.queryByRole('checkbox', { name: /skills.catalog/ })).toBeNull()
  expect((screen.getByRole('checkbox', { name: /llm.session_fork/ }) as HTMLInputElement).checked).toBe(true)
  expect(screen.getByText(/on by default.*turn.*off/i)).toBeTruthy()
  fireEvent.click(screen.getByRole('checkbox', { name: /llm.session_fork/ }))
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
  fireEvent.click(await screen.findByRole('checkbox', { name: /conversation.cards/ }))
  fireEvent.click(screen.getByRole('checkbox', { name: /llm.session_fork/ }))
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await waitFor(() => expect(installs()).toHaveLength(1))
  expect(installs()[0][1]).toMatchObject({ capability_consent: { approved: [] } })
})

it('refuses to submit a capability review for a different custom pin and explains the mismatch', async () => {
  open(false)
  await screen.findByRole('checkbox', { name: /conversation.cards/ })
  const pin = screen.getByRole('textbox', { name: /pin/i })
  const requested = 'c'.repeat(40)
  fireEvent.change(pin, { target: { value: requested } })
  await waitFor(() => expect(screen.getByRole('alert').textContent).toContain(requested))
  expect(screen.getByRole('alert').textContent).toMatch(/review|inspect/i)
  expect((screen.queryByRole('button', { name: /^Install$/ }) as HTMLButtonElement | null)?.disabled ?? true).toBe(true)
})

it('re-inspects a custom pin and resets ticks and unticks to the new revisions defaults', async () => {
  const requested = 'c'.repeat(40)

  const revised = {
    ...capabilities,
    hash: 'd'.repeat(64),
    declared: ['conversation.cards', 'llm.side_question', 'skills.catalog'],
    supported: ['conversation.cards', 'llm.side_question'],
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
  fireEvent.click(await screen.findByRole('checkbox', { name: /conversation.cards/ }))
  fireEvent.change(screen.getByRole('textbox', { name: /pin/i }), { target: { value: requested } })
  await waitFor(() =>
    expect(requestGateway).toHaveBeenCalledWith(
      'plugins.manage',
      expect.objectContaining({ action: 'inspect', ref: requested }),
      expect.any(Number)
    )
  )
  expect(screen.queryByRole('checkbox', { name: /conversation.cards/ })).toBeNull()
  await act(async () => resolve({ ok: true, agent: true, desktop: false, sha: requested, capabilities: revised }))
  expect(((await screen.findByRole('checkbox', { name: /conversation.cards/ })) as HTMLInputElement).checked).toBe(true)
  expect((screen.getByRole('checkbox', { name: /llm.side_question/ }) as HTMLInputElement).checked).toBe(true)
  expect(screen.queryByRole('checkbox', { name: /llm.session_fork/ })).toBeNull()
  expect((screen.getByRole('button', { name: /^Install$/ }) as HTMLButtonElement).disabled).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await waitFor(() => expect(installs()).toHaveLength(1))
  expect(installs()[0][1]).toMatchObject({
    ref: requested,
    capability_consent: { sha: requested, hash: revised.hash, approved: revised.supported }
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
  fireEvent.click(await screen.findByRole('checkbox', { name: /conversation.cards/ }))
  const pin = screen.getByRole('textbox', { name: /pin/i })
  fireEvent.change(pin, { target: { value: requested } })
  fireEvent.change(pin, { target: { value: 'bad' } })
  await act(async () => resolve({ ok: true, agent: true, desktop: false, sha: requested, capabilities }))
  expect(screen.queryByRole('checkbox', { name: /conversation.cards/ })).toBeNull()
  expect((screen.getByRole('button', { name: /^Install$/ }) as HTMLButtonElement).disabled).toBe(true)
  fireEvent.change(pin, { target: { value: '' } })
  expect(((await screen.findByRole('checkbox', { name: /conversation.cards/ })) as HTMLInputElement).checked).toBe(true)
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
  await screen.findByRole('checkbox', { name: /conversation.cards/ })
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
  await screen.findByRole('checkbox', { name: /conversation.cards/ })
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

it.each([
  ['browser', true, false],
  ['browser', false, false],
  ['browser', true, true],
  ['browser', false, true],
  ['electron', true, false],
  ['electron', false, false],
  ['electron', true, true],
  ['electron', false, true]
] as const)('defaults to all supported declarations on %s, catalog=%s, force=%s', async (host, catalog, force) => {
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
  const cards = (await screen.findByRole('checkbox', { name: /conversation.cards/ })) as HTMLInputElement
  expect(cards.checked).toBe(true)
  expect(screen.getAllByRole('checkbox').every(box => (box as HTMLInputElement).checked)).toBe(true)
  expect(screen.queryByRole('checkbox', { name: /skills.catalog/ })).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await waitFor(() => expect(installs()).toHaveLength(1))
  expect(installs()[0][1]).toMatchObject({
    force,
    capability_consent: { sha: SHA, hash: HASH, approved: capabilities.supported }
  })
})

it('does not re-tick a user choice when an older inspection arrives after the new review', async () => {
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
  await screen.findByRole('checkbox', { name: /conversation.cards/ })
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
  const cards = (await screen.findByRole('checkbox', { name: /conversation.cards/ })) as HTMLInputElement
  expect(cards.checked).toBe(true)
  fireEvent.click(cards)
  await act(async () => resolve({ ok: true, agent: true, desktop: false, sha: older, capabilities }))
  expect((screen.getByRole('checkbox', { name: /conversation.cards/ }) as HTMLInputElement).checked).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: /^Install$/ }))
  await waitFor(() => expect(installs()).toHaveLength(1))
  expect(installs()[0][1]).toMatchObject({
    ref: newer,
    capability_consent: { sha: newer, hash: 'e'.repeat(64), approved: ['llm.session_fork'] }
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
  await screen.findByRole('checkbox', { name: /conversation.cards/ })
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

it('starts a new dialog with defaults rather than the previous dialogs unticks', async () => {
  open()
  fireEvent.click(await screen.findByRole('checkbox', { name: /conversation.cards/ }))
  act(() => closePluginInstallRequest())
  act(() => openPluginInstallRequest({ repo: 'example/demo', catalogName: 'demo', sha: SHA, profile: 'research' }))
  expect(((await screen.findByRole('checkbox', { name: /conversation.cards/ })) as HTMLInputElement).checked).toBe(true)
})
