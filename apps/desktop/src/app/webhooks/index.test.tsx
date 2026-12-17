import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const mocks = vi.hoisted(() => ({
  getWebhooks: vi.fn(),
  enableWebhooks: vi.fn(),
  createWebhook: vi.fn(),
  deleteWebhook: vi.fn(),
  setWebhookEnabled: vi.fn(),
  rotateWebhookSecret: vi.fn(),
  runGatewayRestart: vi.fn(),
  notify: vi.fn(),
  notifyError: vi.fn()
}))

vi.mock('@/hermes', () => ({
  getWebhooks: (profile?: string) => mocks.getWebhooks(profile),
  enableWebhooks: (profile?: string) => mocks.enableWebhooks(profile),
  createWebhook: (body: unknown, profile?: string) => mocks.createWebhook(body, profile),
  deleteWebhook: (name: string, profile?: string) => mocks.deleteWebhook(name, profile),
  setWebhookEnabled: (name: string, enabled: boolean, profile?: string) =>
    mocks.setWebhookEnabled(name, enabled, profile),
  rotateWebhookSecret: (name: string, profile?: string) => mocks.rotateWebhookSecret(name, profile)
}))

vi.mock('@/store/profile', async () => {
  const { atom } = await import('nanostores')

  return {
    $activeGatewayProfile: atom('alpha'),
    $profileScope: atom('__all__'),
    // The page frame's band reads the shared layout store, which reads this flag.
    $showAllProfiles: atom(false),
    normalizeProfileKey: (value: string | null | undefined) => String(value ?? '').trim() || 'default'
  }
})

vi.mock('@/store/system-actions', () => ({
  runGatewayRestart: (profile?: string) => mocks.runGatewayRestart(profile)
}))

vi.mock('@/store/notifications', () => ({ notify: mocks.notify, notifyError: mocks.notifyError }))

import { $activeGatewayProfile } from '@/store/profile'

import { WebhooksView } from './index'

function deferred<T>() {
  let resolve!: (value: T) => void

  const promise = new Promise<T>(res => {
    resolve = res
  })

  return { promise, resolve }
}

function renderView({ strictMode = false }: { strictMode?: boolean } = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const view = (
    <QueryClientProvider client={client}>
      <WebhooksView onClose={() => undefined} />
    </QueryClientProvider>
  )

  return render(strictMode ? <StrictMode>{view}</StrictMode> : view)
}

beforeEach(() => {
  vi.stubGlobal(
    'ResizeObserver',
    class ResizeObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
  )
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()

  $activeGatewayProfile.set('alpha')
  mocks.getWebhooks.mockImplementation(() => Promise.resolve({ enabled: true, subscriptions: [] }))
  mocks.enableWebhooks.mockResolvedValue({ restart_started: true })
  mocks.deleteWebhook.mockResolvedValue({ ok: true })
  mocks.setWebhookEnabled.mockResolvedValue({ enabled: true, name: 'hook', ok: true })
  mocks.runGatewayRestart.mockResolvedValue(true)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

describe('WebhooksView profile ownership', () => {
  it('drops the create draft when the backend profile changes under All profiles', async () => {
    renderView()

    fireEvent.click(await screen.findByRole('button', { name: /new subscription/i }))
    fireEvent.change(screen.getByLabelText(/^name$/i), { target: { value: 'alpha-hook' } })
    expect(screen.getByDisplayValue('alpha-hook')).toBeTruthy()

    act(() => $activeGatewayProfile.set('beta'))

    await waitFor(() => expect(mocks.getWebhooks).toHaveBeenCalledWith('beta'))
    expect(screen.queryByDisplayValue('alpha-hook')).toBeNull()
  })

  it('ignores a create completion owned by the previous profile', async () => {
    const create = deferred<{ secret: string; url: string }>()
    mocks.createWebhook.mockReturnValue(create.promise)
    renderView()

    fireEvent.click(await screen.findByRole('button', { name: /new subscription/i }))
    fireEvent.change(screen.getByLabelText(/^name$/i), { target: { value: 'alpha-hook' } })
    fireEvent.click(screen.getByRole('button', { name: /^create$/i }))

    await waitFor(() =>
      expect(mocks.createWebhook).toHaveBeenCalledWith(expect.objectContaining({ name: 'alpha-hook' }), 'alpha')
    )

    act(() => $activeGatewayProfile.set('beta'))
    await act(async () => create.resolve({ secret: 'alpha-secret', url: 'https://alpha.example/hook' }))

    await waitFor(() => expect(mocks.getWebhooks).toHaveBeenCalledWith('beta'))
    expect(screen.queryByText('alpha-secret')).toBeNull()
    expect(mocks.notify).not.toHaveBeenCalled()
  })

  it('accepts a create completion after the StrictMode effect rehearsal', async () => {
    const create = deferred<{ secret: string; url: string }>()
    mocks.createWebhook.mockReturnValue(create.promise)
    renderView({ strictMode: true })

    fireEvent.click(await screen.findByRole('button', { name: /new subscription/i }))
    fireEvent.change(screen.getByLabelText(/^name$/i), { target: { value: 'strict-hook' } })
    fireEvent.click(screen.getByRole('button', { name: /^create$/i }))

    await waitFor(() =>
      expect(mocks.createWebhook).toHaveBeenCalledWith(expect.objectContaining({ name: 'strict-hook' }), 'alpha')
    )
    await act(async () => create.resolve({ secret: 'strict-secret', url: 'https://alpha.example/strict' }))

    expect(await screen.findByText('strict-secret')).toBeTruthy()
    expect(mocks.notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'success' }))
  })
})

describe('WebhooksView signature pin', () => {
  it('pins a new route to generic unless another scheme is picked', async () => {
    mocks.createWebhook.mockResolvedValue({ secret: 's', url: 'https://alpha.example/hook' })
    renderView()

    fireEvent.click(await screen.findByRole('button', { name: /new subscription/i }))
    fireEvent.change(screen.getByLabelText(/^name$/i), { target: { value: 'plain-hook' } })
    fireEvent.click(screen.getByRole('button', { name: /^create$/i }))
    await waitFor(() =>
      expect(mocks.createWebhook).toHaveBeenCalledWith(
        expect.objectContaining({ name: 'plain-hook', signature: 'generic' }),
        'alpha'
      )
    )

    fireEvent.click(await screen.findByRole('button', { name: /^done$/i }))
    fireEvent.click(await screen.findByRole('button', { name: /new subscription/i }))
    fireEvent.change(screen.getByLabelText(/^name$/i), { target: { value: 'gh-hook' } })
    fireEvent.click(screen.getByRole('combobox', { name: /^signature$/i }))
    fireEvent.click(screen.getByRole('option', { name: 'GitHub' }))
    fireEvent.click(screen.getByRole('button', { name: /^create$/i }))
    await waitFor(() =>
      expect(mocks.createWebhook).toHaveBeenLastCalledWith(
        expect.objectContaining({ name: 'gh-hook', signature: 'github' }),
        'alpha'
      )
    )
  })
})
const ROUTE = {
  created_at: null,
  deliver: 'log',
  deliver_only: false,
  description: '',
  enabled: true,
  events: [],
  name: 'demo-push',
  prompt: '',
  secret_set: true,
  signature: 'generic' as const,
  skills: [],
  url: 'http://127.0.0.1:8644/webhooks/demo-push'
}

describe('WebhooksView rotate secret', () => {
  beforeEach(() => {
    mocks.getWebhooks.mockImplementation(() => Promise.resolve({ enabled: true, subscriptions: [ROUTE] }))
  })

  async function confirmRotate() {
    fireEvent.click(await screen.findByRole('button', { name: /^rotate secret$/i }))
    const dialog = await screen.findByRole('dialog')
    expect(dialog.textContent).toContain('demo-push')
    expect(dialog.textContent).toMatch(/old secret stops working immediately/i)
    fireEvent.click(within(dialog).getByRole('button', { name: /^rotate secret$/i }))
  }

  it('names the route, rotates on the owning profile and shows the new secret once', async () => {
    mocks.rotateWebhookSecret.mockResolvedValue({ ...ROUTE, secret: 'fresh-secret-1' })
    renderView()

    await confirmRotate()

    await waitFor(() => expect(mocks.rotateWebhookSecret).toHaveBeenCalledWith('demo-push', 'alpha'))
    expect(await screen.findByText('fresh-secret-1')).toBeTruthy()
    const listReads = mocks.getWebhooks.mock.calls.length

    fireEvent.click(screen.getByRole('button', { name: /^done$/i }))

    await waitFor(() => expect(screen.queryByText('fresh-secret-1')).toBeNull())
    // The secret lives only in the dialog: closing drops it and nothing re-reads it.
    expect(mocks.getWebhooks.mock.calls.length).toBe(listReads)
    expect(mocks.rotateWebhookSecret).toHaveBeenCalledTimes(1)
  })

  it('drops a shown secret when the backend profile changes', async () => {
    mocks.rotateWebhookSecret.mockResolvedValue({ ...ROUTE, secret: 'fresh-secret-2' })
    renderView()

    await confirmRotate()
    expect(await screen.findByText('fresh-secret-2')).toBeTruthy()

    act(() => $activeGatewayProfile.set('beta'))

    await waitFor(() => expect(mocks.getWebhooks).toHaveBeenCalledWith('beta'))
    expect(screen.queryByText('fresh-secret-2')).toBeNull()
  })

  it('ignores a rotate completion owned by the previous profile', async () => {
    const rotate = deferred<typeof ROUTE & { secret: string }>()
    mocks.rotateWebhookSecret.mockReturnValue(rotate.promise)
    renderView()

    await confirmRotate()
    await waitFor(() => expect(mocks.rotateWebhookSecret).toHaveBeenCalledWith('demo-push', 'alpha'))

    act(() => $activeGatewayProfile.set('beta'))
    await act(async () => rotate.resolve({ ...ROUTE, secret: 'late-secret' }))

    await waitFor(() => expect(mocks.getWebhooks).toHaveBeenCalledWith('beta'))
    expect(screen.queryByText('late-secret')).toBeNull()
  })
})
