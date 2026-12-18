import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const mocks = vi.hoisted(() => ({
  getWebhooks: vi.fn(),
  enableWebhooks: vi.fn(),
  createWebhook: vi.fn(),
  deleteWebhook: vi.fn(),
  setWebhookEnabled: vi.fn(),
  previewWebhookFilters: vi.fn(),
  runGatewayRestart: vi.fn(),
  notify: vi.fn(),
  notifyError: vi.fn()
}))

const { WebhookFiltersUnsupportedError } = vi.hoisted(() => ({
  WebhookFiltersUnsupportedError: class WebhookFiltersUnsupportedError extends Error {}
}))

vi.mock('@/hermes', () => ({
  WebhookFiltersUnsupportedError,
  previewWebhookFilters: (body: unknown, profile?: string) => mocks.previewWebhookFilters(body, profile),
  getWebhooks: (profile?: string) => mocks.getWebhooks(profile),
  enableWebhooks: (profile?: string) => mocks.enableWebhooks(profile),
  createWebhook: (body: unknown, profile?: string) => mocks.createWebhook(body, profile),
  deleteWebhook: (name: string, profile?: string) => mocks.deleteWebhook(name, profile),
  setWebhookEnabled: (name: string, enabled: boolean, profile?: string) =>
    mocks.setWebhookEnabled(name, enabled, profile)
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
  let reject!: (error: unknown) => void

  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, reject, resolve }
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

describe('WebhooksView filters', () => {
  async function openWithStarterFilters() {
    renderView()
    fireEvent.click(await screen.findByRole('button', { name: /new subscription/i }))
    fireEvent.change(screen.getByLabelText(/^name$/i), { target: { value: 'slack-hook' } })
    fireEvent.click(screen.getByRole('button', { name: /root slack messages/i }))
  }

  it.each([
    ['422: Preview stopped: a regex check took too long on this sample. Simplify the pattern.', /simpler pattern/i],
    ['429: Other previews are still running. Try again shortly.', /try again in a moment/i]
  ] as const)('explains how to retry a stopped preview: %s', async (message, expected) => {
    mocks.previewWebhookFilters.mockRejectedValueOnce(new Error(message))
    await openWithStarterFilters()
    fireEvent.click(screen.getByRole('button', { name: /test against sample/i }))
    await waitFor(() =>
      expect(mocks.notify).toHaveBeenCalledWith(
        expect.objectContaining({ kind: 'error', message: expect.stringMatching(expected) })
      )
    )
    expect(mocks.notifyError).not.toHaveBeenCalled()
  })

  it('previews on the view profile and drops a late failure once the profile switched', async () => {
    const preview = deferred<never>()
    mocks.previewWebhookFilters.mockReturnValue(preview.promise)
    await openWithStarterFilters()

    fireEvent.click(screen.getByRole('button', { name: /test against sample/i }))
    expect(mocks.previewWebhookFilters).toHaveBeenCalledWith(expect.anything(), 'alpha')

    act(() => $activeGatewayProfile.set('beta'))
    await act(async () => preview.reject(new Error('502: bad gateway')))

    expect(screen.queryByTestId('webhook-filter-editor')).toBeNull()
    expect(mocks.notifyError).not.toHaveBeenCalled()
  })

  it('reports an update instead of success when the backend cannot enforce filters', async () => {
    mocks.createWebhook.mockRejectedValue(new WebhookFiltersUnsupportedError())
    await openWithStarterFilters()

    fireEvent.click(screen.getByRole('button', { name: /^create$/i }))

    await waitFor(() =>
      expect(mocks.notify).toHaveBeenCalledWith(
        expect.objectContaining({ kind: 'error', message: expect.stringMatching(/update hermes/i) })
      )
    )
    expect(mocks.createWebhook).toHaveBeenCalledWith(
      expect.objectContaining({ filters: expect.arrayContaining([expect.anything()]) }),
      'alpha'
    )
    expect(mocks.notify).not.toHaveBeenCalledWith(expect.objectContaining({ kind: 'success' }))
    expect(mocks.notifyError).not.toHaveBeenCalled()
  })
})
