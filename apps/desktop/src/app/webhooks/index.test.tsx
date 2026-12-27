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
  getCronJobs: vi.fn(),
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
  getCronJobs: (profile?: string) => mocks.getCronJobs(profile)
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
  mocks.getWebhooks.mockImplementation(() => Promise.resolve({ cron_job_routes: true, enabled: true, subscriptions: [] }))
  mocks.enableWebhooks.mockResolvedValue({ restart_started: true })
  mocks.deleteWebhook.mockResolvedValue({ ok: true })
  mocks.setWebhookEnabled.mockResolvedValue({ enabled: true, name: 'hook', ok: true })
  mocks.runGatewayRestart.mockResolvedValue(true)
  mocks.getCronJobs.mockResolvedValue([
    { enabled: true, id: 'job-triage', name: 'Triage', schedule_display: 'every 1d' },
    { enabled: true, id: 'job-other', name: 'Weekly digest' }
  ])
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

// The base catalog names the classic noun; the redesign overlay says routine. Either shell passes.
const ROUTINE_OPTION = /run an existing (routine|scheduled job)/i
const ROUTINE_FIELD = /^(routine|scheduled job)$/i
const RUNS_ROUTINE = /^runs (routine|scheduled job)$/i

describe('WebhooksView existing routine destination', () => {
  it('runs the chosen routine by id and hides the fields a routine ignores', async () => {
    mocks.createWebhook.mockResolvedValue({
      cron_job: 'job-triage',
      name: 'push-hook',
      secret: 's',
      url: 'https://alpha.example/hook'
    })
    renderView()

    fireEvent.click(await screen.findByRole('button', { name: /new subscription/i }))
    fireEvent.change(screen.getByLabelText(/^name$/i), { target: { value: 'push-hook' } })
    expect(screen.getByRole('combobox', { name: /^deliver to$/i })).toBeTruthy()

    fireEvent.click(screen.getByRole('combobox', { name: /when an event arrives/i }))
    fireEvent.click(screen.getByRole('option', { name: ROUTINE_OPTION }))
    // The routine owns delivery and skills; direct delivery cannot also run it.
    expect(screen.queryByRole('combobox', { name: /^deliver to$/i })).toBeNull()
    expect(screen.queryByLabelText(/deliver payload only/i)).toBeNull()
    expect(screen.queryByLabelText(/^skills$/i)).toBeNull()

    // No routine picked yet: nothing is sent.
    fireEvent.click(screen.getByRole('button', { name: /^create$/i }))
    expect(mocks.createWebhook).not.toHaveBeenCalled()
    expect(mocks.notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'error' }))

    expect(mocks.getCronJobs).toHaveBeenCalledWith('alpha')
    const picker = screen.getByRole('combobox', { name: ROUTINE_FIELD }) as HTMLButtonElement
    await waitFor(() => expect(picker.disabled).toBe(false))
    fireEvent.click(picker)
    fireEvent.click(await screen.findByRole('option', { name: 'Triage' }))
    fireEvent.click(screen.getByRole('button', { name: /^create$/i }))

    await waitFor(() => expect(mocks.createWebhook).toHaveBeenCalledTimes(1))
    const [body, profile] = mocks.createWebhook.mock.calls[0]
    expect(profile).toBe('alpha')
    expect(body).toMatchObject({ cron_job: 'job-triage', name: 'push-hook' })
    expect(body).not.toHaveProperty('deliver')
    expect(body).not.toHaveProperty('deliver_only')
    expect(body).not.toHaveProperty('skills')
  })

  it('names the routine a route runs instead of a delivery target', async () => {
    mocks.getWebhooks.mockResolvedValue({
      cron_job_routes: true,
      enabled: true,
      subscriptions: [
        {
          created_at: null,
          cron_job: 'job-triage',
          deliver: 'log',
          deliver_only: false,
          description: '',
          enabled: true,
          events: ['push'],
          name: 'push-hook',
          prompt: '',
          secret_set: true,
          signature: 'generic',
          skills: [],
          url: 'http://127.0.0.1:8644/webhooks/push-hook'
        }
      ]
    })
    renderView()

    expect(await screen.findByText(RUNS_ROUTINE)).toBeTruthy()
    expect(await screen.findByText('Triage')).toBeTruthy()
    expect(screen.queryByText('Deliver to')).toBeNull()
  })

  it('does not offer a routine on a backend that never confirmed routine routes', async () => {
    // An older backend answers the list without the capability and would save a plain agent route.
    mocks.getWebhooks.mockResolvedValue({ enabled: true, subscriptions: [] })
    renderView()

    fireEvent.click(await screen.findByRole('button', { name: /new subscription/i }))
    fireEvent.click(screen.getByRole('combobox', { name: /when an event arrives/i }))
    const option = await screen.findByRole('option', { name: ROUTINE_OPTION })
    expect(option.getAttribute('aria-disabled')).toBe('true')
    expect(screen.getByText(/update hermes/i)).toBeTruthy()
  })

  it('turns off a route the backend saved without the routine binding', async () => {
    mocks.createWebhook.mockResolvedValue({
      cron_job: null,
      name: 'push-hook',
      secret: 'unbound-secret',
      url: 'https://alpha.example/hook'
    })
    renderView()

    fireEvent.click(await screen.findByRole('button', { name: /new subscription/i }))
    fireEvent.change(screen.getByLabelText(/^name$/i), { target: { value: 'push-hook' } })
    fireEvent.click(screen.getByRole('combobox', { name: /when an event arrives/i }))
    fireEvent.click(screen.getByRole('option', { name: ROUTINE_OPTION }))
    const picker = screen.getByRole('combobox', { name: ROUTINE_FIELD }) as HTMLButtonElement
    await waitFor(() => expect(picker.disabled).toBe(false))
    fireEvent.click(picker)
    fireEvent.click(await screen.findByRole('option', { name: 'Triage' }))
    fireEvent.click(screen.getByRole('button', { name: /^create$/i }))

    await waitFor(() => expect(mocks.setWebhookEnabled).toHaveBeenCalledWith('push-hook', false, 'alpha'))
    expect(screen.queryByText('unbound-secret')).toBeNull()
    expect(mocks.notify).not.toHaveBeenCalledWith(expect.objectContaining({ kind: 'success' }))
    expect(mocks.notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'error' }))
  })

  it('tells a failed routine read apart from none, and retries it', async () => {
    mocks.getCronJobs.mockRejectedValueOnce(new Error('boom'))
    renderView()

    fireEvent.click(await screen.findByRole('button', { name: /new subscription/i }))
    fireEvent.click(screen.getByRole('combobox', { name: /when an event arrives/i }))
    fireEvent.click(screen.getByRole('option', { name: ROUTINE_OPTION }))

    expect(await screen.findByText(/couldn.t load/i)).toBeTruthy()
    expect(screen.queryByText(/no (routines|scheduled jobs) yet/i)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /^retry$/i }))

    const picker = screen.getByRole('combobox', { name: ROUTINE_FIELD }) as HTMLButtonElement
    await waitFor(() => expect(picker.disabled).toBe(false))
    expect(screen.queryByText(/couldn.t load/i)).toBeNull()
  })

  it('does not call a routine missing when its read failed', async () => {
    mocks.getCronJobs.mockRejectedValue(new Error('boom'))
    mocks.getWebhooks.mockResolvedValue({
      cron_job_routes: true,
      enabled: true,
      subscriptions: [
        {
          created_at: null,
          cron_job: 'job-triage',
          deliver: 'log',
          deliver_only: false,
          description: '',
          enabled: true,
          events: [],
          name: 'push-hook',
          prompt: '',
          secret_set: true,
          signature: 'generic',
          skills: [],
          url: 'http://127.0.0.1:8644/webhooks/push-hook'
        }
      ]
    })
    renderView()

    expect(await screen.findByText(/couldn.t load/i)).toBeTruthy()
    expect(screen.queryByText(/missing/i)).toBeNull()
  })
})
