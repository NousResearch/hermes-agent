// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { CronJob, WebhookRoute } from '@/hermes'

const getWebhooks = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', () => ({ getWebhooks: (scope: unknown) => getWebhooks(scope) }))

import { WEBHOOKS_QUERY_ROOT } from '../webhooks/webhook-queries'

import type { RoutineSource } from './routine-source'
import { RoutineWebhooks } from './routine-webhooks'

function route(name: string, cronJob: null | string, extra: Partial<WebhookRoute> = {}): WebhookRoute {
  return {
    created_at: null,
    cron_job: cronJob,
    deliver: 'log',
    deliver_only: false,
    description: '',
    enabled: true,
    events: [],
    name,
    prompt: '',
    secret_set: true,
    signature: 'generic',
    skills: [],
    url: `http://127.0.0.1:8644/webhooks/${name}`,
    ...extra
  }
}

const source = {
  connectionId: null,
  scopeFor: (job: CronJob) => ({ connectionId: null, profile: job.profile ?? null })
} as unknown as RoutineSource

function renderFor(job: CronJob, client = new QueryClient({ defaultOptions: { queries: { retry: false } } })) {
  return render(
    <QueryClientProvider client={client}>
      <RoutineWebhooks job={job} source={source} />
    </QueryClientProvider>
  )
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('RoutineWebhooks', () => {
  it("lists only the routes that run this routine, from the routine's own agent", async () => {
    getWebhooks.mockResolvedValue({
      enabled: true,
      subscriptions: [
        route('github-push', 'job-1', { events: ['push'] }),
        route('sentry-alert', 'job-1', { enabled: false }),
        route('other-routine', 'job-2'),
        route('agent-run', null)
      ]
    })
    renderFor({ enabled: true, id: 'job-1', name: 'Triage', profile: 'ops' })

    expect(await screen.findByText('github-push')).toBeTruthy()
    expect(screen.getByText('sentry-alert')).toBeTruthy()
    expect(screen.getByText('push')).toBeTruthy()
    expect(screen.getByText('Off')).toBeTruthy()
    expect(screen.queryByText('other-routine')).toBeNull()
    expect(screen.queryByText('agent-run')).toBeNull()
    expect(screen.queryByText(/suppressed/i)).toBeNull()
    expect(getWebhooks).toHaveBeenCalledWith({ connectionId: null, profile: 'ops' })
  })

  it('says events are suppressed while the routine is paused, and renders nothing with no routes', async () => {
    getWebhooks.mockResolvedValue({ enabled: true, subscriptions: [route('github-push', 'job-1')] })
    const view = renderFor({ enabled: false, id: 'job-1', name: 'Triage', profile: 'ops', state: 'paused' })

    expect(await screen.findByText(/suppressed, not run/i)).toBeTruthy()
    view.unmount()

    getWebhooks.mockResolvedValue({ enabled: true, subscriptions: [route('agent-run', null)] })
    const { container } = renderFor({ enabled: true, id: 'job-9', name: 'Solo', profile: 'ops' })

    await waitFor(() => expect(getWebhooks).toHaveBeenCalledTimes(2))
    expect(container.textContent).toBe('')
  })

  it('re-reads after a webhook write anywhere invalidates the webhook lists', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 60_000 } } })
    getWebhooks.mockResolvedValue({ enabled: true, subscriptions: [] })
    const { container } = renderFor({ enabled: true, id: 'job-1', name: 'Triage', profile: 'ops' }, client)
    await waitFor(() => expect(getWebhooks).toHaveBeenCalledTimes(1))
    expect(container.textContent).toBe('')

    // The Webhooks page invalidates its own lists after a create; this view must follow.
    getWebhooks.mockResolvedValue({ enabled: true, subscriptions: [route('github-push', 'job-1')] })
    await client.invalidateQueries({ queryKey: WEBHOOKS_QUERY_ROOT })

    expect(await screen.findByText('github-push')).toBeTruthy()
  })

  it('says the read failed, with Retry, instead of showing nothing', async () => {
    getWebhooks.mockRejectedValueOnce(new Error('boom'))
    renderFor({ enabled: true, id: 'job-1', name: 'Triage', profile: 'ops' })

    expect(await screen.findByText(/couldn.t load/i)).toBeTruthy()
    getWebhooks.mockResolvedValue({ enabled: true, subscriptions: [route('github-push', 'job-1')] })
    fireEvent.click(screen.getByRole('button', { name: /^retry$/i }))
    expect(await screen.findByText('github-push')).toBeTruthy()
  })
})
