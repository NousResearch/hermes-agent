// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { CliLoginAccounts } from '@/app/settings/cli-login-accounts'
import {
  $desktopOnboarding,
  cancelOnboardingFlow,
  closeManualOnboarding,
  type OnboardingContext,
  retryFailedSignIn,
  startManualOnboarding,
  startManualProviderOAuth,
  startProviderOAuth
} from '@/store/onboarding'
import { makeOAuthProvider } from '@/test/oauth-provider'
import type { CliLoginAccount } from '@/types/hermes'

vi.mock('@/store/confirm', () => ({ confirm: async () => true }))

const ctx: OnboardingContext = { requestGateway: async () => undefined as never }
const claude = {
  ...makeOAuthProvider('claude-cli', 'Claude'),
  cli_login: { accounts: true },
  flow: 'external' as const
}

interface Deferred<T> {
  promise: Promise<T>
  resolve: (value: T) => void
}

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(r => (resolve = r))

  return { promise, resolve }
}

/** The backend as the store sees it: CLI sessions it started, the ones the app cancelled, polls held open until a
 *  step answers them, and account-list reads answered in whatever order a step picks. */
function fakeBackend() {
  const started: { account: string; id: string }[] = []
  const cancelled = new Set<string>()
  const polls = new Map<string, Deferred<unknown>>()
  const reads: Deferred<{ accounts: CliLoginAccount[]; provider: string }>[] = []

  const api = async ({ body, method, path }: { body?: { account?: string }; method?: string; path: string }) => {
    if (path.endsWith('/claude-cli/start')) {
      const id = `s${started.length + 1}`
      started.push({ account: body?.account ?? 'primary', id })

      return {
        account: body?.account ?? 'primary',
        expires_in: 900,
        flow: 'cli_login',
        poll_interval: 1,
        session_id: id
      }
    }

    const poll = path.match(/\/poll\/([^/?]+)/)

    if (poll) {
      const hold = deferred<unknown>()
      polls.set(poll[1], hold)

      return hold.promise
    }

    const session = path.match(/\/oauth\/sessions\/([^/?]+)/)

    if (session && method === 'DELETE') {
      cancelled.add(session[1])

      return { ok: true }
    }

    if (path.endsWith('/claude-cli/accounts')) {
      const read = deferred<{ accounts: CliLoginAccount[]; provider: string }>()
      reads.push(read)

      return read.promise
    }

    return path.includes('/api/providers/oauth') ? { providers: [] } : { ok: true }
  }

  return { api, cancelled, polls, reads, started }
}

let backend: ReturnType<typeof fakeBackend>

beforeEach(() => {
  backend = fakeBackend()
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api: backend.api } })
})

afterEach(() => {
  cleanup()
  closeManualOnboarding()
  cancelOnboardingFlow()
})

const flowStatus = () => $desktopOnboarding.get().flow.status

// What a user does in the setup overlay, each as the store calls it. `pick` is the account the user chose for the
// attempt the step begins (undefined: the step continues the current attempt or begins none).
type Step = 'add_provider' | 'close' | 'poll_error' | 'retry' | `settings:${string}`

const STEPS: Record<string, (arg: string) => Promise<null | string | undefined>> = {
  // Settings → "Add another account" / "Sign in again": the overlay then auto-starts that provider.
  settings: async account => {
    startManualProviderOAuth('claude-cli', undefined, account)
    await startProviderOAuth(claude, ctx)

    return account
  },
  // The model picker's "Add provider", then the user picks the CLI provider: this profile's own login.
  add_provider: async () => {
    startManualOnboarding(null)
    await startProviderOAuth(claude, ctx)

    return null
  },
  poll_error: async () => {
    const live = backend.started.at(-1)!.id
    await waitFor(() => expect(backend.polls.has(live)).toBe(true))
    backend.polls.get(live)!.resolve({ error_message: 'network blip', status: 'error' })
    await waitFor(() => expect(flowStatus()).toBe('error'))

    return undefined
  },
  retry: async () => {
    await retryFailedSignIn(claude, ctx)

    return undefined
  },
  close: async () => {
    closeManualOnboarding()

    return null
  }
}

async function drive(steps: Step[]) {
  // The account the current attempt is for, and which /start each attempt's CLI came from.
  let picked: null | string = null
  const expected: (null | string)[] = []

  for (const step of steps) {
    const [name, arg = ''] = step.split(':')
    const before = backend.started.length
    const next = await STEPS[name](arg)

    if (next !== undefined) {
      picked = next
    }

    for (let i = before; i < backend.started.length; i++) {
      expected.push(picked)
    }
  }

  return expected
}

describe('one CLI sign-in attempt', () => {
  it('keeps the newer CLI running when a missing provider retry finishes refreshing', async () => {
    const missing = { ...claude, id: 'other-cli', cli_missing: 'Install the other CLI' }
    await startProviderOAuth(missing, ctx)
    const refresh = deferred<void>()
    const api = vi.fn(backend.api).mockImplementationOnce(async () => {
      await refresh.promise

      return { providers: [] }
    })
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })
    const retry = retryFailedSignIn(missing, ctx)
    await STEPS.settings('new')
    const [session] = backend.started
    refresh.resolve()
    await retry

    expect(backend.cancelled.has(session.id)).toBe(false)
    expect($desktopOnboarding.get().flow).toMatchObject({ provider: claude, status: 'cli_login' })
  })

  it.each<[string, Step[]]>([
    ['a failed poll, then close', ['settings:new', 'poll_error', 'close']],
    ['a failed poll, then try again', ['settings:acc001', 'poll_error', 'retry']],
    ['try again twice, then close', ['settings:acc001', 'poll_error', 'retry', 'poll_error', 'retry', 'close']],
    ['close before the overlay starts it, then add a provider', ['close', 'add_provider']],
    ['a Settings account closed, then add a provider', ['settings:new', 'close', 'add_provider']],
    ['a failed Settings account, then add a provider', ['settings:acc001', 'poll_error', 'add_provider', 'close']],
    ['a Settings account replaced by another', ['settings:acc001', 'settings:new', 'close']]
  ])('%s: no CLI is left running and each one signs in the account picked for it', async (_name, steps) => {
    // "close before the overlay starts it": the Settings click records the account, then setup is dismissed.
    if (steps[0] === 'close') {
      startManualProviderOAuth('claude-cli', undefined, 'acc001')
    }

    const expected = await drive(steps)
    const live = flowStatus() === 'cli_login' ? backend.started.at(-1)?.id : undefined

    for (const session of backend.started) {
      if (session.id !== live) {
        expect(backend.cancelled.has(session.id), `${session.id} left running`).toBe(true)
      }
    }

    // `null` is a sign-in the user did not aim at a pool account: the CLI card waits, nothing starts for it.
    expect(backend.started.map(s => s.account)).toEqual(expected.filter((a): a is string => a !== null))
  })
})

const row = (id: string, label: string): CliLoginAccount => ({
  can_sign_in: true,
  id,
  label,
  reset_at: null,
  state: 'ready'
})

describe('the account list', () => {
  it('always shows the newest reply, whatever order the reads finish in', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <CliLoginAccounts provider={claude} />
      </QueryClientProvider>
    )

    await waitFor(() => expect(backend.reads.length).toBe(1))
    // The first read answers with two accounts; the user removes one, which reads again.
    await act(async () =>
      backend.reads[0].resolve({ accounts: [row('a', 'Work'), row('b', 'Home')], provider: 'claude-cli' })
    )
    await screen.findByText('Home')
    // A sign-in overlay opened and closed (a re-read), and while that read is out the user removes Home (another).
    act(() => $desktopOnboarding.set({ ...$desktopOnboarding.get(), manual: true }))
    act(() => $desktopOnboarding.set({ ...$desktopOnboarding.get(), manual: false }))
    await waitFor(() => expect(backend.reads.length).toBe(2))
    fireEvent.click(screen.getByRole('button', { name: 'Remove Home' }))
    await waitFor(() => expect(backend.reads.length).toBe(3))

    // The newest read (after the remove) lands first; the older one lands after it, still holding Home.
    await act(async () => backend.reads[2].resolve({ accounts: [row('a', 'Work')], provider: 'claude-cli' }))
    await act(async () =>
      backend.reads[1].resolve({ accounts: [row('a', 'Work'), row('b', 'Home')], provider: 'claude-cli' })
    )

    await waitFor(() => expect(screen.getByText('Work')).toBeTruthy())
    expect(screen.queryByText('Home')).toBeNull()
  })
})
