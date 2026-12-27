import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopGoogleAccountStatus } from '@/global'
import {
  $googleAccount,
  $googleSignInError,
  $googleSignInPhase,
  applyGoogleAccountStatus,
  EMPTY_GOOGLE_ACCOUNT_STATUS
} from '@/store/google-account'

import { GoogleAccountGate } from './google-account-gate'

const ACCOUNT = {
  sub: '12345',
  email: 'person@example.com',
  name: 'A Person',
  picture: 'https://example.com/a.png'
}

function status(overrides: Partial<DesktopGoogleAccountStatus> = {}): DesktopGoogleAccountStatus {
  return { ...EMPTY_GOOGLE_ACCOUNT_STATUS, ...overrides }
}

/** The fake main-process bridge the gate talks to. */
function createMocks() {
  return {
    status: vi.fn(async () => status({ clientIdConfigured: true })),
    signIn: vi.fn(async () => ({ started: true })),
    reopen: vi.fn(async () => ({ opened: true })),
    cancel: vi.fn(async () => ({ cancelled: true })),
    signOut: vi.fn(async () => status()),
    localMode: vi.fn(async () => status({ localMode: true })),
    clientIdInstruction: vi.fn(async () => 'OPENVERSE_GOOGLE_CLIENT_ID=<your OAuth Desktop Client ID>'),
    onChanged: vi.fn((callback: (status: DesktopGoogleAccountStatus) => void) => {
      listeners.push(callback)

      return () => {
        listeners = listeners.filter(entry => entry !== callback)
      }
    })
  }
}

let listeners: Array<(status: DesktopGoogleAccountStatus) => void> = []
let mocks: ReturnType<typeof createMocks>
let bridge: NonNullable<NonNullable<Window['hermesDesktop']>['googleAccount']>

beforeEach(() => {
  listeners = []

  mocks = createMocks()

  bridge = {
    snapshot: null,
    status: mocks.status,
    signIn: mocks.signIn,
    reopen: mocks.reopen,
    cancel: mocks.cancel,
    signOut: mocks.signOut,
    localMode: mocks.localMode,
    clientIdInstruction: mocks.clientIdInstruction,
    onChanged: mocks.onChanged
  }

  ;(window as any).hermesDesktop = { googleAccount: bridge }

  $googleAccount.set(EMPTY_GOOGLE_ACCOUNT_STATUS)
  $googleSignInPhase.set('idle')
  $googleSignInError.set(null)
})

afterEach(() => {
  cleanup()
  ;(window as any).hermesDesktop = undefined
  $googleAccount.set(EMPTY_GOOGLE_ACCOUNT_STATUS)
  $googleSignInPhase.set('idle')
  $googleSignInError.set(null)
})

describe('GoogleAccountGate', () => {
  const card = () => within(screen.getByTestId('google-sign-in-card'))

  async function goToSignIn() {
    const getStarted = screen.getByRole('button', { name: 'Get Started' })
    getStarted.click()
    await waitFor(() => expect(screen.getByTestId('google-sign-in-card')).toBeTruthy())
  }

  it('holds a signed-out install at the welcome gate and transitions to sign-in', async () => {
    render(<GoogleAccountGate />)

    expect(screen.getByTestId('google-account-gate')).toBeTruthy()
    expect(screen.getByTestId('openverse-welcome-screen')).toBeTruthy()

    await goToSignIn()

    expect(card().getByRole('button', { name: /Sign in with Google/ })).toBeTruthy()
    await waitFor(() => expect(bridge.status).toHaveBeenCalled())
  })

  it('starts the browser sign-in when the person asks for it', async () => {
    render(<GoogleAccountGate />)
    await goToSignIn()

    const button = card().getByRole('button', { name: /Sign in with Google/ }) as HTMLButtonElement

    // The card is disabled until main says the install is configured.
    await waitFor(() => expect(button.disabled).toBe(false))

    button.click()

    await waitFor(() => expect(bridge.signIn).toHaveBeenCalledTimes(1))
  })

  it('waits for the browser and offers a way to re-open it', async () => {
    render(<GoogleAccountGate />)
    await goToSignIn()

    const button = card().getByRole('button', { name: /Sign in with Google/ }) as HTMLButtonElement

    await waitFor(() => expect(button.disabled).toBe(false))

    button.click()

    await waitFor(() => expect(screen.getByRole('status').textContent).toContain('Waiting for Google Sign-In'))

    const reopen = card().getByRole('button', { name: 'Re-open browser' })

    expect(reopen).toBeTruthy()

    reopen.click()

    await waitFor(() => expect(bridge.reopen).toHaveBeenCalledTimes(1))
  })

  it('says exactly which key to set when the client id is missing', async () => {
    mocks.status.mockResolvedValue(status({ clientIdConfigured: false }))

    render(<GoogleAccountGate />)
    await goToSignIn()

    await waitFor(() => expect(screen.getByTestId('google-sign-in-config')).toBeTruthy())
    expect(screen.getByText('OPENVERSE_GOOGLE_CLIENT_ID=<your OAuth Desktop Client ID>')).toBeTruthy()

    // No client id means no sign-in: the button must not offer a dead end.
    expect((card().getByRole('button', { name: /Sign in with Google/ }) as HTMLButtonElement).disabled).toBe(true)
  })

  it('shows the failure main reported', async () => {
    mocks.status.mockResolvedValue(status({ lastError: 'Google token endpoint refused the request (400)' }))

    render(<GoogleAccountGate />)
    await goToSignIn()

    await waitFor(() =>
      expect(screen.getByRole('alert').textContent).toContain('Google token endpoint refused the request')
    )
  })

  it('disappears once an account exists', async () => {
    render(<GoogleAccountGate />)

    act(() => {
      applyGoogleAccountStatus(status({ signedIn: true, account: ACCOUNT }))
    })

    await waitFor(() => expect(screen.queryByTestId('google-account-gate')).toBeNull())
  })

  it('disappears when main broadcasts that the sign-in completed', async () => {
    render(<GoogleAccountGate />)

    await waitFor(() => expect(listeners.length).toBe(1))

    act(() => {
      listeners[0](status({ signedIn: true, account: ACCOUNT }))
    })

    await waitFor(() => expect(screen.queryByTestId('google-account-gate')).toBeNull())
  })

  it('returns to the gate after a sign-out', async () => {
    applyGoogleAccountStatus(status({ signedIn: true, account: ACCOUNT }))

    render(<GoogleAccountGate />)

    expect(screen.queryByTestId('google-account-gate')).toBeNull()

    act(() => {
      applyGoogleAccountStatus(status())
    })

    await waitFor(() => expect(screen.getByTestId('google-account-gate')).toBeTruthy())
  })
})
