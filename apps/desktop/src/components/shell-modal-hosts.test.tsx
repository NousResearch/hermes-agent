// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $firstRunRemoteSetupOpen, FirstRunRemoteSetupHost } from './shell-modal-hosts'

const { reloadWithoutLaunchRoute } = vi.hoisted(() => ({ reloadWithoutLaunchRoute: vi.fn() }))

vi.mock('@/store/windows', async importOriginal => ({
  ...(await importOriginal<object>()),
  reloadWithoutLaunchRoute
}))

const url = 'https://gateway-b.example'
const secondWindow = '/?peer=1&profile=default&connectionId=gateway-a'
const agent = { id: 'atlas', name: 'Atlas', dashboardUrl: url, status: 'running', dashboardGatewayState: 'active' }

function openSetup(path: string) {
  window.history.replaceState(null, '', path)
  const applyConnectionConfig = vi.fn().mockResolvedValue({ mode: 'remote' })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      remoteOnlyBackend: true,
      applyConnectionConfig,
      probeConnectionConfig: vi
        .fn()
        .mockResolvedValue({ authMode: 'token', baseUrl: url, error: null, providers: [], reachable: true }),
      testConnectionConfig: vi.fn().mockResolvedValue({ baseUrl: url, ok: true }),
      cloud: {
        status: vi.fn().mockResolvedValue({ signedIn: true }),
        discover: vi.fn().mockResolvedValue({ agents: [agent], org: { id: 'org', name: 'Lab' } }),
        agentSignIn: vi.fn().mockResolvedValue({ connected: true, baseUrl: url })
      }
    }
  })
  $firstRunRemoteSetupOpen.set(true)
  render(<FirstRunRemoteSetupHost />)

  return applyConnectionConfig
}

async function connectWithToken() {
  fireEvent.change(screen.getByPlaceholderText('https://gateway.example.com/hermes'), { target: { value: url } })
  await act(() => vi.advanceTimersByTimeAsync(1_000))
  fireEvent.change(screen.getByPlaceholderText('Paste session token'), { target: { value: 'session-secret' } })
  fireEvent.click(screen.getByText('Test connection'))
  const apply = screen.getByRole('button', { name: 'Apply and reconnect' })
  await waitFor(() => expect(apply.hasAttribute('disabled')).toBe(false))
  fireEvent.click(apply)
}

async function connectWithPortal() {
  fireEvent.click(screen.getByText('Sign in with Nous Portal'))
  fireEvent.click(await screen.findByRole('checkbox', { name: /Atlas/ }))
  fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
}

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  reloadWithoutLaunchRoute.mockClear()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  $firstRunRemoteSetupOpen.set(false)
  window.history.replaceState(null, '', '/')
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('connecting to another gateway from the shell', () => {
  it.each([
    ['a token', connectWithToken],
    ['the Portal', connectWithPortal]
  ])('restarts a second window on the gateway picked in it with %s', async (_how, connect) => {
    const apply = openSetup(secondWindow)
    await connect()
    await waitFor(() => expect(reloadWithoutLaunchRoute).toHaveBeenCalledOnce())
    expect(apply).toHaveBeenCalledOnce()
  })

  it.each([
    ['a token', connectWithToken],
    ['the Portal', connectWithPortal]
  ])('closes the form in the main window, which reconnects in place, with %s', async (_how, connect) => {
    openSetup('/')
    await connect()
    await waitFor(() => expect($firstRunRemoteSetupOpen.get()).toBe(false))
    expect(reloadWithoutLaunchRoute).not.toHaveBeenCalled()
  })

  it('keeps a second window and its form when the new gateway refuses the connection', async () => {
    openSetup(secondWindow).mockRejectedValue(new Error('remote apply failed'))
    await connectWithToken()
    expect(await screen.findByText('remote apply failed')).toBeTruthy()
    expect($firstRunRemoteSetupOpen.get()).toBe(true)
    expect(reloadWithoutLaunchRoute).not.toHaveBeenCalled()
  })

  it('leaves a second window on its gateway when setup is dismissed', () => {
    openSetup(secondWindow)
    fireEvent.click(screen.getByRole('button', { name: /back/i }))
    expect($firstRunRemoteSetupOpen.get()).toBe(false)
    expect(reloadWithoutLaunchRoute).not.toHaveBeenCalled()
  })
})
