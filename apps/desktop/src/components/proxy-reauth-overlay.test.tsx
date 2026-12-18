import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { en } from '@/i18n/en'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $proxyReauthPrompt, promptProxyReauth } from '@/store/proxy-reauth-prompt'
import { $routeRequest } from '@/store/recovery-requests'

import { ProxyReauthOverlay } from './proxy-reauth-overlay'

const { notifyErrorMock, notifyMock } = vi.hoisted(() => ({
  notifyErrorMock: vi.fn(),
  notifyMock: vi.fn()
}))

vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<any>()),
  notify: notifyMock,
  notifyError: notifyErrorMock
}))

const clearSidebarSnapshotsMock = vi.hoisted(() => vi.fn())

vi.mock('@/store/sidebar-snapshot', () => ({
  clearAllSidebarSnapshots: clearSidebarSnapshotsMock
}))

const gatewayUrl = 'https://gateway.example/hermes'
const expiredMessage =
  'Error invoking remote method \'hermes:connection\': Error: Your remote gateway session has expired. Open Settings → Machines and click "Sign in" again.'

const registry: DesktopConnectionsRegistry = {
  connections: [
    {
      id: 'ks-infra',
      kind: 'remote',
      label: 'KS Infra',
      url: gatewayUrl,
      authMode: 'proxy',
      tokenPreview: null,
      tokenSet: true
    }
  ],
  primary: 'local',
  secureTokenStorage: true,
  version: 2
}

const expectedOptions = { authMode: 'proxy', connectionId: 'ks-infra', kind: 'remote', label: 'KS Infra' }

let logout: ReturnType<typeof vi.fn>
let login: ReturnType<typeof vi.fn>
let reload: ReturnType<typeof vi.fn>
const originalLocation = Object.getOwnPropertyDescriptor(window, 'location')
const originalDesktop = window.hermesDesktop

function showPrompt() {
  promptProxyReauth(new Error(expiredMessage), 'ks-infra')
}

beforeEach(() => {
  vi.clearAllMocks()
  $proxyReauthPrompt.set(null)
  $routeRequest.set(null)
  $connectionsRegistry.set(registry)
  logout = vi.fn(async () => ({ ok: true, connected: false }))
  login = vi.fn(async () => ({ ok: true, connected: true }))
  reload = vi.fn()
  Object.defineProperty(window, 'location', {
    configurable: true,
    value: { ...window.location, reload }
  })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      oauthLoginConnectionConfig: login,
      oauthLogoutConnectionConfig: logout
    }
  })
})

afterEach(() => {
  cleanup()
  $proxyReauthPrompt.set(null)
  $connectionsRegistry.set(null)
  $routeRequest.set(null)
  if (originalLocation) {
    Object.defineProperty(window, 'location', originalLocation)
  }
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: originalDesktop })
})

describe('ProxyReauthOverlay', () => {
  it('renders the remote sign-in copy and error when a prompt is set', () => {
    showPrompt()

    render(<ProxyReauthOverlay />)

    expect(screen.getByText(en.boot.failure.remoteTitle)).toBeTruthy()
    expect(screen.getByText(en.boot.failure.remoteDescription)).toBeTruthy()
    expect(screen.getByText(expiredMessage)).toBeTruthy()
    expect(screen.getByRole('button', { name: en.boot.failure.signOutAndSignIn })).toBeTruthy()
  })

  it('renders nothing while no prompt is set', () => {
    render(<ProxyReauthOverlay />)

    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('signs in the proxy connection, notifies success, dismisses and reloads', async () => {
    showPrompt()
    render(<ProxyReauthOverlay />)

    fireEvent.click(screen.getByRole('button', { name: en.boot.failure.signOutAndSignIn }))

    await waitFor(() => expect(reload).toHaveBeenCalledTimes(1))
    expect(logout).toHaveBeenCalledExactlyOnceWith(gatewayUrl, expectedOptions)
    expect(login).toHaveBeenCalledExactlyOnceWith(gatewayUrl, expectedOptions)
    expect(clearSidebarSnapshotsMock).toHaveBeenCalledTimes(1)
    expect(notifyMock).toHaveBeenCalledWith({
      kind: 'success',
      title: en.boot.failure.signedInTitle,
      message: en.boot.failure.signedInMessage
    })
    expect($proxyReauthPrompt.get()).toBeNull()
  })

  it('keeps the prompt quiet when sign-in is cancelled', async () => {
    login.mockResolvedValueOnce({ ok: false, cancelled: true, connected: false })
    showPrompt()
    render(<ProxyReauthOverlay />)

    const button = screen.getByRole('button', { name: en.boot.failure.signOutAndSignIn })
    fireEvent.click(button)

    await waitFor(() => expect(login).toHaveBeenCalledTimes(1))
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false))
    expect(notifyMock).not.toHaveBeenCalled()
    expect(notifyErrorMock).not.toHaveBeenCalled()
    expect(reload).not.toHaveBeenCalled()
    expect($proxyReauthPrompt.get()).not.toBeNull()
  })

  it('reports a failed sign-in without dismissing or reloading', async () => {
    const failure = new Error('login window failed')
    logout.mockRejectedValueOnce(failure)
    showPrompt()
    render(<ProxyReauthOverlay />)

    fireEvent.click(screen.getByRole('button', { name: en.boot.failure.signOutAndSignIn }))

    await waitFor(() => expect(notifyErrorMock).toHaveBeenCalledWith(failure, en.boot.failure.signInFailed))
    expect($proxyReauthPrompt.get()).not.toBeNull()
    expect(reload).not.toHaveBeenCalled()
  })

  it('dismisses from the close button', () => {
    showPrompt()
    render(<ProxyReauthOverlay />)

    fireEvent.click(screen.getByRole('button', { name: /^close$/i }))

    expect($proxyReauthPrompt.get()).toBeNull()
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('opens gateway settings and dismisses the prompt', () => {
    showPrompt()
    render(<ProxyReauthOverlay />)

    fireEvent.click(screen.getByRole('button', { name: en.boot.failure.gatewaySettings }))

    expect($proxyReauthPrompt.get()).toBeNull()
    expect($routeRequest.get()?.path).toBe('/settings?tab=gateway')
  })
})
