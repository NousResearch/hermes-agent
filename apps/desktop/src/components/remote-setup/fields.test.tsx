import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ReactElement } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionProbeResult } from '@/global'
import { deferred } from '@/test/deferred'

import { RemoteSetupFields } from './fields'
import { type RemoteSetup, type RemoteSetupHost, useRemoteSetup } from './use-remote-setup'

const URL = 'https://a.example'
const USE_TOKEN = 'Use a session token instead'
const USE_SIGN_IN = 'Sign in instead'

let setup: RemoteSetup

function Form({ host }: { host: RemoteSetupHost }): ReactElement {
  setup = useRemoteSetup({ host })

  return <RemoteSetupFields setup={setup} />
}

const settle = () => act(() => vi.advanceTimersByTimeAsync(500))

function renderForm(host: RemoteSetupHost, acceptsSessionToken: boolean) {
  const probe: DesktopConnectionProbeResult = {
    acceptsSessionToken,
    authMode: 'oauth',
    baseUrl: URL,
    error: null,
    providers: [{ displayName: 'Username & Password', name: 'basic', supportsPassword: true }],
    reachable: true,
    version: null
  }

  const probeConnectionConfig = vi.fn().mockResolvedValue(probe)
  const testConnectionConfig = vi.fn().mockResolvedValue({ baseUrl: URL, ok: true, version: null })
  const oauthLoginConnectionConfig = vi.fn().mockResolvedValue({ connected: true })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { oauthLoginConnectionConfig, probeConnectionConfig, testConnectionConfig }
  })
  render(<Form host={host} />)

  return { probeConnectionConfig, testConnectionConfig }
}

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  Reflect.deleteProperty(window, 'hermesDesktop')
})

it.each<RemoteSetupHost>(['first-run', 'settings'])(
  'a gateway that takes both starts on sign-in and accepts a token in %s',
  async host => {
    const { probeConnectionConfig, testConnectionConfig } = renderForm(host, true)
    act(() => setup.setUrl(URL))
    await settle()

    expect(screen.getByRole('button', { name: 'Sign in' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: USE_TOKEN }))
    fireEvent.change(screen.getByLabelText('Session token'), { target: { value: 'secret' } })
    await settle()

    // The choice outlives the probe that classified the gateway as a sign-in.
    expect(probeConnectionConfig).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('button', { name: 'Sign in' })).toBeNull()
    await act(() => setup.test())
    expect(testConnectionConfig).toHaveBeenCalledExactlyOnceWith({
      mode: 'remote',
      remoteAuthMode: 'token',
      remoteToken: 'secret',
      remoteUrl: URL
    })
    expect(setup.canCommit).toBe(true)

    // Going back drops the token from the payload and the test that passed with it.
    fireEvent.click(screen.getByRole('button', { name: USE_SIGN_IN }))
    expect(screen.getByRole('button', { name: 'Sign in' })).toBeTruthy()
    expect(setup.payload.remoteToken).toBeUndefined()
    expect(setup.success).toBeNull()

    // First run needs a new test of the same token; Settings never required one.
    fireEvent.click(screen.getByRole('button', { name: USE_TOKEN }))
    expect(setup.payload.remoteToken).toBe('secret')
    expect(setup.canCommit).toBe(host === 'settings')
  }
)

it('a signed-in user can still switch to a token, and back without signing in again', async () => {
  renderForm('first-run', true)
  act(() => setup.setUrl(URL))
  await settle()
  await act(() => setup.signIn())
  expect(screen.queryByRole('button', { name: 'Sign in' })).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: USE_TOKEN }))
  expect(screen.getByLabelText('Session token')).toBeTruthy()
  expect(setup.canTest).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: USE_SIGN_IN }))
  expect(setup.credentials.oauthConnected).toBe(true)
  expect(setup.canTest).toBe(true)
})

it('waits for a sign-out to finish before switching to a token', async () => {
  renderForm('settings', true)
  const pending = deferred<{ ok: boolean; connected: boolean; remoteConfirmed: boolean }>()
  Object.assign(window.hermesDesktop, { oauthLogoutConnectionConfig: () => pending.promise })
  act(() => setup.reset({ authMode: 'oauth', oauthConnected: true, url: URL }))
  await settle()

  fireEvent.click(screen.getByRole('button', { name: 'Sign out' }))
  fireEvent.click(screen.getByRole('button', { name: USE_TOKEN }))
  await act(async () => pending.resolve({ ok: true, connected: false, remoteConfirmed: true }))

  expect(setup.credentials.oauthConnected).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: USE_TOKEN }))
  expect(screen.getByLabelText('Session token')).toBeTruthy()
})

it('a gateway without a session token offers only its sign-in', async () => {
  renderForm('first-run', false)
  act(() => setup.setUrl(URL))
  await settle()

  expect(screen.getByRole('button', { name: 'Sign in' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: USE_TOKEN })).toBeNull()
})

it.each([true, false])('Settings keeps a saved token only while the gateway takes one: %s', async accepts => {
  renderForm('settings', accepts)
  act(() => setup.reset({ authMode: 'token', oauthConnected: true, tokenSet: true, url: URL }))
  await settle()

  expect(setup.credentials.authMode).toBe(accepts ? 'token' : 'oauth')
  expect(screen.queryByRole('button', { name: USE_SIGN_IN }) !== null).toBe(accepts)
})

it('typing the address keeps one checking row instead of dropping it on every key', async () => {
  renderForm('first-run', true)
  const field = screen.getByRole('textbox')
  fireEvent.change(field, { target: { value: 'http://box' } })
  const row = screen.getByText('Detecting gateway authentication...')

  for (const value of ['http://box:', 'http://box:9', 'http://box:91']) {
    fireEvent.change(field, { target: { value } })
    expect(screen.getByText('Detecting gateway authentication...')).toBe(row)
  }

  fireEvent.change(field, { target: { value: '' } })
  expect(row.isConnected).toBe(false)
})
