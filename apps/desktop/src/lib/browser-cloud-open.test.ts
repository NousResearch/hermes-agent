// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import type { HermesApiRequest } from '@/global'
import { $notifications } from '@/store/notifications'
import { $desktopOnboarding, closeManualOnboarding } from '@/store/onboarding'

import { CloudSignInRequiredError, reachCloudMachine } from './browser-cloud-open'
import { createBrowserSavedConnections } from './browser-saved-connections'
import type { BrowserBootstrap } from './browser-transport'
import { browserApi } from './browser-transport'

const bootstrap: BrowserBootstrap = { authRequired: true, basePath: '', privateSession: false, token: '' }

const ROWS = {
  connections: [
    { cloudAccountId: 'a', cloudMachineId: 'm1', id: 'owl', kind: 'cloud', label: 'Night owl', url: 'https://owl.test' },
    { id: 'box', kind: 'remote', label: 'Box', url: 'https://box.test' }
  ],
  lastUsed: 'local',
  primary: 'local'
}

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

function relaysAnswering(status: (path: string) => Promise<Response>) {
  const fetchMock = vi.fn((url: URL) =>
    url.pathname === '/api/gateway-connections' ? Promise.resolve(new Response(JSON.stringify(ROWS))) : status(url.pathname)
  )

  vi.stubGlobal('fetch', fetchMock)
  const relays = createBrowserSavedConnections({ api: request => browserApi(bootstrap, request), bootstrap })

  return { fetchMock, relays }
}

it('waits out a sleeping Cloud machine’s cold start past the socket’s 15 s budget, saying it is waking', async () => {
  vi.useFakeTimers()
  let wake: (response: Response) => void = () => undefined
  const { fetchMock, relays } = relaysAnswering(() => new Promise<Response>(resolve => (wake = resolve)))
  await relays.gateways()

  const opening = reachCloudMachine(relays, 'owl')
  await vi.advanceTimersByTimeAsync(30_000)
  expect($notifications.get().some(n => n.id === 'cloud-waking:owl')).toBe(true)
  wake(new Response(JSON.stringify({ version: 'x' })))
  await expect(opening).resolves.toBeUndefined()
  expect($notifications.get().some(n => n.id === 'cloud-waking:owl')).toBe(false)
  expect(fetchMock.mock.calls.map(([url]) => url.pathname)).toContain('/api/relay/owl/api/status')

  // A machine that is not a Cloud machine dials exactly as before: nothing is sent first.
  const calls = fetchMock.mock.calls.length
  await reachCloudMachine(relays, 'box')
  expect(fetchMock.mock.calls.length).toBe(calls)
})

it('turns the relay’s refused Nous login into a sign-in on the serving gateway, whichever connection is shown', async () => {
  const { relays } = relaysAnswering(() =>
    Promise.resolve(new Response(JSON.stringify({ error: 'cloud_signin_required', detail: 'x' }), { status: 409 }))
  )

  const api = vi.fn(async (_request: HermesApiRequest) => ({ providers: [] }))
  vi.stubGlobal('hermesDesktop', { api })
  setApiRequestConnection('box')
  setApiRequestProfile('coder')

  await relays.gateways()
  await expect(reachCloudMachine(relays, 'owl')).rejects.toBeInstanceOf(CloudSignInRequiredError)
  const prompt = $notifications.get().find(n => n.id === 'cloud-signin:owl')
  expect(prompt?.title).toBe('Sign in again')
  expect(prompt?.action?.label).toBe('Sign in to Nous')

  prompt?.action?.onClick()
  await vi.waitFor(() => expect(api).toHaveBeenCalled())
  // The Nous login is the install's: the sign-in never goes to the remote connection on screen.
  expect($desktopOnboarding.get().targetScope).toEqual({ connectionId: 'local', profile: 'default' })
  expect(api.mock.calls.map(([request]) => request.connectionId)).toEqual(api.mock.calls.map(() => 'local'))
  closeManualOnboarding()
})
