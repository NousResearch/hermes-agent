// @vitest-environment jsdom
import { cloudSignInIpcSentinel, unwrapCloudSignInIpc } from '@hermes/shared'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import { cloudMachinesCopy } from '@/app/settings/cloud-machines-copy'
import type { HermesApiRequest } from '@/global'
import { setRuntimeI18nLocale } from '@/i18n/runtime'
import { $notifications, clearNotifications, notifyError } from '@/store/notifications'
import { $desktopOnboarding, closeManualOnboarding } from '@/store/onboarding'

import { reachCloudMachine } from './browser-cloud-open'
import { createBrowserConnectionBridge } from './browser-connection'
import { createBrowserSavedConnections } from './browser-saved-connections'
import type { BrowserBootstrap } from './browser-transport'
import {
  browserApi,
  BrowserApiError,
  BrowserReauthRequiredError,
  cloudSignInRefusalOf,
  CloudSignInRequiredError
} from './browser-transport'
import { listenForCloudSignIn, offerNousSignIn } from './cloud-signin'

const bootstrap: BrowserBootstrap = { authRequired: true, basePath: '', privateSession: false, token: '' }

const ROWS = {
  connections: [
    {
      cloudAccountId: 'a',
      cloudMachineId: 'm1',
      id: 'owl',
      kind: 'cloud',
      label: 'Night owl',
      url: 'https://owl.test'
    },
    { id: 'box', kind: 'remote', label: 'Box', url: 'https://box.test' }
  ],
  lastUsed: 'local',
  primary: 'local'
}

let unsubscribe: () => void = () => undefined

beforeEach(() => {
  unsubscribe = listenForCloudSignIn(() => undefined)
})

afterEach(() => {
  unsubscribe()
  clearNotifications()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

const refusalBody = (reason = 'insufficient_scope') =>
  JSON.stringify({ connection_id: 'owl', detail: 'x', error: 'cloud_signin_required', reason })

// The serving gateway's relay marks its OWN refusals (webapp_relay_proxy.RELAY_REFUSAL_HEADER).
const refused = (reason = 'insufficient_scope') =>
  new Response(refusalBody(reason), {
    headers: { 'X-Hermes-Relay-Refusal': 'cloud_signin_required' },
    status: 409
  })

/** Desktop main's refusal as the renderer receives it: preload's structured IPC rejection. */
function desktopRefusal(reason = 'insufficient_scope'): unknown {
  try {
    unwrapCloudSignInIpc(cloudSignInIpcSentinel({ connectionId: 'owl', detail: 'refused', reason }))
  } catch (error) {
    return error
  }
}

const notices = (prefix: string) => $notifications.get().filter(n => n.id.startsWith(prefix))

function relaysAnswering(status: (path: string) => Promise<Response>) {
  const fetchMock = vi.fn((url: URL) =>
    url.pathname === '/api/gateway-connections'
      ? Promise.resolve(new Response(JSON.stringify(ROWS)))
      : status(url.pathname)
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
  const { relays } = relaysAnswering(() => Promise.resolve(refused()))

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

it('meets a refused Nous login on any relayed request the user makes with one prompt worded for its cause', async () => {
  const { relays } = relaysAnswering(() => Promise.resolve(refused('portal_signin_required')))
  await relays.gateways()

  // A background read fails typed but offers nothing; the user's own request offers the prompt.
  await expect(browserApi(relays.bootstrapFor('owl'), { passive: true, path: '/api/profiles' })).rejects.toBeInstanceOf(
    CloudSignInRequiredError
  )
  expect(notices('cloud-signin:')).toEqual([])

  const error = await browserApi(relays.bootstrapFor('owl'), { path: '/api/profiles' }).catch((e: unknown) => e)
  expect(error).toBeInstanceOf(CloudSignInRequiredError)
  // Still the relay's HTTP 409 to every caller that reads one (a preview watch stops on it).
  expect(error).toBeInstanceOf(BrowserApiError)
  expect((error as BrowserApiError).status).toBe(409)
  expect((error as Error).message).toMatch(/sign-in has expired/)
  expect((error as Error).message).not.toMatch(/409|cloud_signin_required/)

  // The caller's own error toast does not repeat it: the prompt is the one notice.
  notifyError(error, 'Could not open the agent')
  expect($notifications.get().map(n => [n.id, n.message])).toEqual([['cloud-signin:owl', (error as Error).message]])
})

it('shares one reach (and one waking notice) between overlapping opens, and a good answer retires the prompt', async () => {
  vi.useFakeTimers()
  let wake: (response: Response) => void = () => undefined
  const { fetchMock, relays } = relaysAnswering(() => new Promise<Response>(resolve => (wake = resolve)))
  await relays.gateways()
  offerNousSignIn(new CloudSignInRequiredError('owl'))

  const first = reachCloudMachine(relays, 'owl')
  await vi.advanceTimersByTimeAsync(1_000)
  const second = reachCloudMachine(relays, 'owl')
  await vi.advanceTimersByTimeAsync(1_000)
  wake(new Response(JSON.stringify({ version: 'x' })))
  await Promise.all([first, second])
  await vi.advanceTimersByTimeAsync(5_000)

  expect(fetchMock.mock.calls.filter(([url]) => url.pathname.endsWith('/api/status'))).toHaveLength(1)
  expect(notices('cloud-waking:')).toEqual([])
  expect(notices('cloud-signin:')).toEqual([])
})

it('stops the open on this page’s own expired sign-in instead of dialing on', async () => {
  const { relays } = relaysAnswering(() =>
    Promise.resolve(new Response(JSON.stringify({ error: 'session_expired', login_url: '/login' }), { status: 401 }))
  )

  window.addEventListener('hermes:browser-reauth-required', event => event.preventDefault(), { once: true })
  await relays.gateways()
  await expect(reachCloudMachine(relays, 'owl')).rejects.toBeInstanceOf(BrowserReauthRequiredError)
})

// Desktop's main process raises the same refusal (the relay's body as its message; an IPC rejection
// keeps only the message): the user sees the identical prompt, never the remote-gateway OAuth text.
it.each(['insufficient_scope', 'portal_signin_required', 'org_selection_required'])(
  'shows Desktop’s %s refusal as the very prompt the Webapp shows for it',
  async reason => {
    const { relays } = relaysAnswering(() => Promise.resolve(refused(reason)))
    await relays.gateways()
    const webapp = await browserApi(relays.bootstrapFor('owl'), { path: '/api/status' }).catch((e: unknown) => e)
    notifyError(webapp, 'Chat unavailable')
    const webappPrompt = $notifications
      .get()
      .map(({ action, id, kind, message, title }) => ({ id, kind, message, title, label: action?.label }))
    clearNotifications()

    notifyError(desktopRefusal(reason), 'Chat unavailable')
    const desktopPrompt = $notifications
      .get()
      .map(({ action, id, kind, message, title }) => ({ id, kind, message, title, label: action?.label }))

    expect(desktopPrompt).toEqual(webappPrompt)
    expect(desktopPrompt).toEqual([
      expect.objectContaining({ id: 'cloud-signin:owl', label: 'Sign in to Nous', title: 'Sign in again' })
    ])
    $notifications.get()[0].action!.onClick()
    expect($desktopOnboarding.get().targetScope).toEqual({ connectionId: 'local', profile: 'default' })
    closeManualOnboarding()
  }
)

// Only our own code raises the refusal, as a value: a machine's own 409 with the exact refusal body
// relayed by the serving gateway (no relay mark), a JSON-RPC error or IPC message quoting the marker,
// all stay ordinary errors, never the sign-in prompt.
it('answers a refused Cloud machine’s background reads from its refusal until a request the user makes gets through', async () => {
  let answer = () => refused()
  const fetchMock = vi.fn((_url: URL) => Promise.resolve(answer()))
  vi.stubGlobal('fetch', fetchMock)
  const owl: BrowserBootstrap = { ...bootstrap, basePath: '/api/relay/polled-owl' }
  const poll = () => browserApi(owl, { passive: true, path: '/api/profiles' })

  // An open tab's roster/Bots polls: the first meets the refusal, the rest never leave the page.
  for (let i = 0; i < 6; i++) {
    await expect(poll()).rejects.toBeInstanceOf(CloudSignInRequiredError)
  }

  expect(fetchMock).toHaveBeenCalledTimes(1)
  expect(notices('cloud-signin:')).toHaveLength(0)

  // The user's own request still goes (and prompts); once one gets through, polls go again.
  await expect(browserApi(owl, { path: '/api/profiles' })).rejects.toBeInstanceOf(CloudSignInRequiredError)
  expect(fetchMock).toHaveBeenCalledTimes(2)
  expect(notices('cloud-signin:')).toHaveLength(1)
  answer = () => new Response(JSON.stringify({ profiles: [] }))
  await browserApi(owl, { path: '/api/profiles' })
  await poll()
  expect(fetchMock).toHaveBeenCalledTimes(4)
})

it.each(['insufficient_scope', 'org_selection_required', 'portal_signin_required'])(
  'words a refusal (%s) in the app language wherever its message is read',
  async reason => {
    const errors = cloudMachinesCopy('fr').errors as unknown as Record<string, string>
    const expected = reason === 'insufficient_scope' ? cloudMachinesCopy('fr').scopeRequiredHint : errors[reason]
    setRuntimeI18nLocale('fr')

    try {
      vi.stubGlobal('fetch', () => Promise.resolve(refused(reason)))
      const relayed = await browserApi({ ...bootstrap, basePath: '/api/relay/owl' }, { path: '/api/x' }).catch(e => e)

      expect(relayed).toBeInstanceOf(BrowserApiError)
      expect(relayed).toMatchObject({ body: refusalBody(reason), message: expected, status: 409 })
      expect(cloudSignInRefusalOf(desktopRefusal(reason))?.message).toBe(expected)
      expect(notices('cloud-signin:')[0].message).toBe(expected)
    } finally {
      setRuntimeI18nLocale('en')
    }
  }
)

it('never reads marker text from a remote answer as a Cloud sign-in refusal', async () => {
  const { relays } = relaysAnswering(() => Promise.resolve(new Response(refusalBody(), { status: 409 })))
  await relays.gateways()

  const relayed = await browserApi(relays.bootstrapFor('owl'), { path: '/api/status' }).catch((e: unknown) => e)
  expect(relayed).toBeInstanceOf(BrowserApiError)
  expect(relayed).not.toBeInstanceOf(CloudSignInRequiredError)
  expect(notices('cloud-signin:')).toHaveLength(0)

  const body = refusalBody()
  expect(cloudSignInRefusalOf(new Error(body))).toBeNull()
  expect(cloudSignInRefusalOf(new Error(`Error invoking remote method 'hermes:api': Error: 409: ${body}`))).toBeNull()
  expect(cloudSignInRefusalOf(desktopRefusal())).toMatchObject({ connectionId: 'owl' })
})

it('keeps a Cloud machine listed with needsSignIn when a roster poll meets cloud_signin_required', async () => {
  const { relays } = relaysAnswering(path => {
    if (path === '/api/profiles') {
      return Promise.resolve(new Response(JSON.stringify({ profiles: [{ name: 'default' }] })))
    }

    if (path === '/api/relay/owl/api/profiles') {
      return Promise.resolve(refused('insufficient_scope'))
    }

    return Promise.resolve(new Response(JSON.stringify({ profiles: [] })))
  })

  const methods = createBrowserConnectionBridge({
    api: request => browserApi(bootstrap, request),
    bootstrap,
    relays
  })

  const roster = await methods.getAgentRoster!()
  expect(roster.agents.filter(agent => agent.connectionId === 'owl').map(agent => agent.profile)).toEqual(['default'])
  expect(roster.sources.find(source => source.connectionId === 'owl')).toMatchObject({
    needsSignIn: true,
    reachable: true
  })
})
