import { expect, test } from 'vitest'

import { httpStatusError } from './api-transport'
import { cookiesHaveSession } from './connection-config'
import { loginFlightKey, OauthLoginFlights } from './oauth-login-flights'
import { type OauthLoginWindowLike, startOauthLoginWindow } from './oauth-login-window'
import { requestWithSessionCookieRecovery } from './oauth-session-recovery'
import { RemoteSessionCookieStore } from './remote-session-cookies'

const ORIGIN = 'http://10.0.0.7:9119'
const TICKET_URL = `${ORIGIN}/api/auth/ws-ticket`
const PARTITION = 'persist:hermes-remote-oauth-conn-a'
const GATEWAY = '0123456789abcdef'

interface FakeCookie {
  domain: string
  name: string
  path: string
  secure: boolean
  value: string
}

const cookie = (name: string, value: string): FakeCookie => ({ domain: '10.0.0.7', name, path: '/', secure: false, value })

const refusal = (reason: string) =>
  httpStatusError(
    401,
    JSON.stringify({
      error: reason === 'invalid_or_expired_session' ? 'session_expired' : 'unauthenticated',
      detail: 'Unauthorized',
      reason,
      login_url: '/login'
    })
  )

/** The partition's cookie jar. `slow` answers on a later task, as a real jar read does. */
function fakeJar(cookies: FakeCookie[], slow = false) {
  const settle = () => (slow ? new Promise<void>(resolve => setTimeout(resolve, 5)) : Promise.resolve())

  return {
    cookies,
    async get(_filter: { url: string }) {
      await settle()

      return cookies.map(c => ({ ...c }))
    },
    async remove(url: string, name: string) {
      await settle()
      const at = cookies.findIndex(c => c.name === name && url === `http://${c.domain}${c.path}`)

      if (at >= 0) {
        cookies.splice(at, 1)
      }
    }
  }
}

/** A sign-in window whose page load ends on `landsOn` (the gateway's chooser unless it reads a session). */
function fakeWindow(landsOn: string) {
  const listeners = new Map<string, (...args: any[]) => void>()

  let closed: () => void = () => {}
  let destroyed = false

  const win: OauthLoginWindowLike = {
    destroy: () => {
      destroyed = true
    },
    focus: () => {},
    isDestroyed: () => destroyed,
    isVisible: () => false,
    loadURL: async () => {
      listeners.get('did-navigate')?.({}, landsOn)
    },
    on: (_event, listener) => {
      closed = listener
    },
    show: () => {},
    webContents: { on: (event, listener) => listeners.set(event, listener) }
  }

  return { win, close: () => closed() }
}

/**
 * The wiring main.ts gives fetchJsonViaOauthSession and openOauthLoginWindow, with a fake jar,
 * window and network. `readsCookie` is the gateway: the cookie names its gate reads.
 */
function desktop(opts: { jar: FakeCookie[]; slowJar?: boolean; readsCookie: (name: string) => boolean; reason?: string }) {
  const jar = fakeJar(opts.jar, opts.slowJar)
  const mirror = new RemoteSessionCookieStore()
  const flights = new OauthLoginFlights()
  const sentCookieHeaders: (string | null)[] = []
  const windows: ReturnType<typeof fakeWindow>[] = []
  // What Chromium attaches from the jar by itself; the #61457 fault is that it sometimes does not.
  let networkAttachesJar = true

  const gateReads = (names: string[]) => names.some(opts.readsCookie)
  const hasSessionCookie = async () => cookiesHaveSession(await jar.get({ url: ORIGIN }))

  const openLoginWindow = (background: boolean) =>
    flights.run(loginFlightKey(PARTITION, ORIGIN), background ? 'background' : 'foreground', () => {
      const signedIn = gateReads(jar.cookies.map(c => c.name))
      const opened = fakeWindow(signedIn ? `${ORIGIN}/` : `${ORIGIN}/login`)
      windows.push(opened)

      return startOauthLoginWindow(
        { baseUrl: ORIGIN, session: jar, silent: background, background },
        {
          createWindow: () => opened.win,
          hasSessionCookie,
          isExpectedNavigationAbort: () => false,
          loadOptionsFor: () => undefined,
          log: () => {},
          onLanded: () => void jar.get({ url: ORIGIN }).then(found => mirror.recordFromJar(PARTITION, ORIGIN, found))
        }
      )
    })

  const mintTicket = () =>
    requestWithSessionCookieRecovery(
      TICKET_URL,
      { method: 'POST', replayOn401: true },
      {
        attempt: async (noteSentCookies?: (header: string) => void) => {
          const explicit = mirror.cookieHeaderFor(PARTITION, TICKET_URL)

          if (explicit) {
            noteSentCookies?.(explicit)
          }

          sentCookieHeaders.push(explicit)

          const received = [
            ...(explicit ? explicit.split('; ').map(pair => pair.split('=')[0]) : []),
            ...(networkAttachesJar ? jar.cookies.map(c => c.name) : [])
          ]

          if (!gateReads(received)) {
            throw refusal(opts.reason ?? 'no_cookie')
          }

          return { ticket: 't-1' }
        },
        log: () => {},
        login: () => openLoginWindow(true),
        loginRunning: () => flights.isRunning(loginFlightKey(PARTITION, ORIGIN)),
        mirror,
        partition: PARTITION
      }
    )

  return {
    hasSessionCookie,
    jar,
    mintTicket,
    mirror,
    openLoginWindow,
    sentCookieHeaders,
    windows,
    dropJarFromNetwork: () => {
      networkAttachesJar = false
    }
  }
}

const jarNames = (app: ReturnType<typeof desktop>) => app.jar.cookies.map(c => c.name)

test('a valid cookie the network did not attach still recovers through the re-login, and nothing is deleted', async () => {
  const names = [`hermes_session_at_${GATEWAY}`, `hermes_session_rt_${GATEWAY}`]

  const app = desktop({
    jar: [cookie(names[0], 'live-at'), cookie(names[1], 'live-rt')],
    readsCookie: name => name.endsWith(`_${GATEWAY}`)
  })

  app.dropJarFromNetwork()

  await expect(app.mintTicket()).resolves.toEqual({ ticket: 't-1' })
  expect(app.sentCookieHeaders).toEqual([null, `${names[0]}=live-at; ${names[1]}=live-rt`])
  expect(jarNames(app)).toEqual(names)
})

test('an expired session clears the mirror for the re-login and leaves the jar alone', async () => {
  const app = desktop({
    jar: [cookie('hermes_session_rt', 'dead-rt')],
    readsCookie: () => false,
    reason: 'invalid_or_expired_session'
  })

  app.mirror.recordFromJar(PARTITION, ORIGIN, app.jar.cookies)

  await expect(app.mintTicket()).rejects.toMatchObject({ statusCode: 401 })
  expect(app.sentCookieHeaders).toEqual(['hermes_session_rt=dead-rt'])
  expect(app.mirror.cookieHeaderFor(PARTITION, TICKET_URL)).toBeNull()
  expect(jarNames(app)).toEqual(['hermes_session_rt'])
})

test('a refused request that joins a running sign-in deletes nothing under it', async () => {
  const app = desktop({ jar: [cookie('hermes_session_rt', 'old-rt')], readsCookie: () => false })

  app.mirror.recordFromJar(PARTITION, ORIGIN, app.jar.cookies)

  // The user's own sign-in window is open (no access-token cookie, so it waits for them).
  const signIn = app.openLoginWindow(false)
  signIn.catch(() => {})

  const refused = app.mintTicket()
  refused.catch(() => {})
  await new Promise(resolve => setTimeout(resolve, 20))
  app.windows[0].close()

  await expect(refused).rejects.toMatchObject({ statusCode: 401 })
  expect(app.windows).toHaveLength(1)
  expect(app.mirror.cookieHeaderFor(PARTITION, TICKET_URL)).toBe('hermes_session_rt=old-rt')
  expect(jarNames(app)).toEqual(['hermes_session_rt'])
})
