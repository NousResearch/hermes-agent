import { expect, test } from 'vitest'

import { httpStatusError } from './api-transport'
import { cookiesHaveSession } from './connection-config'
import { loginFlightKey, OauthLoginFlights, SilentLoginSuppressedError } from './oauth-login-flights'
import { type OauthLoginWindowLike, startOauthLoginWindow } from './oauth-login-window'
import { requestWithSessionCookieRecovery, unreadSessionCookieNames } from './oauth-session-recovery'
import { RemoteSessionCookieStore } from './remote-session-cookies'

const ORIGIN = 'http://10.0.0.7:9119'
const HTTPS_ORIGIN = 'https://hermes.example.test'
const TICKET_PATH = '/api/auth/ws-ticket'
const TICKET_URL = `${ORIGIN}${TICKET_PATH}`
const PARTITION = 'persist:hermes-remote-oauth-conn-a'
const OTHER_PARTITION = 'persist:hermes-remote-oauth'
const GATEWAY = '0123456789abcdef'

interface FakeCookie {
  domain: string
  name: string
  path: string
  secure: boolean
  value: string
}

const cookie = (name: string, value: string): FakeCookie => ({
  domain: '10.0.0.7',
  name,
  path: '/',
  secure: false,
  value
})

const secureCookie = (name: string, value: string): FakeCookie => ({
  ...cookie(name, value),
  domain: 'hermes.example.test',
  secure: true
})

/** The gate's own 401, as a gateway mounted at `mount` (`''` is the root path) answers it. */
const refusal = (reason: string, mount = '') =>
  httpStatusError(
    401,
    JSON.stringify({
      error: reason === 'invalid_or_expired_session' ? 'session_expired' : 'unauthenticated',
      detail: 'Unauthorized',
      reason,
      login_url: `${mount}/login`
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
      const at = cookies.findIndex(
        c => c.name === name && url === `${c.secure ? 'https' : 'http'}://${c.domain}${c.path}`
      )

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

type FakeJar = ReturnType<typeof fakeJar>

/**
 * The wiring main.ts gives fetchJsonViaOauthSession and openOauthLoginWindow, with a fake jar,
 * window and network. `readsCookie` is the gateway: the cookie names its gate reads. `mount` is
 * the path the gateway is served under, and `whilePending` runs after an attempt was sent and
 * before its answer arrives.
 */
function desktop(opts: {
  /** False for an address that signs in with bearers only (a Hermes Cloud agent). */
  cookieLoginAllowed?: boolean
  /** Another saved connection on this host keeps cookies in the same jar. */
  hostShared?: boolean
  jar: FakeCookie[]
  mount?: string
  origin?: string
  readsCookie: (name: string) => boolean
  reason?: string
  slowJar?: boolean
  whilePending?: (attempt: number) => void
}) {
  const origin = opts.origin ?? ORIGIN
  const ticketUrl = `${origin}${opts.mount ?? ''}${TICKET_PATH}`
  const jar = fakeJar(opts.jar, opts.slowJar)
  // The partition and jar a lookup for this address returns right now; the connection list can change it.
  let current: { jar: FakeJar; partition: string } = { jar, partition: PARTITION }
  const mirror = new RemoteSessionCookieStore()
  const flights = new OauthLoginFlights()
  const sentCookieHeaders: (string | null)[] = []
  const windows: ReturnType<typeof fakeWindow>[] = []
  // What Chromium attaches from the jar by itself; the #61457 fault is that it sometimes does not.
  let networkAttachesJar = true

  const gateReads = (names: string[]) => names.some(opts.readsCookie)
  const hasSessionCookie = async () => cookiesHaveSession(await current.jar.get({ url: origin }))

  const openLoginWindow = (background: boolean) => {
    // The sign-in resolves its own owner when it opens.
    const { jar: session, partition } = current

    return flights.run(loginFlightKey(partition, origin), background ? 'background' : 'foreground', () => {
      const signedIn = gateReads(session.cookies.map(c => c.name))
      const opened = fakeWindow(signedIn ? `${origin}/` : `${origin}/login`)
      windows.push(opened)

      return startOauthLoginWindow(
        { baseUrl: origin, session, silent: background, background },
        {
          createWindow: () => opened.win,
          hasSessionCookie,
          isExpectedNavigationAbort: () => false,
          loadOptionsFor: () => undefined,
          log: () => {},
          onLanded: () =>
            void session.get({ url: origin }).then(found => mirror.recordFromJar(partition, origin, found))
        }
      )
    })
  }

  const mintTicket = () =>
    requestWithSessionCookieRecovery(
      ticketUrl,
      { method: 'POST', replayOn401: true },
      {
        attempt: async noteSent => {
          // One owner per attempt: its partition, that partition's jar and mirror.
          const own = current
          const explicit = mirror.cookieHeaderFor(own.partition, ticketUrl)

          noteSent(explicit ?? '', own)
          sentCookieHeaders.push(explicit)

          // An explicit Cookie header replaces what the network stack would attach from the jar.
          const received = explicit
            ? explicit.split('; ').map(pair => pair.split('=')[0])
            : networkAttachesJar
              ? own.jar.cookies.map(c => c.name)
              : []

          opts.whilePending?.(sentCookieHeaders.length)

          if (!gateReads(received)) {
            throw refusal(opts.reason ?? 'no_cookie', opts.mount)
          }

          return { ticket: 't-1' }
        },
        cookieLoginAllowed: opts.cookieLoginAllowed,
        hostShared: () => opts.hostShared ?? false,
        log: () => {},
        login: () => openLoginWindow(true),
        loginRunning: partition => flights.isRunning(loginFlightKey(partition, origin)),
        mirror,
        owner: () => current
      }
    )

  return {
    hasSessionCookie,
    jar,
    mintTicket,
    mirror,
    openLoginWindow,
    sentCookieHeaders,
    ticketUrl,
    windows,
    dropJarFromNetwork: () => {
      networkAttachesJar = false
    },
    lookUpJar: (next: FakeJar, partition = PARTITION) => {
      current = { jar: next, partition }
    }
  }
}

const jarNames = (app: ReturnType<typeof desktop>) => app.jar.cookies.map(c => c.name)

test('cookies from the backend this address used to serve are deleted once the gateway refuses them', async () => {
  // The old backend set the bare names; the gateway that took over the address reads only its own.
  const app = desktop({
    jar: [
      cookie('hermes_session_at', 'old-at'),
      cookie('hermes_session_rt', 'old-rt'),
      cookie('hermes_session_provider', 'basic')
    ],
    slowJar: true,
    readsCookie: name => name.endsWith(`_${GATEWAY}`)
  })

  await expect(app.mintTicket()).rejects.toMatchObject({ statusCode: 401 })

  expect(jarNames(app)).toEqual(['hermes_session_provider'])
  // The retry showed the gateway the old cookies explicitly, and it still answered no_cookie.
  expect(app.sentCookieHeaders).toEqual([
    null,
    'hermes_session_at=old-at; hermes_session_rt=old-rt; hermes_session_provider=basic'
  ])
  expect(app.mirror.cookieHeaderFor(PARTITION, TICKET_URL)).toBe('hermes_session_provider=basic')
  // The next "Sign in" no longer sees a session, so its window stays open until the gateway sets its own cookies.
  expect(await app.hasSessionCookie()).toBe(false)

  // Only the gate's own refusal is proof: another 401 body that says `no_cookie` is not.
  const notTheGate = httpStatusError(401, JSON.stringify({ reason: 'no_cookie', login_url: '/login' }))

  expect(unreadSessionCookieNames(notTheGate, 'hermes_session_rt=old-rt')).toEqual([])
  expect(unreadSessionCookieNames(refusal('no_cookie'), 'hermes_session_rt=old-rt')).toEqual(['hermes_session_rt'])
})

test('an address that never signs in with cookies gets its 401 back without a login window', async () => {
  const names = [`hermes_session_at_${GATEWAY}`, `hermes_session_rt_${GATEWAY}`]

  const app = desktop({
    cookieLoginAllowed: false,
    jar: [cookie(names[0], 'live-at'), cookie(names[1], 'live-rt')],
    readsCookie: name => name.endsWith(`_${GATEWAY}`)
  })

  app.dropJarFromNetwork()

  await expect(app.mintTicket()).rejects.toMatchObject({ statusCode: 401 })
  expect(app.windows).toHaveLength(0)
  expect(app.sentCookieHeaders).toEqual([null])
})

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

test('a cookie another mount on the same host set is kept when a gateway under a path prefix refuses it', async () => {
  // The server at the root path set a `__Host-` cookie with Path=/; the gateway under /hermes is
  // sent it too, reads only its own `__Secure-` names and answers no_cookie.
  const app = desktop({
    jar: [secureCookie('__Host-hermes_session_rt', 'root-rt')],
    mount: '/hermes',
    origin: HTTPS_ORIGIN,
    readsCookie: name => name.startsWith('__Secure-')
  })

  app.mirror.recordFromJar(PARTITION, HTTPS_ORIGIN, app.jar.cookies)

  await expect(app.mintTicket()).rejects.toMatchObject({ statusCode: 401 })
  expect(app.sentCookieHeaders).toEqual(['__Host-hermes_session_rt=root-rt'])
  expect(jarNames(app)).toEqual(['__Host-hermes_session_rt'])
})

test('a cookie a sign-in replaced while its refusal was pending is kept', async () => {
  const app = desktop({
    jar: [cookie('hermes_session_at', 'old-at'), cookie('hermes_session_rt', 'old-rt')],
    readsCookie: () => false,
    // The retry showed the gate the old values; before its refusal arrives a sign-in sets new ones.
    whilePending: attempt => {
      if (attempt === 2) {
        app.jar.cookies.forEach(c => (c.value = c.value.replace('old', 'new')))
        app.mirror.recordFromJar(PARTITION, ORIGIN, app.jar.cookies)
      }
    }
  })

  await expect(app.mintTicket()).rejects.toMatchObject({ statusCode: 401 })

  expect(app.sentCookieHeaders).toEqual([null, 'hermes_session_at=old-at; hermes_session_rt=old-rt'])
  expect(app.jar.cookies.map(c => c.value)).toEqual(['new-at', 'new-rt'])
  expect(app.mirror.cookieHeaderFor(PARTITION, TICKET_URL)).toBe('hermes_session_at=new-at; hermes_session_rt=new-rt')
})

test('refused cookies are deleted from the jar that sent them, not from the one a later lookup returns', async () => {
  // The address now resolves to another connection's jar, which holds the same names.
  const later = fakeJar([cookie('hermes_session_rt', 'old-rt')])

  const app = desktop({
    jar: [cookie('hermes_session_rt', 'old-rt')],
    readsCookie: () => false,
    whilePending: () => app.lookUpJar(later)
  })

  app.mirror.recordFromJar(PARTITION, ORIGIN, app.jar.cookies)

  await expect(app.mintTicket()).rejects.toMatchObject({ statusCode: 401 })

  expect(app.sentCookieHeaders).toEqual(['hermes_session_rt=old-rt'])
  expect(later.cookies.map(c => c.name)).toEqual(['hermes_session_rt'])
  expect(jarNames(app)).toEqual([])
})

test('cookies of another gateway on a host the jar shares are kept when this gateway refuses them', async () => {
  // Gateway A (another port of this host, same legacy jar) is signed in under its own suffix. The
  // jar ignores the port, so gateway B is sent A's cookies too, reads only its own and answers no_cookie.
  const names = [`hermes_session_at_${GATEWAY}`, `hermes_session_rt_${GATEWAY}`]

  const app = desktop({
    hostShared: true,
    jar: [cookie(names[0], 'a-at'), cookie(names[1], 'a-rt')],
    readsCookie: name => name.endsWith('_fedcba9876543210')
  })

  await expect(app.mintTicket()).rejects.toMatchObject({ statusCode: 401 })

  expect(app.sentCookieHeaders).toEqual([null, `${names[0]}=a-at; ${names[1]}=a-rt`])
  expect(jarNames(app)).toEqual(names)
  expect(app.mirror.cookieHeaderFor(PARTITION, TICKET_URL)).toBe(`${names[0]}=a-at; ${names[1]}=a-rt`)
})

test("a sign-in that landed in another partition is retried with that partition's cookies", async () => {
  const fresh = [`hermes_session_at_${GATEWAY}`, `hermes_session_rt_${GATEWAY}`]
  // While the first attempt is pending the connection list changes: this address now rides
  // another partition, and the sign-in for the refusal lands there.
  const next = fakeJar([cookie(fresh[0], 'new-at'), cookie(fresh[1], 'new-rt')])

  const app = desktop({
    jar: [cookie('hermes_session_at', 'old-at'), cookie('hermes_session_rt', 'old-rt')],
    readsCookie: name => name.endsWith(`_${GATEWAY}`),
    whilePending: attempt => {
      if (attempt === 1) {
        app.lookUpJar(next, OTHER_PARTITION)
      }
    }
  })

  await expect(app.mintTicket()).resolves.toEqual({ ticket: 't-1' })

  // The retry showed the gateway the new partition's cookies, not the ones the old jar still holds.
  expect(app.sentCookieHeaders).toEqual([null, `${fresh[0]}=new-at; ${fresh[1]}=new-rt`])
  expect(app.mirror.cookieHeaderFor(PARTITION, TICKET_URL)).toBeNull()
  expect(jarNames(app)).toEqual(['hermes_session_at', 'hermes_session_rt'])
})

test('suppressed silent re-login keeps rejecting 401 without flooding the log (#178429)', async () => {
  const logs: string[] = []
  const jar = fakeJar([])
  const mirror = new RemoteSessionCookieStore()

  await expect(
    requestWithSessionCookieRecovery(
      TICKET_URL,
      {},
      {
        attempt: async () => {
          throw refusal('no_cookie')
        },
        hostShared: () => false,
        log: message => logs.push(message),
        login: async () => {
          throw new SilentLoginSuppressedError(Number.POSITIVE_INFINITY)
        },
        loginRunning: () => false,
        mirror,
        owner: () => ({ jar, partition: PARTITION })
      }
    )
  ).rejects.toMatchObject({ statusCode: 401 })

  expect(logs).toEqual([])
})
