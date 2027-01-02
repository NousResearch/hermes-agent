import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { OauthLoginFlights, SilentLoginSuppressedError } from './oauth-login-flights'
import { type OauthLoginWindowLike, startOauthLoginWindow } from './oauth-login-window'
import { adoptShellPreference } from './shell-wording'
import { SHELL_CHOICE_KEY } from './window-chrome'

const GATEWAY = 'https://fedora.example.ts.net'

/** A login window double that records visibility and lets a test fire events. */
function fakeWindow() {
  const closed: Array<() => void> = []
  const crashes: Array<() => void> = []
  const navigations: Array<(event: unknown, url: string) => void> = []

  const state = { destroyed: false, focused: 0, loaded: '', shown: false, visible: false }

  const win: OauthLoginWindowLike = {
    destroy: () => {
      state.destroyed = true
    },
    focus: () => {
      state.focused += 1
    },
    isDestroyed: () => state.destroyed,
    isVisible: () => state.visible,
    loadURL: async url => {
      state.loaded = url
    },
    on: (_event, listener) => closed.push(listener),
    show: () => {
      state.shown = true
      state.visible = true
    },
    webContents: {
      on: (event, listener) => {
        if (event === 'did-navigate') {
          navigations.push(listener)
        } else if (event === 'render-process-gone') {
          crashes.push(listener)
        }
      }
    }
  }

  return {
    close: () => closed.forEach(listener => listener()),
    crash: () => crashes.forEach(listener => listener()),
    navigate: (url = `${GATEWAY}/`) => navigations.forEach(listener => listener({}, url)),
    state,
    win
  }
}

function harness(cookie = { present: false }) {
  const windows: Array<ReturnType<typeof fakeWindow>> = []
  const created: Array<{ show: boolean; title: string }> = []

  const deps = {
    createWindow: (options: { session: string; show: boolean; title: string }) => {
      const handle = fakeWindow()
      handle.state.visible = options.show
      windows.push(handle)
      created.push({ show: options.show, title: options.title })

      return handle.win
    },
    hasSessionCookie: async () => cookie.present,
    isExpectedNavigationAbort: () => false,
    loadOptionsFor: () => ({}),
    log: () => {},
    onLanded: vi.fn()
  }

  const start = (request: { silent: boolean; background: boolean }) =>
    startOauthLoginWindow({ baseUrl: GATEWAY, session: 'jar', ...request }, deps)

  return { cookie, created, deps, start, windows }
}

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
  adoptShellPreference(null)
})

test.each([true, false])('renderer death stops sign-in polling (background=%s)', async background => {
  const h = harness()
  const attempt = h.start({ silent: background, background })
  h.windows[0].crash()
  expect(h.windows[0].state.destroyed).toBe(true)
  expect(vi.getTimerCount()).toBe(0)
  await expect(attempt.result).rejects.toThrow(/sign-in window/i)
  expect(h.deps.onLanded).not.toHaveBeenCalled()
})

test('an unattended sign-in never shows its window and gives up after the deadline', async () => {
  const h = harness()
  const attempt = h.start({ silent: true, background: true })
  const outcome = attempt.result.catch(error => error)

  expect(h.created).toEqual([{ show: false, title: 'Connecting to Hermes Cloud agent…' }])
  expect(h.windows[0].state.loaded).toBe(`${GATEWAY}/`)

  // Past the 2.5s reveal point a foreground silent window would have shown.
  await vi.advanceTimersByTimeAsync(11_999)
  expect(h.windows[0].state.shown).toBe(false)

  await vi.advanceTimersByTimeAsync(1)
  expect(await outcome).toBeInstanceOf(Error)
  expect(h.windows[0].state).toMatchObject({ destroyed: true, shown: false })
})

test('an unattended attempt that lands on the gateway chooser stops at once', async () => {
  const h = harness()
  const attempt = h.start({ silent: true, background: true })

  h.windows[0].navigate(`${GATEWAY}/login?next=%2F`)
  await expect(attempt.result).rejects.toThrow(/sign-in required/)
  expect(h.windows[0].state).toMatchObject({ destroyed: true, shown: false })
})

test('a revealed attempt stays open on the chooser for the user', async () => {
  const h = harness()
  const attempt = h.start({ silent: true, background: true })
  let settled = false

  void attempt.result.then(
    () => (settled = true),
    () => (settled = true)
  )
  attempt.reveal()
  h.windows[0].navigate(`${GATEWAY}/login`)
  await vi.advanceTimersByTimeAsync(1_000)
  expect(settled).toBe(false)
})

test('a click that joins while the chooser check is pending keeps its window', async () => {
  const h = harness()

  let resolveCookie: (present: boolean) => void = () => {}

  h.deps.hasSessionCookie = () =>
    new Promise<boolean>(resolve => {
      resolveCookie = resolve
    })

  const attempt = h.start({ silent: true, background: true })
  let outcome = 'pending'

  void attempt.result.then(
    () => (outcome = 'resolved'),
    error => (outcome = `rejected: ${error.message}`)
  )

  h.windows[0].navigate(`${GATEWAY}/login`)
  attempt.reveal()
  resolveCookie(false)
  await vi.advanceTimersByTimeAsync(0)

  expect(h.windows[0].state).toMatchObject({ destroyed: false, shown: true })
  expect(outcome).toBe('pending')
})

test('a foreground silent sign-in reveals itself when auto-SSO does not finish', async () => {
  const h = harness()

  h.start({ silent: true, background: false })
  expect(h.created[0].show).toBe(false)

  await vi.advanceTimersByTimeAsync(2_500)
  expect(h.windows[0].state.shown).toBe(true)
})

test('an interactive sign-in opens visible on the provider chooser', () => {
  adoptShellPreference({ [SHELL_CHOICE_KEY]: 'false' })
  const h = harness()

  h.start({ silent: false, background: false })
  expect(h.created).toEqual([{ show: true, title: 'Sign in to Hermes gateway' }])
  expect(h.windows[0].state.loaded).toBe(`${GATEWAY}/login`)
})

test('reveal promotes a hidden attempt and lifts its unattended deadline', async () => {
  const h = harness()
  const attempt = h.start({ silent: true, background: true })
  let settled = false

  void attempt.result.then(
    () => (settled = true),
    () => (settled = true)
  )

  attempt.reveal()
  expect(h.windows[0].state).toMatchObject({ focused: 1, shown: true })

  await vi.advanceTimersByTimeAsync(60_000)
  expect(settled).toBe(false)

  h.cookie.present = true
  h.windows[0].navigate()
  await expect(attempt.result).resolves.toEqual({ baseUrl: GATEWAY, ok: true })
  expect(h.deps.onLanded).toHaveBeenCalledTimes(1)
})

test('closing the window rejects the attempt', async () => {
  const h = harness()
  const attempt = h.start({ silent: false, background: false })

  h.windows[0].close()
  await expect(attempt.result).rejects.toThrow(/closed before authentication/)
})

test('overnight burst: ten refused requests open one hidden window and none is ever shown', async () => {
  const h = harness()
  const flights = new OauthLoginFlights({ joinTimeoutMs: 15_000 })
  const key = `jar ${GATEWAY}`

  const burst = Array.from({ length: 10 }, () =>
    flights.run(key, 'background', () => h.start({ silent: true, background: true })).catch(error => error)
  )

  await vi.advanceTimersByTimeAsync(12_000)
  const outcomes = await Promise.all(burst)

  expect(outcomes.every(outcome => outcome instanceof Error)).toBe(true)
  expect(h.windows).toHaveLength(1)
  expect(h.windows[0].state.shown).toBe(false)

  // The next poll right after is held by the backoff instead of opening another.
  await expect(flights.run(key, 'background', () => h.start({ silent: true, background: true }))).rejects.toThrow(
    /held/
  )
  expect(h.windows).toHaveLength(1)

  // The user then clicks Sign in: one visible window, never held.
  void flights.run(key, 'foreground', () => h.start({ silent: false, background: false }))
  expect(h.windows).toHaveLength(2)
  expect(h.windows[1].state.visible).toBe(true)
})

test("hidden sign-ins that keep ending on a provider's login page spread out instead of one a minute", async () => {
  const h = harness()
  const flights = new OauthLoginFlights()

  // An hour of a signed-out machine being polled every few seconds.
  for (let elapsed = 0; elapsed < 60 * 60_000; elapsed += 13_000) {
    const opened = h.windows.length

    const attempt = flights
      .run('jar', 'background', () => h.start({ silent: true, background: true }))
      .catch(error => error)

    if (h.windows.length > opened) {
      h.windows[opened].navigate('https://portal.example.test/oauth/authorize')
    }

    await vi.advanceTimersByTimeAsync(13_000)
    expect(await attempt).toBeInstanceOf(Error)
  }

  expect(h.windows.length).toBeLessThanOrEqual(12)
  expect(h.windows.length).toBeGreaterThan(5)

  // The user's own click is never held back.
  await expect(flights.run('jar', 'background', () => h.start({ silent: true, background: true }))).rejects.toThrow(
    SilentLoginSuppressedError
  )
  const opened = h.windows.length
  const click = flights.run('jar', 'foreground', () => h.start({ silent: false, background: false }))
  expect(h.windows).toHaveLength(opened + 1)
  h.cookie.present = true
  h.windows[opened].navigate()
  await expect(click).resolves.toMatchObject({ ok: true })
})
