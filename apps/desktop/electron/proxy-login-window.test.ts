import { runInNewContext } from 'node:vm'

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'

import {
  isProxyGatewayRoot,
  parseProxySessionToken,
  PROXY_SESSION_TOKEN_SCRIPT,
  ProxyLoginCancelledError,
  type ProxyLoginWindowLike,
  proxyTokenFromLoginOutcome,
  startProxyLoginWindow
} from './proxy-login-window'

const GATEWAY = 'https://gw.example'

function makeSessionStorage(entries: Record<string, string> = {}) {
  const keys = Object.keys(entries)

  return {
    get length() {
      return keys.length
    },
    key: (index: number) => keys[index] ?? null,
    getItem: (key: string) => entries[key] ?? null
  }
}

function fakeWindow() {
  const closed: Array<() => void> = []
  const webListeners = new Map<string, Array<(...args: any[]) => void>>()

  const state = {
    destroyed: false,
    destroyedCount: 0,
    executeCalls: [] as Array<{ code: string; userGesture?: boolean }>,
    executeError: null as Error | null,
    loadedUrl: '',
    loadOptions: undefined as unknown,
    loading: false,
    token: '',
    url: ''
  }

  const loadURL = (url: string, options?: unknown) => {
    state.loadedUrl = url
    state.loadOptions = options
    state.url = url
    state.loading = false

    return Promise.resolve()
  }

  const close = () => {
    state.destroyed = true

    for (const listener of closed.splice(0)) {
      listener()
    }
  }

  const win: ProxyLoginWindowLike = {
    destroy: () => {
      state.destroyed = true
      state.destroyedCount += 1
      close()
    },
    isDestroyed: () => state.destroyed,
    loadURL,
    on: (_event, listener) => {
      closed.push(listener)
    },
    webContents: {
      on: (event, listener) => {
        const list = webListeners.get(event) ?? []
        list.push(listener)
        webListeners.set(event, list)
      },
      executeJavaScript: async (code, userGesture) => {
        state.executeCalls.push({ code, userGesture })

        if (state.executeError) {
          throw state.executeError
        }

        return state.token
      },
      getURL: () => state.url,
      isLoading: () => state.loading
    }
  }

  return {
    close,
    emit: (event: string, ...args: any[]) => {
      for (const listener of [...(webListeners.get(event) ?? [])]) {
        listener(...args)
      }
    },
    state,
    win
  }
}

function harness(options: { token?: string } = {}) {
  const windows: Array<ReturnType<typeof fakeWindow>> = []
  const created: Array<{ session: string; title: string }> = []
  const verifyAuthenticated = vi.fn(async () => true)

  const deps = {
    createWindow: (opts: { session: string; title: string }) => {
      const handle = fakeWindow()
      handle.state.token = options.token ?? ''
      windows.push(handle)
      created.push(opts)

      return handle.win
    },
    verifyAuthenticated,
    loadOptionsFor: vi.fn(() => ({ extraHeaders: 'X-Test: 1' })),
    log: vi.fn(),
    onLanded: vi.fn(),
    onWindowCreated: vi.fn(),
    isExpectedNavigationAbort: () => false,
    pollMs: 100
  }

  const start = () => startProxyLoginWindow({ baseUrl: GATEWAY, session: 'jar', title: 'Sign in to Hermes' }, deps)

  return { created, deps, start, verifyAuthenticated, windows }
}

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('proxy login helpers', () => {
  test('isProxyGatewayRoot accepts same-origin URLs under the gateway base path', () => {
    expect(isProxyGatewayRoot(`${GATEWAY}/`, GATEWAY)).toBe(true)
    expect(isProxyGatewayRoot(`${GATEWAY}/?next=%2Fchat`, GATEWAY)).toBe(true)
    expect(isProxyGatewayRoot(`${GATEWAY}/sessions`, GATEWAY)).toBe(true)
    expect(isProxyGatewayRoot('https://gw.example/hermes/', 'https://gw.example/hermes')).toBe(true)
    expect(isProxyGatewayRoot('https://gw.example/hermes?tab=1', 'https://gw.example/hermes')).toBe(true)
    expect(isProxyGatewayRoot('https://gw.example/hermes/sessions/abc', 'https://gw.example/hermes')).toBe(true)

    expect(isProxyGatewayRoot('https://gw.example/hermes/login', GATEWAY)).toBe(true)
    expect(isProxyGatewayRoot('https://gw.example/login', 'https://gw.example/hermes')).toBe(false)
    expect(isProxyGatewayRoot('https://gw.example/hermes-other', 'https://gw.example/hermes')).toBe(false)
    expect(isProxyGatewayRoot('https://identity.example/hermes/sessions', 'https://gw.example/hermes')).toBe(false)
    expect(isProxyGatewayRoot('https://identity.example/', GATEWAY)).toBe(false)
    expect(isProxyGatewayRoot('https://gw.example/hermes/', GATEWAY)).toBe(true)
    expect(isProxyGatewayRoot('not a url', GATEWAY)).toBe(false)
    expect(isProxyGatewayRoot(`${GATEWAY}/`, 'not a url')).toBe(false)
  })

  test('parseProxySessionToken trims strings and rejects non-strings', () => {
    expect(parseProxySessionToken('  token-1  ')).toBe('token-1')
    expect(parseProxySessionToken('   ')).toBe('')
    expect(parseProxySessionToken(undefined)).toBe('')
    expect(parseProxySessionToken(42)).toBe('')
    expect(parseProxySessionToken({ token: 'x' })).toBe('')
  })

  test('the injected script reads the window token before a launch-session slot', () => {
    const windowToken = runInNewContext(PROXY_SESSION_TOKEN_SCRIPT, {
      sessionStorage: makeSessionStorage({ 'hermes.webapp.session.v1:["https://gw.example",""]': 'stored-token' }),
      window: { __HERMES_SESSION_TOKEN__: 'window-token' }
    })
    expect(windowToken).toBe('window-token')

    const storageToken = runInNewContext(PROXY_SESSION_TOKEN_SCRIPT, {
      sessionStorage: makeSessionStorage({
        'other-key': 'ignored',
        'hermes.webapp.session.v1:["https://gw.example",""]': 'stored-token'
      }),
      window: {}
    })
    expect(storageToken).toBe('stored-token')

    expect(runInNewContext(PROXY_SESSION_TOKEN_SCRIPT, { sessionStorage: makeSessionStorage(), window: {} })).toBe('')
    expect(runInNewContext(PROXY_SESSION_TOKEN_SCRIPT, { sessionStorage: null, window: {} })).toBe('')
  })

  test('maps login outcomes to token persistence decisions', () => {
    expect(proxyTokenFromLoginOutcome({})).toBeNull()
    expect(proxyTokenFromLoginOutcome({ sessionToken: 'captured' })).toBe('captured')
    expect(proxyTokenFromLoginOutcome({ sessionTokenReadFailed: true })).toBeUndefined()
  })
})

describe('startProxyLoginWindow', () => {
  test('loads the gateway root, polls until authenticated, captures the token, and tears down', async () => {
    const h = harness({ token: 'webapp-token' })
    let calls = 0

    h.verifyAuthenticated.mockImplementation(async () => {
      calls += 1

      return calls >= 2
    })

    const { result } = h.start()

    expect(h.created).toEqual([{ session: 'jar', title: 'Sign in to Hermes' }])
    expect(h.windows[0].state.loadedUrl).toBe(`${GATEWAY}/`)
    expect(h.windows[0].state.loadOptions).toEqual({ extraHeaders: 'X-Test: 1' })

    h.windows[0].emit('did-finish-load')
    await vi.advanceTimersByTimeAsync(0)
    expect(h.verifyAuthenticated).toHaveBeenCalledTimes(1)
    expect(h.windows[0].state.destroyed).toBe(false)

    await vi.advanceTimersByTimeAsync(100)
    await expect(result).resolves.toEqual({ baseUrl: GATEWAY, ok: true, sessionToken: 'webapp-token' })

    expect(h.verifyAuthenticated).toHaveBeenCalledTimes(2)
    expect(h.deps.onLanded).toHaveBeenCalledTimes(1)
    expect(h.deps.onWindowCreated).toHaveBeenCalledWith(h.windows[0].win)
    expect(h.windows[0].state.destroyed).toBe(true)
    expect(h.windows[0].state.executeCalls).toEqual([{ code: PROXY_SESSION_TOKEN_SCRIPT, userGesture: true }])
    expect(h.deps.log).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })

  test('omits sessionToken when the page carries none', async () => {
    const h = harness()

    const { result } = h.start()
    h.windows[0].emit('did-finish-load')
    await vi.advanceTimersByTimeAsync(0)

    await expect(result).resolves.toEqual({ baseUrl: GATEWAY, ok: true })
    expect(h.windows[0].state.destroyed).toBe(true)
  })

  test('marks the outcome when reading the page token fails', async () => {
    const h = harness({ token: 'unreadable' })
    const { result } = h.start()
    h.windows[0].state.executeError = new Error('executeJavaScript failed')
    h.windows[0].emit('did-finish-load')
    await vi.advanceTimersByTimeAsync(0)

    await expect(result).resolves.toEqual({ baseUrl: GATEWAY, ok: true, sessionTokenReadFailed: true })
    expect(h.deps.log).toHaveBeenCalledWith(expect.stringMatching(/could not read the Webapp session token/))
  })

  test('waits while the window is on an IdP page or still loading', async () => {
    const h = harness()
    const { result } = h.start()

    h.windows[0].state.url = 'https://idp.example/login'
    h.windows[0].emit('did-finish-load')
    await vi.advanceTimersByTimeAsync(300)
    expect(h.verifyAuthenticated).not.toHaveBeenCalled()

    h.windows[0].state.url = `${GATEWAY}/`
    h.windows[0].state.loading = true
    h.windows[0].emit('did-navigate')
    h.windows[0].emit('did-finish-load')
    await vi.advanceTimersByTimeAsync(300)
    expect(h.verifyAuthenticated).not.toHaveBeenCalled()

    h.windows[0].state.loading = false
    await vi.advanceTimersByTimeAsync(100)
    await expect(result).resolves.toEqual({ baseUrl: GATEWAY, ok: true })
  })

  test('closing the window before authentication rejects as cancelled and clears the poll timer', async () => {
    const h = harness()

    h.verifyAuthenticated.mockResolvedValue(false)

    const { result } = h.start()
    const outcome = result.catch(error => error)
    h.windows[0].emit('did-finish-load')
    await vi.advanceTimersByTimeAsync(200)

    h.windows[0].close()

    const error = await outcome

    expect(error).toBeInstanceOf(ProxyLoginCancelledError)
    expect(error).toMatchObject({ cancelled: true, message: 'Login window closed before authentication completed.' })
    expect(h.windows[0].state.destroyed).toBe(true)
    expect(vi.getTimerCount()).toBe(0)
  })

  test('a fatal load error rejects and destroys the window', async () => {
    const windows: Array<ReturnType<typeof fakeWindow>> = []
    const failure = new Error('net::ERR_NAME_NOT_RESOLVED')
    const deps = {
      createWindow: () => {
        const handle = fakeWindow()
        handle.win.loadURL = async () => {
          throw failure
        }
        handle.state.destroyed = false
        windows.push(handle)

        return handle.win
      },
      verifyAuthenticated: vi.fn(async () => true),
      loadOptionsFor: () => ({}),
      log: vi.fn(),
      onLanded: vi.fn(),
      isExpectedNavigationAbort: () => false,
      pollMs: 100
    }

    const { result } = startProxyLoginWindow({ baseUrl: GATEWAY, session: 'jar', title: 'Sign in' }, deps)

    await expect(result).rejects.toBe(failure)
    expect(windows[0].state.destroyed).toBe(true)
    expect(deps.log).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })

  test('an expected navigation abort is not fatal and authentication can still settle', async () => {
    const windows: Array<ReturnType<typeof fakeWindow>> = []
    const deps = {
      createWindow: () => {
        const handle = fakeWindow()
        handle.win.loadURL = async url => {
          handle.state.loadedUrl = url
          handle.state.url = url

          throw Object.assign(new Error('ERR_ABORTED (-3)'), { code: -3 })
        }
        windows.push(handle)

        return handle.win
      },
      verifyAuthenticated: vi.fn(async () => true),
      loadOptionsFor: () => ({}),
      log: vi.fn(),
      onLanded: vi.fn(),
      isExpectedNavigationAbort: (error: unknown) => Boolean(error && typeof error === 'object' && 'code' in error),
      pollMs: 100
    }

    const { result } = startProxyLoginWindow({ baseUrl: GATEWAY, session: 'jar', title: 'Sign in' }, deps)

    await vi.advanceTimersByTimeAsync(0)
    await expect(result).resolves.toEqual({ baseUrl: GATEWAY, ok: true })
    expect(windows[0].state.destroyed).toBe(true)
  })

  test('a mirror-capture failure is logged but the login still settles', async () => {
    const h = harness()
    h.deps.onLanded.mockRejectedValue(new Error('jar read failed'))

    const { result } = h.start()
    h.windows[0].emit('did-finish-load')
    await vi.advanceTimersByTimeAsync(0)

    await expect(result).resolves.toEqual({ baseUrl: GATEWAY, ok: true })
    expect(h.deps.log).toHaveBeenCalledWith(expect.stringMatching(/cookie mirror capture failed/))
  })

  test('settles when an SPA dashboard redirects the login window to /sessions during load', async () => {
    const h = harness({ token: 'spa-token' })
    const { result } = h.start()

    h.windows[0].state.url = `${GATEWAY}/sessions`
    h.windows[0].emit('did-finish-load')
    await vi.advanceTimersByTimeAsync(0)

    await expect(result).resolves.toEqual({ baseUrl: GATEWAY, ok: true, sessionToken: 'spa-token' })
    expect(h.verifyAuthenticated).toHaveBeenCalledTimes(1)
  })

  test('re-checks authentication on an in-page navigation', async () => {
    const h = harness()
    h.verifyAuthenticated.mockResolvedValueOnce(false).mockResolvedValueOnce(true)
    const { result } = h.start()

    h.windows[0].state.url = `${GATEWAY}/sessions`
    h.windows[0].emit('did-finish-load')
    await vi.advanceTimersByTimeAsync(0)
    expect(h.windows[0].state.destroyed).toBe(false)

    h.windows[0].state.url = `${GATEWAY}/sessions/42`
    h.windows[0].emit('did-navigate-in-page')
    await vi.advanceTimersByTimeAsync(0)

    await expect(result).resolves.toEqual({ baseUrl: GATEWAY, ok: true })
    expect(h.verifyAuthenticated).toHaveBeenCalledTimes(2)
  })

  test('waits on out-of-base-path and IdP-origin URLs and settles once back under the base path', async () => {
    const windows: Array<ReturnType<typeof fakeWindow>> = []
    const verifyAuthenticated = vi.fn(async () => true)
    const deps = {
      createWindow: () => {
        const handle = fakeWindow()
        windows.push(handle)

        return handle.win
      },
      verifyAuthenticated,
      loadOptionsFor: () => ({}),
      log: vi.fn(),
      onLanded: vi.fn(),
      isExpectedNavigationAbort: () => false,
      pollMs: 100
    }
    const { result } = startProxyLoginWindow(
      { baseUrl: 'https://gw.example/hermes', session: 'jar', title: 'Sign in' },
      deps
    )

    windows[0].state.url = 'https://gw.example/login'
    windows[0].emit('did-finish-load')
    windows[0].state.url = 'https://idp.example/hermes/sessions'
    windows[0].emit('did-navigate-in-page')
    await vi.advanceTimersByTimeAsync(200)
    expect(verifyAuthenticated).not.toHaveBeenCalled()
    expect(windows[0].state.destroyed).toBe(false)

    windows[0].state.url = 'https://gw.example/hermes/sessions'
    windows[0].emit('did-navigate-in-page')
    await vi.advanceTimersByTimeAsync(0)

    await expect(result).resolves.toEqual({ baseUrl: 'https://gw.example/hermes', ok: true })
    expect(verifyAuthenticated).toHaveBeenCalledTimes(1)
  })
})
