// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { redactBrowserLogText } from './browser-client-log-redaction'
import {
  BROWSER_CLIENT_LOG_MAX_LINE_CHARS,
  BROWSER_CLIENT_LOG_MAX_LINES,
  BROWSER_CLIENT_LOG_MAX_TOTAL_CHARS,
  createBrowserClientLogs,
  disposeActiveBrowserClientLogs
} from './browser-client-logs'

function createFakeConsole() {
  const warn = vi.fn()
  const error = vi.fn()

  return {
    console: { error, warn } as Pick<Console, 'error' | 'warn'>,
    error,
    warn
  }
}

function createFakeWindow() {
  const target = new EventTarget()

  return {
    addEventListener: target.addEventListener.bind(target) as Window['addEventListener'],
    dispatchEvent: target.dispatchEvent.bind(target),
    removeEventListener: target.removeEventListener.bind(target) as Window['removeEventListener']
  }
}

afterEach(() => {
  disposeActiveBrowserClientLogs()
  vi.restoreAllMocks()
})

describe('redactBrowserLogText', () => {
  it('force-redacts tokens, tickets, headers, cookies, /api/ queries, vendor keys, and emails', () => {
    const secrets = [
      'bearer_secret_token_9876543210',
      'basic_user:pass_secret_9876543210',
      'hdr_session_secret_9876543210',
      'x_api_key_secret_9876543210',
      'cookie_sid_secret_9876543210',
      'set_cookie_secret_9876543210',
      'api_query_ticket_9876543210',
      'api_query_path_secret_9876543210',
      'launch_ticket_secret_9876543210',
      'ws_ticket_secret_9876543210',
      'enc_token_secret_9876543210',
      'dbl_ws_secret_9876543210',
      'sk-proj-secretkeyvalue1234567890',
      'ghp_SecretGitHubPat1234567890',
      'xoxb-1234567890-secret-slack-token',
      'eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig_secret_9876543210',
      'url_pass_secret_9876543210',
      'ssh_pass_secret_9876543210',
      'assign_api_key_9876543210',
      'alice@example.com'
    ]

    const sample = [
      `Authorization: Bearer ${secrets[0]}`,
      `Proxy-Authorization: Basic ${secrets[1]}`,
      `X-Hermes-Session-Token: ${secrets[2]}`,
      `{"x-api-key": "${secrets[3]}"}`,
      `Cookie: hermes_session=${secrets[4]}; theme=dark`,
      `Set-Cookie: hermes_session=${secrets[5]}; Path=/; HttpOnly`,
      `GET https://host.invalid/hermes/api/files/stream?ticket=${secrets[6]}&path=/home/${secrets[7]}`,
      `open https://host.invalid/webapp/launch#ticket=${secrets[8]}`,
      `ws://host.invalid/other?ws_ticket=${secrets[9]}&ok=1`,
      `https://outer.invalid/?next=%2Fx%3Ftoken%3D${secrets[10]}`,
      `https://outer.invalid/?r=x%2526ws_ticket%253D${secrets[11]}`,
      `keys: ${secrets[12]} ${secrets[13]} ${secrets[14]} ${secrets[15]}`,
      `https://alice:${secrets[16]}@proxy.invalid/path`,
      `ssh root@100.84.204.123:${secrets[17]}:22`,
      `api_key="${secrets[18]}"`,
      `reported by ${secrets[19]} (unit user@1000.service)`
    ].join('\n')

    const redacted = redactBrowserLogText(sample)

    for (const secret of secrets) {
      expect(redacted, `secret leaked: ${secret}`).not.toContain(secret)
    }

    // Preserves route names, benign query params outside /api/, and systemd units.
    expect(redacted).toContain('/hermes/api/files/stream?[REDACTED]')
    expect(redacted).toContain('&ok=1')
    expect(redacted).toContain('user@1000.service')
    // Redaction must be idempotent.
    expect(redactBrowserLogText(redacted)).toBe(redacted)
  })

  it('redacts multi-word unquoted assignments and headers without eating sibling fields', () => {
    const cases: Array<{ expected: string; input: string; leaks: string[] }> = [
      {
        expected: 'password: [REDACTED]',
        input: 'password: correct horse battery staple',
        leaks: ['correct', 'horse', 'battery', 'staple']
      },
      {
        expected: 'password: [REDACTED], status: 401',
        input: 'password: abc def ghi, status: 401',
        leaks: ['abc', 'def', 'ghi']
      },
      {
        expected: 'password: [REDACTED] token=[REDACTED] status=401',
        input: 'password: one two three token=four five six status=401',
        leaks: ['one', 'two', 'three', 'four', 'five', 'six']
      },
      {
        expected: 'password: [REDACTED]',
        input: 'password: true story secret',
        leaks: ['story', 'secret']
      },
      {
        expected: 'password: false, retries: 2',
        input: 'password: false, retries: 2',
        leaks: []
      },
      {
        expected: 'X-Hermes-Session-Token: [REDACTED], status: 502',
        input: 'X-Hermes-Session-Token: multi chunk secret, status: 502',
        leaks: ['multi', 'chunk', 'secret']
      },
      {
        expected: 'password: [REDACTED], status: 401',
        input: "password: don't-share-this, status: 401",
        leaks: ["don't", 'share', 'this']
      },
      {
        expected: 'password: [REDACTED] status=401',
        input: "password: can't stop won't stop status=401",
        leaks: ["can't", 'stop', "won't"]
      },
      {
        expected: 'X-API-Key: [REDACTED]; next=ok',
        input: "X-API-Key: don't-leak-this; next=ok",
        leaks: ["don't", 'leak', 'this']
      }
    ]

    for (const { expected, input, leaks } of cases) {
      const redacted = redactBrowserLogText(input)
      expect(redacted).toBe(expected)

      for (const piece of leaks) {
        expect(redacted).not.toContain(piece)
      }

      // Redaction must remain idempotent.
      expect(redactBrowserLogText(redacted)).toBe(redacted)
    }
  })

  it('redacts mixed-quote and unterminated quoted secrets without losing idempotency', () => {
    const cases: Array<{ expected: string; input: string; leaks: string[] }> = [
      {
        expected: 'password="[REDACTED]" status=200',
        input: 'password="don\'t-share-this" status=200',
        leaks: ["don't", 'share', 'this']
      },
      {
        expected: "password='[REDACTED]' status=200",
        input: 'password=\'say "secret" now\' status=200',
        leaks: ['say', 'secret', 'now']
      },
      {
        expected: 'X-API-Key: "[REDACTED]" status=401',
        input: 'X-API-Key: "don\'t-leak-header" status=401',
        leaks: ["don't", 'leak', 'header']
      },
      {
        expected: 'password="[REDACTED]"\nnext=ok',
        input: 'password="unterminated-secret-tail\nnext=ok',
        leaks: ['unterminated', 'secret', 'tail']
      },
      {
        expected: "X-Hermes-Session-Token: '[REDACTED]'",
        input: "X-Hermes-Session-Token: 'unterminated-session-token\\",
        leaks: ['unterminated', 'session', 'token']
      }
    ]

    for (const { expected, input, leaks } of cases) {
      const redacted = redactBrowserLogText(input)
      expect(redacted).toBe(expected)

      for (const piece of leaks) {
        expect(redacted).not.toContain(piece)
      }

      expect(redactBrowserLogText(redacted)).toBe(redacted)
    }
  })

  it('stays linear-time on 120,000-character non-matching inputs without freezing the main thread', () => {
    const inputs = [
      'a'.repeat(120_000),
      `${'a'.repeat(60_000)}@${'b'.repeat(60_000)}`,
      `${'/api'.repeat(30_000)} ?x=1`,
      `password: ${'a '.repeat(30_000)}`
    ]

    const started = performance.now()
    const outputs = inputs.map(input => redactBrowserLogText(input))
    const elapsedMs = performance.now() - started

    expect(outputs[0]).toBe(inputs[0])
    expect(outputs[1]).toBe(inputs[1])
    expect(outputs[2]).toBe(inputs[2])
    expect(outputs[3]).toBe('password: [REDACTED] ')
    expect(elapsedMs).toBeLessThan(500)
  })
})

describe('createBrowserClientLogs', () => {
  it('redacts multi-word and comma-containing secret values on serialized objects before storage while preserving non-secret siblings', () => {
    const fakeConsole = createFakeConsole()
    const fakeWindow = createFakeWindow()

    const logs = createBrowserClientLogs({
      targetConsole: fakeConsole.console,
      targetWindow: fakeWindow
    })

    fakeConsole.console.error('auth failed', {
      empty: { password: false, token: null },
      headers: {
        Authorization: 'Custom alpha beta',
        'X-Hermes-Session-Token': 'part1, part2'
      },
      host: 'localhost',
      nested: { apiKey: 'multi chunk, api key', enabled: true },
      password: 'correct horse, battery staple'
    })

    const line = logs.getLines().join('\n')

    for (const leaked of [
      'correct',
      'horse',
      'battery',
      'staple',
      'alpha',
      'beta',
      'part1',
      'part2',
      'multi',
      'chunk'
    ]) {
      expect(line, `secret token leaked: ${leaked}`).not.toContain(leaked)
    }

    expect(line).toContain('password: [REDACTED]')
    expect(line).toContain('Authorization: [REDACTED]')
    expect(line).toContain('X-Hermes-Session-Token: [REDACTED]')
    expect(line).toContain('apiKey: [REDACTED]')
    expect(line).toContain('host: localhost')
    expect(line).toContain('enabled: true')
    expect(line).toContain('password: false')
    expect(line).toContain('token: null')

    logs.dispose()
  })

  it('redacts sensitive header and credential tuples inside logged arrays', () => {
    const fakeConsole = createFakeConsole()
    const fakeWindow = createFakeWindow()

    const logs = createBrowserClientLogs({
      targetConsole: fakeConsole.console,
      targetWindow: fakeWindow
    })

    fakeConsole.console.error('request headers', [
      ['X-Hermes-Session-Token', 'tuple_sess_secret_98765'],
      ['Authorization', 'Bearer tuple_bearer_secret_54321'],
      ['password', 'correct horse battery staple'],
      ['Accept', 'application/json']
    ])

    const line = logs.getLines().join('\n')
    expect(line).not.toContain('tuple_sess_secret_98765')
    expect(line).not.toContain('tuple_bearer_secret_54321')
    expect(line).not.toContain('correct')
    expect(line).not.toContain('battery')
    expect(line).toContain('[X-Hermes-Session-Token, [REDACTED]]')
    expect(line).toContain('[Authorization, [REDACTED]]')
    expect(line).toContain('[password, [REDACTED]]')
    expect(line).toContain('[Accept, application/json]')

    logs.dispose()
  })

  it('applies console format substitutions before redaction while passing original arguments untouched to DevTools', () => {
    const fakeConsole = createFakeConsole()
    const fakeWindow = createFakeWindow()

    const logs = createBrowserClientLogs({
      targetConsole: fakeConsole.console,
      targetWindow: fakeWindow
    })

    const extra = { host: 'localhost' }
    fakeConsole.console.warn('X-Hermes-Session-Token: %s, status: %d', 'fmt_sess_secret_999', 502)
    fakeConsole.console.error('%c[auth]%c password=%s, 100%% done %o', 'color:red', '', 'fmt pass phrase', extra)

    // Original DevTools console receives untouched format template and argument references.
    expect(fakeConsole.warn).toHaveBeenCalledWith('X-Hermes-Session-Token: %s, status: %d', 'fmt_sess_secret_999', 502)
    expect(fakeConsole.error.mock.calls[0]?.[0]).toBe('%c[auth]%c password=%s, 100%% done %o')
    expect(fakeConsole.error.mock.calls[0]?.[4]).toBe(extra)

    const joined = logs.getLines().join('\n')
    expect(joined).toContain('X-Hermes-Session-Token: [REDACTED], status: 502')
    expect(joined).toContain('[auth] password=[REDACTED], 100% done {host: localhost}')
    expect(joined).not.toContain('fmt_sess_secret_999')
    expect(joined).not.toContain('fmt pass phrase')
    expect(joined).not.toContain('color:red')

    // If a multiline format template is truncated before a later placeholder, omit unconsumed arguments so
    // a credential whose label was cut off cannot leak bare on the last retained line.
    fakeConsole.console.warn(`${'x'.repeat(2_990)}\nshort\nX-Hermes-Session-Token: %s`, 'late_placeholder_secret_999')
    expect(logs.getLines().join('\n')).not.toContain('late_placeholder_secret_999')

    logs.dispose()
  })

  it('masks quoted secrets whose closing quote is cut off by argument or logLine input caps', () => {
    const fakeConsole = createFakeConsole()
    const fakeWindow = createFakeWindow()

    const logs = createBrowserClientLogs({
      targetConsole: fakeConsole.console,
      targetWindow: fakeWindow
    })

    // Exceeds MAX_ARG_CHARS * 3 (3,000), slicing off the closing quote before redaction.
    fakeConsole.console.error(`password="${'topsecret'.repeat(500)}"`)
    // Exceeds logLine's 6,000-char cap, slicing off the closing quote before redaction.
    logs.logLine(`X-API-Key: '${'capcutkey'.repeat(1_000)}'`)

    const joined = logs.getLines().join('\n')
    expect(joined).toContain('password="[REDACTED]"')
    expect(joined).toContain("X-API-Key: '[REDACTED]'")
    expect(joined).not.toContain('topsecret')
    expect(joined).not.toContain('capcutkey')

    logs.dispose()
  })
  it('enforces line-count, per-line, and total-size caps while redacting secrets before truncation', async () => {
    const fakeConsole = createFakeConsole()
    const fakeWindow = createFakeWindow()
    const moment = new Date(2026, 11, 6, 3, 4, 5, 67)

    const logs = createBrowserClientLogs({
      maxLineChars: 120,
      maxLines: 5,
      maxTotalChars: 420,
      now: () => moment,
      targetConsole: fakeConsole.console,
      targetWindow: fakeWindow
    })

    for (let i = 0; i < 10; i += 1) {
      fakeConsole.console.warn(`entry-${i}`)
    }

    const recent = await logs.bridge.getRecentLogs()
    expect(recent.path).toBe('')
    expect(recent.lines).toHaveLength(5)
    expect(recent.lines[0]).toContain('2026-12-06 03:04:05,067 [browser warn] entry-5')
    expect(recent.lines[4]).toContain('entry-9')

    // A secret straddling maxLineChars is redacted BEFORE the line is clamped.
    const prefix = 'x'.repeat(70)
    const straddlingSecret = 'sk-proj-straddlingSecretValue1234567890'
    fakeConsole.console.error(`${prefix} ${straddlingSecret}`)

    const afterOversize = logs.getLines()
    const lastLine = afterOversize[afterOversize.length - 1]
    expect(lastLine.length).toBeLessThanOrEqual(120)
    expect(lastLine).not.toContain('straddlingSecret')
    expect(lastLine).not.toContain('sk-proj-')

    // Total stored characters stay within maxTotalChars even across many max-length lines.
    for (let i = 0; i < 6; i += 1) {
      fakeConsole.console.warn(`fill-${i}-${'a'.repeat(200)}`)
    }

    const bounded = logs.getLines()
    const total = bounded.reduce((sum, line) => sum + line.length, 0)
    expect(total).toBeLessThanOrEqual(420)
    expect(bounded.length).toBeLessThanOrEqual(5)
    expect(BROWSER_CLIENT_LOG_MAX_LINES).toBe(500)
    expect(BROWSER_CLIENT_LOG_MAX_LINE_CHARS).toBe(2_000)
    expect(BROWSER_CLIENT_LOG_MAX_TOTAL_CHARS).toBe(128_000)

    logs.dispose()
  })

  it('guards against console re-entrancy, avoids invoking getters, and passes original arguments untouched to DevTools', () => {
    const fakeConsole = createFakeConsole()
    const fakeWindow = createFakeWindow()

    let reentered = false
    fakeConsole.warn.mockImplementation((first: unknown) => {
      // Simulate a downstream console hook calling console.warn re-entrantly.
      if (first === 'outer' && !reentered) {
        reentered = true
        fakeConsole.console.warn('nested-reentrant-warning')
      }
    })

    const logs = createBrowserClientLogs({
      targetConsole: fakeConsole.console,
      targetWindow: fakeWindow
    })

    let getterCalls = 0
    const accessorObject = {
      get label() {
        getterCalls += 1

        return 'side-effect-value'
      },
      get password() {
        getterCalls += 1

        return 'never-evaluated-secret'
      },
      plain: 'ok'
    }
    const accessorArray: unknown[] = []
    Object.defineProperty(accessorArray, 0, {
      enumerable: true,
      get() {
        getterCalls += 1

        return 'array-side-effect'
      }
    })

    const originalErr = new Error('original error with stack')
    fakeConsole.console.warn('outer', accessorObject, accessorArray)
    fakeConsole.console.error('boom', originalErr)

    expect(getterCalls).toBe(0)
    // Original DevTools console receives the exact untouched object and Error references.
    expect(fakeConsole.warn).toHaveBeenCalledTimes(2)
    expect(fakeConsole.warn.mock.calls[0]?.[0]).toBe('outer')
    expect(fakeConsole.warn.mock.calls[0]?.[1]).toBe(accessorObject)
    expect(fakeConsole.warn.mock.calls[0]?.[2]).toBe(accessorArray)
    expect(fakeConsole.warn.mock.calls[1]).toEqual(['nested-reentrant-warning'])
    expect(fakeConsole.error).toHaveBeenCalledTimes(1)
    expect(fakeConsole.error.mock.calls[0]?.[0]).toBe('boom')
    const receivedErr = fakeConsole.error.mock.calls[0]?.[1] as Error
    expect(receivedErr).toBe(originalErr)
    expect(receivedErr.stack).toContain('original error with stack')

    const joined = logs.getLines().join('\n')
    expect(joined).toContain('outer {label: [Getter], password: [REDACTED], plain: ok} [[Getter]]')
    expect(joined).toContain('original error with stack')
    expect(joined).not.toContain('nested-reentrant-warning')
    expect(joined).not.toContain('side-effect-value')
    expect(joined).not.toContain('never-evaluated-secret')

    // Capturing an Error with custom accessors on name/message/stack/cause must not invoke them.
    let errorGetterCalls = 0
    const customAccessorError = new Error('init')
    Object.defineProperties(customAccessorError, {
      cause: {
        configurable: true,
        get() {
          errorGetterCalls += 1

          return 'cause-side-effect'
        }
      },
      message: {
        configurable: true,
        get() {
          errorGetterCalls += 1

          return 'message-side-effect'
        }
      },
      name: {
        configurable: true,
        get() {
          errorGetterCalls += 1

          return 'NameSideEffect'
        }
      },
      stack: {
        configurable: true,
        get() {
          errorGetterCalls += 1

          return 'stack-side-effect'
        }
      }
    })
    const messageGetterOnlyError = new Error('init')
    Object.defineProperty(messageGetterOnlyError, 'message', {
      configurable: true,
      get() {
        errorGetterCalls += 1

        return 'v8-stack-triggered-message-getter'
      }
    })

    fakeConsole.console.error('custom-errs', customAccessorError, messageGetterOnlyError)
    expect(errorGetterCalls).toBe(0)
    const afterErrors = logs.getLines().join('\n')
    expect(afterErrors).not.toContain('side-effect')
    expect(afterErrors).not.toContain('v8-stack-triggered-message-getter')

    // DOMException exposes name and message via built-in prototype accessors; preserve both
    // without invoking custom instance overrides.
    const domErr = new DOMException('Clipboard write blocked', 'NotAllowedError')
    const domErrWithOverride = new DOMException('Storage denied', 'SecurityError')
    Object.defineProperty(domErrWithOverride, 'message', {
      configurable: true,
      get() {
        errorGetterCalls += 1

        return 'dom-override-side-effect'
      }
    })
    class SubclassedDomException extends DOMException {
      override get message(): string {
        errorGetterCalls += 1

        return 'dom-subclass-side-effect'
      }
    }
    const domSubclassErr = new SubclassedDomException('Quota blocked', 'QuotaExceededError')

    fakeConsole.console.error('dom-errs', domErr, domErrWithOverride, domSubclassErr)
    expect(errorGetterCalls).toBe(0)
    const afterDom = logs.getLines().join('\n')
    expect(afterDom).toContain('NotAllowedError: Clipboard write blocked')
    expect(afterDom).toContain('SecurityError: Storage denied')
    expect(afterDom).toContain('QuotaExceededError: Quota blocked')
    expect(afterDom).not.toContain('dom-override-side-effect')
    expect(afterDom).not.toContain('dom-subclass-side-effect')

    logs.dispose()
  })

  it('handles circular objects, throwing getters, and throwing descriptor traps without breaking console output', () => {
    const fakeConsole = createFakeConsole()
    const fakeWindow = createFakeWindow()

    const logs = createBrowserClientLogs({
      targetConsole: fakeConsole.console,
      targetWindow: fakeWindow
    })

    const circular: Record<string, unknown> = { ok: true }
    circular.self = circular
    Object.defineProperty(circular, 'bad', {
      enumerable: true,
      get() {
        throw new Error('getter exploded')
      }
    })
    const hostileProxy = new Proxy(
      { broken: 1, safe: 'yes' },
      {
        getOwnPropertyDescriptor(target, prop) {
          if (prop === 'broken') {
            throw new Error('descriptor trap exploded')
          }

          return Reflect.getOwnPropertyDescriptor(target, prop)
        }
      }
    )

    expect(() => fakeConsole.console.warn('circ', circular, hostileProxy)).not.toThrow()
    expect(fakeConsole.warn).toHaveBeenCalledTimes(1)
    expect(fakeConsole.warn.mock.calls[0]?.[0]).toBe('circ')
    expect(fakeConsole.warn.mock.calls[0]?.[1]).toBe(circular)
    expect(fakeConsole.warn.mock.calls[0]?.[2]).toBe(hostileProxy)
    const joined = logs.getLines().join('\n')
    expect(joined).toContain('[Circular]')
    expect(joined).toContain('bad: [Getter]')
    expect(joined).toContain('broken: [unreadable]')
    expect(joined).toContain('safe: yes')

    // Large objects stop inspecting descriptors at MAX_OBJECT_KEYS (even when followed by many
    // non-enumerable properties), and buffers/typed arrays use fixed labels without invoking getters.
    let descriptorReads = 0
    const wideTarget: Record<string, number> = {}

    for (let i = 0; i < 20; i += 1) {
      wideTarget[`k${i}`] = i
    }

    for (let i = 0; i < 40; i += 1) {
      Object.defineProperty(wideTarget, `hidden${i}`, { enumerable: false, value: i })
    }

    const countedProxy = new Proxy(wideTarget, {
      getOwnPropertyDescriptor(target, prop) {
        descriptorReads += 1

        return Reflect.getOwnPropertyDescriptor(target, prop)
      }
    })

    let binaryGetterCalls = 0
    const bigTypedArray = new Uint8Array(200_000)
    Object.defineProperties(bigTypedArray, {
      byteLength: {
        configurable: true,
        get() {
          binaryGetterCalls += 1

          return 999
        }
      },
      [Symbol.toStringTag]: {
        configurable: true,
        get() {
          binaryGetterCalls += 1

          return 'SideEffectTag'
        }
      }
    })
    const buf = new ArrayBuffer(16)
    Object.defineProperty(buf, 'byteLength', {
      configurable: true,
      get() {
        binaryGetterCalls += 1

        return 999
      }
    })

    const started = performance.now()
    fakeConsole.console.warn('wide', countedProxy, bigTypedArray, buf)
    const elapsedMs = performance.now() - started

    expect(descriptorReads).toBe(20)
    expect(binaryGetterCalls).toBe(0)
    expect(elapsedMs).toBeLessThan(200)
    const wideLine = logs.getLines()[logs.getLines().length - 1]
    expect(wideLine).toContain('…}')
    expect(wideLine).toContain('[ArrayBufferView]')
    expect(wideLine).toContain('[ArrayBuffer]')

    logs.dispose()
  })

  it('captures window error, unhandledrejection, logLine, and reportRendererError with zero storage or network I/O', () => {
    const fakeConsole = createFakeConsole()
    const fakeWindow = createFakeWindow()
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(() => Promise.reject(new Error('no network')))
    const setItemSpy = vi.spyOn(Storage.prototype, 'setItem')

    const logs = createBrowserClientLogs({
      targetConsole: fakeConsole.console,
      targetWindow: fakeWindow
    })

    const errEvent = new ErrorEvent('error', {
      colno: 14,
      error: new TypeError('cannot read /api/sessions?token=err_tok_secret_12345'),
      filename: 'https://host.invalid/assets/app.js',
      lineno: 88,
      message: 'Uncaught TypeError'
    })
    fakeWindow.dispatchEvent(errEvent)

    const rejectionEvent = new Event('unhandledrejection') as PromiseRejectionEvent
    Object.defineProperty(rejectionEvent, 'reason', {
      value: new Error('WS closed: Bearer rej_bearer_secret_67890')
    })
    fakeWindow.dispatchEvent(rejectionEvent)

    logs.logLine('[boot] gateway.open +15ms (90ms) ticket=boot_ticket_secret_111')
    logs.reportRendererError({
      boundary: 'root',
      componentStack: 'at Root\n  at App',
      label: 'main',
      message: 'render crash X-Hermes-Session-Token: crash_hdr_secret_222'
    })

    const joined = logs.getLines().join('\n')
    expect(joined).toContain('[browser uncaught]')
    expect(joined).toContain('/api/sessions?[REDACTED]')
    expect(joined).toContain('[browser rejection]')
    expect(joined).toContain('WS closed: Bearer [REDACTED]')
    expect(joined).toContain('[boot] gateway.open')
    expect(joined).toContain('[renderer crash:main] [error-boundary:root]')
    expect(joined).not.toContain('err_tok_secret_12345')
    expect(joined).not.toContain('rej_bearer_secret_67890')
    expect(joined).not.toContain('boot_ticket_secret_111')
    expect(joined).not.toContain('crash_hdr_secret_222')

    expect(fetchSpy).not.toHaveBeenCalled()
    expect(setItemSpy).not.toHaveBeenCalled()

    // dispose() restores original console methods and stops capturing window events.
    logs.dispose()
    expect(fakeConsole.console.warn).toBe(fakeConsole.warn)
    expect(fakeConsole.console.error).toBe(fakeConsole.error)

    const countBefore = logs.getLines().length
    fakeConsole.console.warn('after-dispose')
    fakeWindow.dispatchEvent(new ErrorEvent('error', { message: 'after-dispose-error' }))
    expect(logs.getLines().length).toBe(countBefore)
  })
})
