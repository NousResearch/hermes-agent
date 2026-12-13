// @vitest-environment jsdom
import type { AppendMessage } from '@assistant-ui/react'
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'
import { errorCardActions } from '@/lib/error-surface'

import {
  acquireSubmitInFlight,
  appendText,
  base64FromDataUrl,
  clearSessionRecentlyInterrupted,
  clearSubmitInFlight,
  failedTurnRetryAllowed,
  friendlyRemoteAttachError,
  type GatewayRequest,
  imageFilenameFromPath,
  inlineErrorMessage,
  isAdmittedFailedTurn,
  isFailedUserTurn,
  isSessionBusyError,
  isSessionIdCandidate,
  isSessionNotFoundError,
  isSessionRecentlyInterrupted,
  isSubmitInFlight,
  isTargetSessionBusy,
  markSessionRecentlyInterrupted,
  ownershipErrorSurface,
  readFileDataUrlForAttach,
  RECENT_INTERRUPT_COOLDOWN_MS,
  releaseSubmitInFlight,
  renderRpcResult,
  SessionRecoveryAborted,
  shouldInterruptBeforeRewind,
  slashStatusText,
  SUBMIT_IN_FLIGHT_TTL_MS,
  visibleUserIndexAtOrdinal,
  visibleUserOrdinal,
  withSessionNotFoundResume
} from './utils'

afterEach(() => {
  clearSessionRecentlyInterrupted()
  clearSubmitInFlight()
})

describe('recent interrupt cooldown', () => {
  it('is true within the cooldown and false after expiry', () => {
    const sessionId = 'sess-cooldown'
    const t0 = 1_000_000

    markSessionRecentlyInterrupted(sessionId, t0)

    expect(isSessionRecentlyInterrupted(sessionId, t0)).toBe(true)
    expect(isSessionRecentlyInterrupted(sessionId, t0 + RECENT_INTERRUPT_COOLDOWN_MS - 1)).toBe(true)
    expect(isSessionRecentlyInterrupted(sessionId, t0 + RECENT_INTERRUPT_COOLDOWN_MS)).toBe(false)
  })

  it('shouldInterruptBeforeRewind is true when recently interrupted even if not busy', () => {
    const sessionId = 'sess-edit-after-stop'
    const t0 = 9_000_000

    markSessionRecentlyInterrupted(sessionId, t0)

    expect(shouldInterruptBeforeRewind({ busy: false, sessionId, now: t0 + 500 })).toBe(true)
    expect(shouldInterruptBeforeRewind({ busy: false, sessionId, now: t0 + RECENT_INTERRUPT_COOLDOWN_MS + 1 })).toBe(
      false
    )
  })

  it('shouldInterruptBeforeRewind stays false for idle sessions with no recent interrupt', () => {
    expect(shouldInterruptBeforeRewind({ busy: false, sessionId: 'idle-sess' })).toBe(false)
    expect(shouldInterruptBeforeRewind({ busy: true, sessionId: 'busy-sess' })).toBe(true)
  })
})

describe('submit in-flight TTL', () => {
  it('blocks a second acquire while fresh and frees after TTL without explicit release', () => {
    const key = 'lock-ttl'
    const t0 = 2_000_000

    expect(acquireSubmitInFlight(key, t0)).toBe(true)
    expect(isSubmitInFlight(key, t0 + 1)).toBe(true)
    expect(acquireSubmitInFlight(key, t0 + 1)).toBe(false)

    expect(isSubmitInFlight(key, t0 + SUBMIT_IN_FLIGHT_TTL_MS)).toBe(false)
    expect(acquireSubmitInFlight(key, t0 + SUBMIT_IN_FLIGHT_TTL_MS)).toBe(true)
  })

  it('release clears the lock immediately', () => {
    const key = 'lock-release'
    const t0 = 3_000_000

    expect(acquireSubmitInFlight(key, t0)).toBe(true)
    releaseSubmitInFlight(key)
    expect(isSubmitInFlight(key, t0 + 1)).toBe(false)
    expect(acquireSubmitInFlight(key, t0 + 1)).toBe(true)
  })
})

describe('isTargetSessionBusy', () => {
  it('reads the target session slice, not the leftover foreground flag', () => {
    expect(isTargetSessionBusy({ a: { busy: true }, b: { busy: false } }, 'b', true)).toBe(false)
    expect(isTargetSessionBusy({ a: { busy: true } }, 'b', true)).toBe(false)
  })

  it('uses the focused draft flag only when there is no session id', () => {
    expect(isTargetSessionBusy({}, null, true)).toBe(true)
    expect(isTargetSessionBusy({}, null, false)).toBe(false)
  })
})

describe('isSessionIdCandidate', () => {
  it('accepts the timestamped and hex id forms', () => {
    expect(isSessionIdCandidate('20260101_120000_abc123')).toBe(true)
    expect(isSessionIdCandidate('a'.repeat(32))).toBe(true)
  })

  it('rejects arbitrary text', () => {
    expect(isSessionIdCandidate('hello world')).toBe(false)
    expect(isSessionIdCandidate('abc')).toBe(false)
  })
})

describe('inlineErrorMessage', () => {
  it('unwraps an electron remote-method error', () => {
    expect(inlineErrorMessage(new Error("Error invoking remote method 'x': Error: boom"), 'fallback')).toBe('boom')
  })

  it('strips a leading Error: prefix', () => {
    expect(inlineErrorMessage(new Error('Error: nope'), 'fallback')).toBe('nope')
  })

  it('falls back for non-error, non-string input', () => {
    expect(inlineErrorMessage(undefined, 'fallback')).toBe('fallback')
  })
})

describe('session error classifiers', () => {
  it('detects not-found and busy errors', () => {
    expect(isSessionNotFoundError(new Error('Session not found'))).toBe(true)
    expect(isSessionBusyError(new Error('session busy'))).toBe(true)
    expect(isSessionNotFoundError(new Error('other'))).toBe(false)
    expect(isSessionBusyError(new Error('other'))).toBe(false)
  })

  it('recognizes only the canonical structured session not-found refusal', () => {
    expect(
      isSessionNotFoundError(new JsonRpcGatewayError('not_found', { code: 4001, data: { reason: 'not_found' } }))
    ).toBe(true)
    expect(isSessionNotFoundError(new JsonRpcGatewayError('not_found', { code: 4001 }))).toBe(false)
    expect(
      isSessionNotFoundError(new JsonRpcGatewayError('not_found', { code: 4002, data: { reason: 'not_found' } }))
    ).toBe(false)
    expect(
      isSessionNotFoundError(
        new JsonRpcGatewayError('method not found', { code: 4001, data: { reason: 'method_not_found' } })
      )
    ).toBe(false)
    expect(
      isSessionNotFoundError(
        new JsonRpcGatewayError('session not found', { code: 4001, data: { reason: 'session_read_only' } })
      )
    ).toBe(false)
  })
})

describe('ownershipErrorSurface', () => {
  it('drops Retry for a read-only stored chat: resending reproduces the refusal', () => {
    const err = new JsonRpcGatewayError('session_read_only', { code: 4001, data: { reason: 'session_read_only' } })
    const { errorSurface } = ownershipErrorSurface(err)

    expect(errorSurface).toEqual({ layer: 'gateway', code: 'session_read_only', retryable: false })
    expect(errorCardActions(errorSurface)).toEqual({ primary: 'start_new_session' })
  })
})

describe('withSessionNotFoundResume', () => {
  const STORED = 'stored-1'
  const DEAD = 'rt-dead'
  const FRESH = 'rt-fresh'

  // Profile resolution is injected, so these tests never reach the REST layer.
  // Before this was a dependency the helper called resolveStoredSession ->
  // getSession() and its coverage silently depended on $sessions/$profiles
  // state left behind by whichever test file ran first.
  const deps = (overrides: Record<string, unknown> = {}) => ({
    requestGateway: vi.fn(async (method: string) => {
      if (method === 'session.resume') {
        return { session_id: FRESH }
      }

      throw new Error(`unexpected ${method}`)
    }) as unknown as GatewayRequest,
    resolveProfile: vi.fn(async () => undefined),
    ...overrides
  })

  it('returns the first-call result without resuming when the RPC succeeds', async () => {
    const d = deps()
    const call = vi.fn(async (sid: string) => `ok:${sid}`)

    expect(await withSessionNotFoundResume(DEAD, STORED, call, d)).toEqual({
      recovered: false,
      result: `ok:${DEAD}`,
      sessionId: DEAD
    })
    expect(call).toHaveBeenCalledTimes(1)
    expect(d.requestGateway).not.toHaveBeenCalled()
  })

  // The whole bug class: every session-scoped RPC recovers identically. Before
  // consolidation only prompt.submit did, so attach/compress/rewind surfaced a
  // raw "session not found" after sleep while plain text worked.
  it('resumes and retries once after a stale session drop', async () => {
    const rpc = 'image.attach_bytes'
    const d = deps()
    let attempts = 0

    const call = vi.fn(async (sid: string) => {
      attempts += 1

      if (attempts === 1) {
        throw new Error(`${rpc} failed: session not found`)
      }

      return `ok:${sid}`
    })

    expect(await withSessionNotFoundResume(DEAD, STORED, call, d)).toEqual({
      recovered: true,
      result: `ok:${FRESH}`,
      sessionId: FRESH
    })
    expect(call.mock.calls.map(c => c[0])).toEqual([DEAD, FRESH])
  })

  it('resumes and retries once after the canonical gateway not-found refusal', async () => {
    const d = deps()
    let attempts = 0
    const call = vi.fn(async (sid: string) => {
      attempts += 1

      if (attempts === 1) {
        throw new JsonRpcGatewayError('not_found', { code: 4001, data: { reason: 'not_found' } })
      }

      return `ok:${sid}`
    })

    expect(await withSessionNotFoundResume(DEAD, STORED, call, d)).toEqual({
      recovered: true,
      result: `ok:${FRESH}`,
      sessionId: FRESH
    })
    expect(d.requestGateway).toHaveBeenCalledTimes(1)
    expect(call.mock.calls.map(c => c[0])).toEqual([DEAD, FRESH])
  })

  it('does not resume for an unrelated structured gateway refusal', async () => {
    const d = deps()
    const refusal = new JsonRpcGatewayError('session_read_only', {
      code: 4001,
      data: { reason: 'session_read_only' }
    })
    const call = vi.fn(async () => {
      throw refusal
    })

    await expect(withSessionNotFoundResume(DEAD, STORED, call, d)).rejects.toBe(refusal)
    expect(call).toHaveBeenCalledTimes(1)
    expect(d.requestGateway).not.toHaveBeenCalled()
  })

  it('honors a structured non-not-found reason over legacy error wording', async () => {
    const d = deps()
    const refusal = new JsonRpcGatewayError('session not found', {
      code: 4001,
      data: { reason: 'session_read_only' }
    })
    const call = vi.fn(async () => {
      throw refusal
    })

    await expect(withSessionNotFoundResume(DEAD, STORED, call, d)).rejects.toBe(refusal)
    expect(call).toHaveBeenCalledTimes(1)
    expect(d.requestGateway).not.toHaveBeenCalled()
  })

  it('resumes on the session-owning profile so recovery cannot fork the conversation', async () => {
    const d = deps({ resolveProfile: vi.fn(async () => 'work') })
    let first = true

    await withSessionNotFoundResume(
      DEAD,
      STORED,
      async (sid: string) => {
        if (first) {
          first = false
          throw new Error('session not found')
        }

        return sid
      },
      d
    )

    expect(d.requestGateway).toHaveBeenCalledWith(
      'session.resume',
      expect.objectContaining({ session_id: STORED, source: 'desktop', omit_messages: true, profile: 'work' })
    )
  })

  it('publishes the recovered id exactly once', async () => {
    const onRecovered = vi.fn()
    const d = deps({ onRecovered })
    let first = true

    await withSessionNotFoundResume(
      DEAD,
      STORED,
      async (sid: string) => {
        if (first) {
          first = false
          throw new Error('session not found')
        }

        return sid
      },
      d
    )

    expect(onRecovered).toHaveBeenCalledExactlyOnceWith(FRESH)
  })

  it('aborts instead of retrying when the user moved on during the resume', async () => {
    const onRecovered = vi.fn()
    const d = deps({ driftReason: () => 'selection:a->b', onRecovered })

    const call = vi.fn(async () => {
      throw new Error('session not found')
    })

    await expect(withSessionNotFoundResume(DEAD, STORED, call, d)).rejects.toThrow(SessionRecoveryAborted)
    // Retry suppressed and nothing published: landing it would run against a
    // session the user is no longer looking at.
    expect(call).toHaveBeenCalledTimes(1)
    expect(onRecovered).not.toHaveBeenCalled()
  })

  it('rethrows the original error when the resume itself 404s (never-persisted draft)', async () => {
    const d = deps({
      requestGateway: vi.fn(async () => {
        throw new Error('resume failed: session not found')
      }) as unknown as GatewayRequest
    })

    const call = vi.fn(async () => {
      throw new Error('prompt.submit failed: original symptom')
    })

    // The ORIGINAL error, not the secondary resume failure — the double-404
    // otherwise reported the confusing inner message.
    await expect(withSessionNotFoundResume(DEAD, STORED, call, d)).rejects.toThrow('original symptom')
  })

  it('rethrows when no stored session id is available to resume', async () => {
    const d = deps()
    const refusal = new JsonRpcGatewayError('not_found', { code: 4001, data: { reason: 'not_found' } })

    const call = vi.fn(async () => {
      throw refusal
    })

    await expect(withSessionNotFoundResume(DEAD, null, call, d)).rejects.toBe(refusal)
    expect(d.requestGateway).not.toHaveBeenCalled()
  })

  it('does not recover a gateway timeout unless the caller opts in', async () => {
    const d = deps()

    const timeout = vi.fn(async () => {
      throw new Error('request timed out: session.compress')
    })

    // /compress is legitimately LLM-slow; retrying its timeout as a dead
    // session would double a minutes-long call.
    await expect(withSessionNotFoundResume(DEAD, STORED, timeout, d)).rejects.toThrow('request timed out')
    expect(d.requestGateway).not.toHaveBeenCalled()

    // prompt.submit opts in: a starved backend loop is indistinguishable from
    // a dead runtime client-side (#55578).
    const optIn = deps()
    let first = true

    expect(
      await withSessionNotFoundResume(
        DEAD,
        STORED,
        async (sid: string) => {
          if (first) {
            first = false
            throw new Error('request timed out: prompt.submit')
          }

          return `ok:${sid}`
        },
        optIn,
        { alsoTimeout: true }
      )
    ).toMatchObject({ recovered: true, sessionId: FRESH })
  })

  it('gives up after one retry so a genuinely broken session still surfaces', async () => {
    const d = deps()

    const call = vi.fn(async () => {
      throw new Error('session not found')
    })

    await expect(withSessionNotFoundResume(DEAD, STORED, call, d)).rejects.toThrow('session not found')
    expect(call).toHaveBeenCalledTimes(2)
    expect(d.requestGateway).toHaveBeenCalledTimes(1)
  })
})

describe('base64FromDataUrl', () => {
  it('returns the part after the comma', () => {
    expect(base64FromDataUrl('data:image/png;base64,AAAA')).toBe('AAAA')
  })

  it('returns empty when there is no comma', () => {
    expect(base64FromDataUrl('nope')).toBe('')
  })
})

describe('imageFilenameFromPath', () => {
  it('takes the last path segment', () => {
    expect(imageFilenameFromPath('/a/b/c.png')).toBe('c.png')
    expect(imageFilenameFromPath('C:\\a\\b\\d.jpg')).toBe('d.jpg')
  })

  it('defaults when the path is empty', () => {
    expect(imageFilenameFromPath('')).toBe('image.png')
  })
})

describe('friendlyRemoteAttachError', () => {
  it('passes non-cap errors through', () => {
    const original = new Error('something else')
    expect(friendlyRemoteAttachError(original, 'pic.png')).toBe(original)
  })
})

describe('readFileDataUrlForAttach', () => {
  it('prefers the attachment-specific desktop reader over the preview reader', async () => {
    const previewReader = vi.fn(async () => 'preview')
    const attachmentReader = vi.fn(async () => 'data:application/zip;base64,UEs=')
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl: previewReader, readFileDataUrlForAttach: attachmentReader }
    })

    await expect(readFileDataUrlForAttach('/tmp/archive.zip')).resolves.toBe('data:application/zip;base64,UEs=')
    expect(attachmentReader).toHaveBeenCalledWith('/tmp/archive.zip')
    expect(previewReader).not.toHaveBeenCalled()
  })

  it('falls back to the preview reader on older shells', async () => {
    const previewReader = vi.fn(async () => 'data:text/plain;base64,YQ==')
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl: previewReader }
    })

    await expect(readFileDataUrlForAttach('/tmp/note.txt')).resolves.toBe('data:text/plain;base64,YQ==')
    expect(previewReader).toHaveBeenCalledWith('/tmp/note.txt')
  })
})

describe('slashStatusText', () => {
  it('joins command and trimmed output', () => {
    expect(slashStatusText('/model', '  gpt  ')).toBe('slash:/model\ngpt')
  })

  it('omits empty output', () => {
    expect(slashStatusText('/clear', '   ')).toBe('slash:/clear')
  })
})

describe('appendText', () => {
  it('concatenates text parts and trims', () => {
    const message = {
      content: [
        { type: 'text', text: ' a' },
        { type: 'text', text: 'b ' }
      ]
    } as unknown as AppendMessage

    expect(appendText(message)).toBe('ab')
  })
})

describe('visible user ordinals', () => {
  const messages = [
    { role: 'user', hidden: false },
    { role: 'assistant' },
    { role: 'user', hidden: true },
    { role: 'user', hidden: false }
  ] as ChatMessage[]

  it('counts visible user messages before an index', () => {
    expect(visibleUserOrdinal(messages, messages.length)).toBe(2)
  })

  it('maps an ordinal back to a message index, skipping hidden', () => {
    expect(visibleUserIndexAtOrdinal(messages, 1)).toBe(3)
    expect(visibleUserIndexAtOrdinal(messages, 5)).toBe(-1)
  })
})

describe('renderRpcResult', () => {
  describe('session.compress (summary shape)', () => {
    it('renders the summary headline with token line and note', () => {
      expect(
        renderRpcResult(
          {
            summary: {
              headline: 'Compressed: 280 → 120 messages',
              token_line: 'Approx request size: ~126,575 → ~30,000 tokens',
              note: 'Removed 8 older turns',
              noop: false
            }
          },
          'compress'
        )
      ).toBe(
        [
          '✓ Compressed: 280 → 120 messages',
          '  Approx request size: ~126,575 → ~30,000 tokens',
          '  Removed 8 older turns'
        ].join('\n')
      )
    })
  })

  describe('session.status', () => {
    it('passes through the multi-line plain-text output verbatim', () => {
      const output = 'Hermes TUI Status\n\nSession ID: s-1\nModel: nous-hermes-3 (unknown)'
      expect(renderRpcResult({ output }, 'status')).toBe(output)
    })
  })

  describe('session.usage', () => {
    it('formats all usage counters in the host locale', () => {
      const format = new Intl.NumberFormat().format

      expect(renderRpcResult({ calls: 12, input: 1_234_567, output: 89_012, total: 1_323_579 }, 'usage')).toBe(
        `Usage: ${format(12)} calls · ${format(1_234_567)} in / ${format(89_012)} out · ${format(1_323_579)} total`
      )
    })

    it('appends credits_lines when present', () => {
      const body = renderRpcResult(
        {
          calls: 1,
          input: 10,
          output: 20,
          total: 30,
          credits_lines: ['Nous credits: 8,420 remaining', 'Resets: 2026-08-01']
        },
        'usage'
      )

      expect(body.split('\n').slice(1)).toEqual(['Nous credits: 8,420 remaining', 'Resets: 2026-08-01'])
    })
  })

  describe('agents.list', () => {
    it('formats each process with status, command, and metadata', () => {
      expect(
        renderRpcResult(
          {
            processes: [
              { session_id: 's-1', command: 'npm test', status: 'running', uptime: 42 },
              { session_id: 's-2', command: 'vitest', status: 'completed' }
            ]
          },
          'agents'
        )
      ).toBe(['• [running] npm test (42s · s-1)', '• [completed] vitest (s-2)'].join('\n'))
    })
  })

  describe('fallback', () => {
    it('serialises unknown shapes as JSON so we never lose data', () => {
      expect(renderRpcResult({ custom: 'value', nested: { a: 1 } }, 'mystery')).toBe(
        '/mystery: {"custom":"value","nested":{"a":1}}'
      )
    })

    it('returns an empty string for null and primitive payloads', () => {
      expect(renderRpcResult(null, 'x')).toBe('')
      expect(renderRpcResult(undefined, 'x')).toBe('')
      expect(renderRpcResult('plain string', 'x')).toBe('')
      expect(renderRpcResult(42, 'x')).toBe('')
    })
  })
})

describe('failed-turn notices in the ordinal space', () => {
  const notice: ChatMessage = {
    id: 'notice-1',
    role: 'system',
    parts: [{ type: 'text', text: 'Your request was not processed. Send it again.' }],
    failedTurnRetry: { prompt: 'do the thing' }
  }

  const prompt = (extra: Partial<ChatMessage> = {}): ChatMessage => ({
    id: 'user-1',
    role: 'user',
    parts: [{ type: 'text', text: 'do the thing' }],
    ...extra
  })

  it('counts a persisted prompt closed only by its notice as an admitted failure', () => {
    const messages = [prompt({ rowId: 42 }), notice]

    expect(isAdmittedFailedTurn(messages, 0)).toBe(true)
    expect(isFailedUserTurn(messages, 0)).toBe(false)
  })

  it('keeps an unpersisted prompt closed by a notice in the failed-submit space', () => {
    const messages = [prompt(), notice]

    expect(isAdmittedFailedTurn(messages, 0)).toBe(false)
    expect(isFailedUserTurn(messages, 0)).toBe(true)
  })
})

describe('failedTurnRetryAllowed', () => {
  const eligible = { hasPayload: true, newerUserTurn: false, readOnly: false, running: false, retrying: false }

  it('offers the retry only when the turn is latest, writable and idle', () => {
    expect(failedTurnRetryAllowed(eligible)).toBe(true)
    expect(failedTurnRetryAllowed({ ...eligible, readOnly: true })).toBe(false)
    expect(failedTurnRetryAllowed({ ...eligible, newerUserTurn: true })).toBe(false)
    expect(failedTurnRetryAllowed({ ...eligible, running: true })).toBe(false)
    expect(failedTurnRetryAllowed({ ...eligible, retrying: true })).toBe(false)
    expect(failedTurnRetryAllowed({ ...eligible, hasPayload: false })).toBe(false)
  })
})
