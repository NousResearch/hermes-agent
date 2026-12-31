import { type GatewayFailureKind, GatewayTransportError } from '@hermes/shared/gateway-failure'
import { JsonRpcGatewayError } from '@hermes/shared/json-rpc-channel'
import { afterEach, describe, expect, it } from 'vitest'

import {
  backendGaveUp,
  backendRestarting,
  describeCredentialWarning,
  describeRpcError,
  describeShellExecError,
  describeSlashExecError,
  describeTurnFailure,
  isVersionSkewError,
  lastStderrLine,
  markFailureNoAnswer,
  promptTimeoutNotice,
  setRpcErrorLogSink,
  shouldFallbackToDispatch,
  stderrLooksLikeProblem,
  stderrProblemActivity
} from '../app/userMessages.js'
import { applyLocale, resetLocale } from '../i18n/runtime.js'

// Behaviour contracts for the user-facing wording, not snapshots: each test
// asserts the message names what happened and cites the real next step.

describe('markFailureNoAnswer', () => {
  const answer = { role: 'assistant' as const, text: 'Let me look that up first.' }
  const failure = { role: 'assistant' as const, text: 'Provider error' }

  it('tags only the trailing failure copy so /copy skips it, never a partial reply', () => {
    const out = markFailureNoAnswer([answer, failure], { status: 'error' })

    expect(out.map(m => m.noAnswer)).toEqual([undefined, true])
    expect(markFailureNoAnswer([answer], { partial: true, status: 'error' })[0]!.noAnswer).toBeUndefined()
    expect(markFailureNoAnswer([answer], { status: 'complete' })[0]!.noAnswer).toBeUndefined()
  })
})

describe('describeTurnFailure', () => {
  it('turns an auth error_surface into a plain title, a Details line and the /model + /retry hint', () => {
    const raw =
      'Error code: 401 - {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error"}}'

    const text = describeTurnFailure({
      error: raw,
      error_surface: { code: 'auth', layer: 'auth', provider: 'openai', retryable: false },
      recoverable: true
    })

    const [title, details] = text.split('\n')

    expect(title).toContain('openai')
    expect(title).not.toMatch(/Error code|401|\{/)
    expect(details).toMatch(/^Details: /)
    expect(details).toContain('Incorrect API key provided')
    expect(text).toContain('/model')
    expect(text).toContain('/retry')
  })

  it('names the local model server when the managed local runtime is down, not a custom endpoint', () => {
    const text = describeTurnFailure({
      error: "The local model server isn't running. It may still be starting.",
      error_surface: { code: 'local_runtime_unavailable', layer: 'endpoint', provider: 'llamacpp', retryable: true }
    })

    expect(text.split('\n')[0]).toContain('local model server')
    expect(text).not.toContain('custom model endpoint')
    expect(text).toContain('/model')
  })

  it('names where to start a switched-off local model server, and never suggests /retry', () => {
    const text = describeTurnFailure({
      error: 'The local model server is turned off.',
      error_surface: { code: 'local_runtime_unavailable', layer: 'endpoint', provider: 'llamacpp', retryable: false }
    })

    expect(text).not.toContain('/retry')
    expect(text).toContain('hermes model')
  })

  it('falls back to the layer copy, and to a generic title, when the code is unknown', () => {
    const streaming = describeTurnFailure({
      error: 'peer closed connection',
      error_surface: { code: 'weird', layer: 'streaming', retryable: true }
    })

    expect(streaming).toContain('/retry')

    const bare = describeTurnFailure({ error: 'boom' })
    expect(bare).toContain('Details: boom')
  })

  it('points a data-policy refusal at a no-training model or /new, never /compress or /retry', () => {
    const text = describeTurnFailure({
      error: "No endpoint for 'moonshotai/kimi-k3' meets this request's data-use requirement (no_training).",
      error_surface: { code: 'data_policy_denied', layer: 'provider', provider: 'nous', retryable: false },
      recoverable: true
    })

    expect(text.split('\n')[0]).toContain('may train on your data')
    expect(text).toContain('/model')
    expect(text).toContain('/new')
    expect(text).not.toMatch(/\/compress|\/retry/)
  })

  it('honours error_surface.retryable=false even though the backend always sets recoverable=true', () => {
    const notRetryable = describeTurnFailure({
      error: 'x',
      error_surface: { code: 'weird', layer: 'provider', retryable: false },
      recoverable: true
    })

    expect(notRetryable).not.toContain('/retry')
    expect(notRetryable).toContain('/model')

    const retryable = describeTurnFailure({
      error: 'x',
      error_surface: { code: 'weird', layer: 'provider', retryable: true },
      recoverable: true
    })

    expect(retryable).toContain('/retry')
  })
})

describe('describeRpcError', () => {
  it('rewrites transport errors without exposing RPC method names', () => {
    for (const raw of ['gateway not connected: prompt.submit', 'gateway not running']) {
      const text = describeRpcError(new Error(raw))

      expect(text).not.toContain('prompt.submit')
      expect(text).not.toMatch(/\bgateway\b/)
      expect(text).toMatch(/not connected/)
      expect(text).toContain('/logs')
    }
  })

  it('says a missed reply is slow, never naming the method or the timeout', () => {
    for (const raw of ['request timed out after 120s: slash.exec', 'request timed out after 30s: session.resume']) {
      const text = describeRpcError(new Error(raw))

      expect(text).not.toMatch(/slash\.exec|session\.resume|\d+s\b|timed out/)
      expect(text).toMatch(/taking too long/)
      expect(text).toContain('/logs')
    }
  })

  it('names every typed transport failure in words, even when its own text is translated', () => {
    const cases: Array<[GatewayFailureKind, RegExp]> = [
      ['no_reply', /taking too long/],
      ['disconnected', /Lost the connection/],
      ['connection_changed', /reconnected while this was in progress/],
      ['not_connected', /not connected/],
      ['unreachable', /not reachable/],
      ['restarting', /restarting/]
    ]

    for (const [kind, copy] of cases) {
      const text = describeRpcError(new GatewayTransportError(kind, 'Gateway-Websocket geschlossen (1006)'))

      expect(text).toMatch(copy)
      expect(text).not.toMatch(/prompt\.submit|geschlossen|1006/)
    }
  })

  it('explains a stale session id as saved-and-reopenable, not as loss', () => {
    const text = describeRpcError(new JsonRpcGatewayError('session not found', { code: 4001 }))

    expect(text).not.toMatch(/not found/)
    expect(text).toMatch(/saved/)
    expect(text).toContain('/resume')
  })

  it('explains a read-only stored chat instead of echoing its reason code', () => {
    const text = describeRpcError(new JsonRpcGatewayError('session_read_only', { code: 4001 }))

    expect(text).not.toContain('session_read_only')
    expect(text).toContain('/new')
    expect(describeRpcError(new JsonRpcGatewayError('session_has_children', { code: 4001 }))).toMatch(/not deleted/)
  })

  it("shows a canonical refusal's detail under its bare reason", () => {
    const err = new JsonRpcGatewayError('mcp_servers_unavailable', {
      code: 4001,
      data: { detail: 'confirm prompt now off; did not connect: s1', reason: 'mcp_servers_unavailable' }
    })

    expect(describeRpcError(err)).toBe('mcp_servers_unavailable\nconfirm prompt now off; did not connect: s1')
  })

  it('passes ordinary domain errors through unchanged', () => {
    expect(describeRpcError(new JsonRpcGatewayError('hash required', { code: 4014 }))).toBe('hash required')
  })

  it('does not treat every 4001 as a stale session: the backend reuses the code for other refusals', () => {
    for (const raw of ['no active session to retry', 'slug and api_key are required', 'session ownership changed']) {
      expect(describeRpcError(new JsonRpcGatewayError(raw, { code: 4001 }))).toBe(raw)
    }

    expect(
      describeRpcError(new JsonRpcGatewayError('session not found or not owned by this transport', { code: 4001 }))
    ).toContain('/resume')
  })

  it('names /new for a refusal on a chat whose launch API key changed, never the bare code', () => {
    const text = describeRpcError(new JsonRpcGatewayError('launch_credentials_unavailable', { code: 4001 }))

    expect(text).toContain('/new')
    expect(text).not.toContain('launch_credentials_unavailable')
  })

  it('records the raw wire text it replaced in the log sink', () => {
    const lines: string[] = []
    setRpcErrorLogSink(line => lines.push(line))

    try {
      describeRpcError(new JsonRpcGatewayError('session not found', { code: 4001 }))
      describeRpcError(new Error('gateway not connected: prompt.submit'))
      describeRpcError(new JsonRpcGatewayError('hash required', { code: 4014 }))
    } finally {
      setRpcErrorLogSink(null)
    }

    expect(lines).toHaveLength(2)
    expect(lines[0]).toContain('4001')
    expect(lines[0]).toContain('session not found')
    expect(lines[1]).toContain('prompt.submit')
  })
})

describe('isVersionSkewError', () => {
  it('recognises both skew shapes and points at /update', () => {
    const extra = new JsonRpcGatewayError(
      'invalid params for prompt.submit: turn_author: Extra inputs are not permitted',
      { code: 4000 }
    )

    const unknown = new JsonRpcGatewayError('unknown method: session.control.read', { code: -32601 })

    expect(isVersionSkewError(extra)).toBe(true)
    expect(isVersionSkewError(unknown)).toBe(true)
    expect(describeRpcError(extra)).toContain('/update')
    expect(describeRpcError(extra)).not.toContain('turn_author')
    expect(isVersionSkewError(new JsonRpcGatewayError('session_id required', { code: 4000 }))).toBe(false)
  })
})

describe('slash.exec fallback policy', () => {
  it('falls back to command.dispatch only for the two "slash.exec does not own this" 4018 refusals', () => {
    expect(
      shouldFallbackToDispatch(new JsonRpcGatewayError('skill command: use command.dispatch for /x', { code: 4018 }))
    ).toBe(true)

    for (const spelling of ['/backup snapshot restore', '/snapshot restore']) {
      const raw = `snapshot restore mutates live config/state; use command.dispatch for ${spelling}`
      expect(shouldFallbackToDispatch(new JsonRpcGatewayError(raw, { code: 4018 }))).toBe(true)
      expect(shouldFallbackToDispatch(new JsonRpcGatewayError(raw, { code: 5030 }))).toBe(false)
    }

    expect(shouldFallbackToDispatch(new JsonRpcGatewayError('slash worker timed out', { code: 5030 }))).toBe(false)
    expect(shouldFallbackToDispatch(new JsonRpcGatewayError('session not found', { code: 4001 }))).toBe(false)
  })

  it('does not re-dispatch a 4018 that command.dispatch itself already returned (would re-run /retry, /undo, bundles)', () => {
    for (const raw of [
      'retry cannot safely reconstruct or combine attached media',
      'bundle dispatch failed: boom',
      'not a quick/plugin/bundle/skill command: zzz',
      'quick command failed with exit code 1',
      'bundle dispatch failed: use command.dispatch for /snapshot restore',
      'bundle dispatch failed: use command.dispatch for /backup snapshot restore',
      'bundle dispatch failed: skill command: use command.dispatch for /x',
      'bundle dispatch failed: snapshot restore mutates live config/state; use command.dispatch for /backup snapshot restore',
      'snapshot restore mutates live config/state; use command.dispatch for /backup snapshot restore: boom',
      'snapshot restore mutates live config/state; use command.dispatch for /backup snapshot list',
      'snapshot restore failed: boom'
    ]) {
      expect(shouldFallbackToDispatch(new JsonRpcGatewayError(raw, { code: 4018 }))).toBe(false)
    }

    // slash.exec never emits 4011; a code the TUI does not know is not a fallback ticket either.
    expect(shouldFallbackToDispatch(new JsonRpcGatewayError('unknown command: zzz', { code: 4011 }))).toBe(false)
  })

  it('names the command and the helper failure instead of the fallback refusal', () => {
    const timeout = describeSlashExecError('status', new JsonRpcGatewayError('slash worker timed out', { code: 5030 }))

    expect(timeout).toMatch(/^\/status did not finish/)
    expect(timeout).toMatch(/timed out/)
    expect(timeout).toContain('/logs')
    expect(timeout).not.toMatch(/quick\/plugin\/bundle\/skill/)

    const crash = describeSlashExecError(
      'journey',
      new JsonRpcGatewayError('slash worker closed pipe: ValueError: bad', { code: 5030 })
    )

    expect(crash).toMatch(/^\/journey did not finish/)
    expect(crash).toContain('Details: ValueError: bad')
  })
})

describe('backend lifecycle copy', () => {
  it('names the exit code, the last real stderr line, /logs and hermes doctor', () => {
    const tail =
      '[lifecycle] child exit code=1\nModuleNotFoundError: No module named pydantic\n[lifecycle] scheduling gateway reconnect in 1000ms (attempt 1)'

    const text = backendGaveUp(1, lastStderrLine(tail))

    expect(text).toContain('exit code 1')
    expect(text).toContain('Details: ModuleNotFoundError: No module named pydantic')
    expect(text).not.toContain('[lifecycle]')
    expect(text).toContain('/logs')
    expect(text).toContain('hermes doctor')
    expect(text).toContain('/resume')
    expect(text).not.toMatch(/\bgateway\b/)
  })

  it('only failure-looking stderr earns an activity row', () => {
    expect(stderrLooksLikeProblem('  File "/x/run_agent.py", line 812, in _call_model')).toBe(false)
    expect(stderrLooksLikeProblem('Traceback (most recent call last):')).toBe(true)
    expect(stderrLooksLikeProblem('[gateway-turn] ValueError: nope')).toBe(true)
    expect(stderrLooksLikeProblem('ValueError: nope')).toBe(true)
    expect(stderrLooksLikeProblem('INFO hermes.mcp: discovered 3 servers')).toBe(false)
    // The canonical bootstrap's verdict (and its remedy line) is the reason a TUI cannot connect.
    expect(stderrLooksLikeProblem('gateway incompatible: runtime_protocol')).toBe(true)
    expect(stderrLooksLikeProblem('gateway inaccessible: profile_parked')).toBe(true)
    expect(stderrLooksLikeProblem('the gateway incompatible: x')).toBe(false)
  })

  it('ignores dependency warning lines and does not call the failure a "backend" problem', () => {
    expect(stderrLooksLikeProblem('/x/site-packages/foo.py:12: DeprecationWarning: use bar instead')).toBe(false)
    expect(stderrLooksLikeProblem('UserWarning: something is odd')).toBe(false)

    const row = stderrProblemActivity('ValueError: nope')
    expect(row).toContain('(ValueError)')
    expect(row).toContain('/logs')
    expect(row).not.toMatch(/\bbackend\b/)
  })
})

describe('promptTimeoutNotice', () => {
  it('explains a timed-out password/vault prompt and stays silent for other reasons', () => {
    const sudo = promptTimeoutNotice('sudo', 'timeout')

    expect(sudo).toBeTruthy()
    // The timeout lengths live in Python (agent_callbacks.py); the copy must not hard-code them.
    expect(sudo).not.toMatch(/\d+ minutes?/)
    expect(promptTimeoutNotice('vault.code', 'timeout')).not.toMatch(/\d+ minutes?/)
    expect(promptTimeoutNotice('sudo', 'interrupted')).toBeNull()
    expect(promptTimeoutNotice('approval', 'timeout')).toBeNull()
  })
})

describe('describeCredentialWarning', () => {
  it('adds the /model fix to the backend missing-key warning', () => {
    const text = describeCredentialWarning("No API key configured for provider 'openai'. First message will fail.")

    expect(text).toContain('openai')
    expect(text).toContain('/model')
    expect(text).toContain('/setup')
    expect(describeCredentialWarning('something else')).toBe('something else')
  })
})

describe('locale-aware resolution', () => {
  afterEach(() => {
    resetLocale()
  })

  it('resolves the turn-failure and prompt-timeout tables at call time so a pack swap is observed', () => {
    applyLocale('xx', {
      lang: 'xx',
      messages: {
        'userMessages.backend.restarting': 'RESTART-XX',
        'userMessages.promptTimeout.sudo': 'SUDO-XX',
        'userMessages.turn.code.auth.title': 'AUTH-XX',
        'userMessages.turn.notAnswered': '{0} // XX'
      },
      surface: 'tui'
    })

    expect(backendRestarting()).toBe('RESTART-XX')
    expect(promptTimeoutNotice('sudo', 'timeout')).toBe('SUDO-XX')
    expect(describeTurnFailure({ error_surface: { code: 'auth', layer: 'auth' } }).split('\n')[0]).toBe('AUTH-XX // XX')
  })
})

describe('describeShellExecError', () => {
  it.each(['docker', 'ssh'])('names the %s backend and points at the agent (#134889 TUI-16)', backend => {
    const err = new JsonRpcGatewayError('unsupported_terminal_backend', {
      code: 4001,
      data: { reason: 'unsupported_terminal_backend', field: 'terminal.backend', detail: backend }
    })

    const text = describeShellExecError(err)

    expect(text).toContain(`terminal backend is ${backend}`)
    expect(text).toContain('Ask the agent to run it instead')
    expect(text).not.toContain('unsupported_terminal_backend')
  })

  it('still names the refusal when an older gateway sends no backend, and passes other errors through', () => {
    const bare = new JsonRpcGatewayError('unsupported_terminal_backend', {
      code: 4001,
      data: { reason: 'unsupported_terminal_backend' }
    })

    const text = describeShellExecError(bare)

    expect(text).toContain("this session's terminal backend isn't local")
    expect(text).toContain('Ask the agent to run it instead.')
    expect(text).not.toContain('not local')
    expect(text).not.toContain("agent's terminal runs inside")
    expect(describeShellExecError(new JsonRpcGatewayError('dangerous_command', { code: 4001 }))).toBe('dangerous_command')
  })
})
