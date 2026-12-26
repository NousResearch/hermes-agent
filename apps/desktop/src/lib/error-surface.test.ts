import { describe, expect, it } from 'vitest'

import { TRANSLATIONS } from '@/i18n'
import { en } from '@/i18n/en'

import {
  ERROR_CODE_KEYS,
  errorCardActions,
  errorCardSeverity,
  errorCardShowsDiagnostics,
  type ErrorSurface,
  formatErrorDiagnostics,
  formatResetClock,
  parseErrorSurface,
  scheduledRetryDelayMs
} from './error-surface'
import { errorCardText } from './error-surface-copy'

describe('parseErrorSurface', () => {
  it('accepts a valid descriptor', () => {
    expect(parseErrorSurface({ layer: 'streaming', code: 'stream_drop', retryable: true })).toEqual({
      layer: 'streaming',
      code: 'stream_drop',
      retryable: true
    })
  })

  it('keeps the org-pinned plan link and reset only as provided by the gateway', () => {
    const payload = {
      layer: 'provider',
      code: 'free_plan_limit',
      org_id: 'org1',
      resets_at: 1900000000,
      billing_url: 'https://portal.nousresearch.com/manage-subscription?org_id=org1'
    }

    expect(parseErrorSurface(payload)).toMatchObject({
      orgId: 'org1',
      billingUrl: payload.billing_url,
      resetsAt: 1900000000
    })
    expect(parseErrorSurface({ ...payload, code: 'rate_limit' })?.billingUrl).toBeUndefined()
    expect(parseErrorSurface({ ...payload, billing_url: 'file:///secret' })?.billingUrl).toBeUndefined()
  })

  it('accepts every documented layer', () => {
    for (const layer of ['provider', 'endpoint', 'streaming', 'auth', 'billing', 'gateway', 'runtime', 'disk']) {
      expect(parseErrorSurface({ layer, code: 'x', retryable: false })?.layer).toBe(layer)
    }
  })

  it('rejects unknown layers and non-objects', () => {
    expect(parseErrorSurface({ layer: 'blockchain', code: 'x', retryable: true })).toBeNull()
    expect(parseErrorSurface('provider')).toBeNull()
    expect(parseErrorSurface(null)).toBeNull()
    expect(parseErrorSurface(undefined)).toBeNull()
    expect(parseErrorSurface(7)).toBeNull()
  })

  it('defaults code and retryable when missing', () => {
    expect(parseErrorSurface({ layer: 'gateway' })).toEqual({ layer: 'gateway', code: 'unknown', retryable: true })
  })

  it('carries the failing session identity when present', () => {
    const surface = parseErrorSurface({
      layer: 'provider',
      code: 'rate_limit',
      retryable: true,
      provider: 'openrouter',
      model: 'test/m1'
    })

    expect(surface?.provider).toBe('openrouter')
    expect(surface?.model).toBe('test/m1')
    // Absent identity yields no keys, not empty strings.
    expect(parseErrorSurface({ layer: 'provider', code: 'x', retryable: true })?.provider).toBeUndefined()
  })
})

describe('formatErrorDiagnostics', () => {
  it('prefers the descriptor identity over the caller fallback', () => {
    const text = formatErrorDiagnostics({
      errorText: 'boom',
      // Foreground composer atom — potentially stale by click time.
      model: 'some/other-model',
      surface: { layer: 'provider', code: 'rate_limit', retryable: true, provider: 'openrouter', model: 'failed/model' }
    })

    expect(text).toContain('provider: openrouter')
    expect(text).toContain('model: failed/model')
    expect(text).not.toContain('some/other-model')
  })

  it('stamps the recorded failure time, never the copy time (#141348)', () => {
    expect(formatErrorDiagnostics({ errorText: 'boom', failedAt: 1_792_000_000 })).toContain(
      'time: 2026-10-14T17:46:40.000Z'
    )
  })

  it('omits absent fields without leaving blank lines', () => {
    const text = formatErrorDiagnostics({ errorText: 'boom' })

    expect(text).not.toContain('time:')
    expect(text).not.toContain('layer:')
    expect(text).not.toContain('model:')
    expect(text.split('\n').every(line => line.trim().length > 0)).toBe(true)
  })
})

// The card body and the buttons under it must agree: a body that says "retry"
// while the plan hides the Retry button leaves the user with an instruction
// they cannot follow. Walks every code the backend can send (plus the layer
// fallbacks) with the non-retryable verdict the classifier stamps for it.
describe('error copy never names a hidden Retry', () => {
  const thread = en.assistant.thread
  const RETRY_WORDS = /\bretry\b|\btry again\b/i

  // Verdicts the classifier stamps as deterministic (agent/error_surface.py
  // `_NON_RETRYABLE_REASONS`); everything else arrives retryable.
  const NON_RETRYABLE = new Set([
    'auth',
    'auth_permanent',
    'billing',
    'content_policy_blocked',
    'provider_policy_blocked',
    'model_not_found',
    'format_error',
    'ssl_cert_verification',
    'context_overflow',
    'compression_auth_failure',
    'interpreter_shutdown',
    'upstream_blocked'
  ])

  const surfaces: ErrorSurface[] = [
    ...ERROR_CODE_KEYS.map(code => ({ code, layer: 'provider' as const, retryable: !NON_RETRYABLE.has(code) })),
    { code: 'auth', layer: 'auth', retryable: false },
    { code: 'auth_permanent', layer: 'auth', retryable: false },
    { code: 'ssl_cert_verification', layer: 'endpoint', retryable: false },
    { code: 'interpreter_shutdown', layer: 'gateway', retryable: false },
    { code: 'interpreter_shutdown', layer: 'runtime', retryable: false },
    { code: 'unknown', layer: 'endpoint', retryable: false }
  ]

  it.each(surfaces.map(surface => [surface.code, surface.layer, surface] as const))(
    '%s on %s',
    (_code, _layer, surface) => {
      const { primary, secondary } = errorCardActions(surface)
      const { body } = errorCardText(thread, surface)
      const offersRetry = [primary, secondary].some(action => action === 'retry' || action === 'retry_at_reset')

      if (!offersRetry) {
        expect(body).not.toMatch(RETRY_WORDS)
      }
    }
  )

  it('a WAF block names the firewall and the User-Agent fix, not the key and not a retry', () => {
    const surface = parseErrorSurface({
      code: 'upstream_blocked',
      layer: 'provider',
      provider: 'custom',
      retryable: false
    })!

    const { body, title } = errorCardText(thread, surface)
    expect(title).toBe('custom blocked this request')
    expect(body).toMatch(/firewall/i)
    expect(body).toMatch(/User-Agent/)
    expect(body).not.toMatch(/\bkey\b/i)
    expect(errorCardActions(surface).primary).toBe('switch_provider')
  })
})

describe('free-tier refusals', () => {
  const surface = parseErrorSurface({
    code: 'free_tier_disabled',
    layer: 'provider',
    message: '  Using Hermes without signing in is switched off right now. To sign in: /login. ',
    provider: 'nous',
    retryable: false
  })!

  it('carries the backend sentence and offers the free sign-in, never an OAuth re-login', () => {
    expect(surface.message).toBe('Using Hermes without signing in is switched off right now. To sign in: /login.')
    expect(errorCardActions(surface)).toEqual({ primary: 'sign_in_free_tier' })
  })

  it('renders the backend sentence as the body under its own title', () => {
    const { body, title } = errorCardText(en.assistant.thread, surface)
    expect(title).toBe(en.assistant.thread.errorCodes.free_tier_disabled.title)
    expect(body).toBe(surface.message)
  })

  it('falls back to the table body when an older backend sent no sentence', () => {
    const bare = parseErrorSurface({ code: 'free_tier_rate_limited', layer: 'provider', retryable: true })!
    expect(errorCardText(en.assistant.thread, bare).body).toBe(
      en.assistant.thread.errorCodes.free_tier_rate_limited.body
    )
    // No refresh is promised, so the card offers the two ways on instead of Retry.
    expect(errorCardActions(bare)).toEqual({ primary: 'sign_in_free_tier', secondary: 'connect_provider' })
  })
})

describe('cron session read-only (#141348)', () => {
  it('renders its own copy and offers a new chat instead of Retry', () => {
    const surface = parseErrorSurface({ layer: 'gateway', code: 'cron_session_read_only', retryable: false })

    expect(errorCardText(en.assistant.thread, surface)).toEqual(en.assistant.thread.errorCodes.cron_session_read_only)
    expect(errorCardActions(surface)).toEqual({ primary: 'start_new_session' })
  })
})

describe('managed local model server down', () => {
  it('names the local model server, not a custom one, and offers another model, never a key update', () => {
    const surface = parseErrorSurface({ layer: 'endpoint', code: 'local_runtime_unavailable', retryable: false })
    const { body, title } = errorCardText(en.assistant.thread, surface)

    expect(`${title} ${body}`).toContain('local model server')
    // The card is the same in Desktop and the Webapp, which has no Local models pane.
    expect(body).not.toMatch(/custom|Settings|Local models/)
    expect(errorCardActions(surface)).toEqual({ primary: 'switch_provider' })
  })

  it('offers Retry first while the server is still starting', () => {
    const surface = parseErrorSurface({ layer: 'endpoint', code: 'local_runtime_unavailable', retryable: true })

    expect(errorCardActions(surface)).toEqual({ primary: 'retry', secondary: 'switch_provider' })
  })

  it('says Retry only while the server is starting, in every locale', () => {
    const card = (retryable: boolean, thread = en.assistant.thread) =>
      errorCardText(thread, parseErrorSurface({ layer: 'endpoint', code: 'local_runtime_unavailable', retryable }))

    expect(card(true).body).toMatch(/retry/i)
    expect(card(false).body).not.toMatch(/retry/i)
    expect(card(false).body).toMatch(/install runtime/i)
    expect(card(false).body).toContain('hermes model')

    for (const copy of Object.values(TRANSLATIONS)) {
      expect(card(false, copy.assistant.thread).body).not.toBe(card(true, copy.assistant.thread).body)
      expect(card(false, copy.assistant.thread).body).toContain('hermes model')
    }
  })
})

describe('usage-window refusal', () => {
  it('shows the stop-line sentence, not the out-of-credits copy', () => {
    const message = "You've hit your daily limit · resets 15:56 · turn on Keep going in /billing topup"
    const surface = parseErrorSurface({ code: 'usage_window', layer: 'billing', message, retryable: false })!
    const { body, title } = errorCardText(en.assistant.thread, surface)
    expect(title).toBe(en.assistant.thread.errorCodes.usage_window.title)
    expect(body).toBe(message)
    const plain = parseErrorSurface({ code: 'billing', layer: 'billing', provider: 'nous', retryable: false })!
    expect(body).not.toBe(errorCardText(en.assistant.thread, plain).body)
  })

  it('an older backend (no structured limit): Open billing and the model menu; no diagnostics', () => {
    const surface = parseErrorSurface({
      code: 'usage_window',
      layer: 'billing',
      resets_at: 1_800_000_000,
      retryable: true
    })!

    expect(errorCardActions(surface)).toEqual({ primary: 'open_billing', secondary: 'choose_model' })
    expect(errorCardShowsDiagnostics(surface)).toBe(false)
    expect(surface.resetsAt).toBe(1_800_000_000)
    // Out of credits is a fault worth diagnosing.
    expect(errorCardShowsDiagnostics(parseErrorSurface({ code: 'billing', layer: 'billing', retryable: false }))).toBe(
      true
    )
  })

  it('with a structured limit: one-click Switch to <model> and Use credits, no provider menu', () => {
    const surface = parseErrorSurface({
      code: 'usage_window',
      layer: 'billing',
      retryable: true,
      usage_limit: {
        credits: { action: 'use_credits' },
        suggestions: [
          { label: 'Model A', model: 'example/model-a', note: 'included', provider: 'nous' },
          { model: 'bad' },
          { label: 'x' }
        ]
      }
    })!

    expect(surface.usageLimit).toEqual({
      credits: 'use_credits',
      suggestions: [
        { label: 'Model A', model: 'example/model-a', note: 'included', provider: 'nous' },
        { label: 'bad', model: 'bad', note: '', provider: 'nous' }
      ]
    })
    expect(errorCardActions(surface)).toEqual({ primary: 'switch_to_model', secondary: 'use_credits' })

    // No balance: Add credits (Billing) instead of Use credits.
    const add = parseErrorSurface({
      code: 'usage_window',
      layer: 'billing',
      retryable: true,
      usage_limit: { credits: { action: 'add_credits' }, suggestions: [] }
    })

    expect(errorCardActions(add)).toEqual({ primary: 'open_billing' })

    // Keep going off and no balance: both steps live on the Billing page, so Open billing (not Use credits).
    const both = parseErrorSurface({
      code: 'usage_window',
      layer: 'billing',
      retryable: true,
      usage_limit: { credits: { action: 'add_credits_and_keep_going' }, suggestions: [] }
    })

    expect(errorCardActions(both)).toEqual({ primary: 'open_billing' })
  })

  it('falls back to its own table body when an older backend sent no sentence', () => {
    const bare = parseErrorSurface({ code: 'usage_window', layer: 'billing', retryable: false })!
    expect(errorCardText(en.assistant.thread, bare).body).toBe(en.assistant.thread.errorCodes.usage_window.body)
  })
})

describe('limit reset (#98852)', () => {
  it('parses resets_at and renders its local "HH:mm"', () => {
    const now = Date.UTC(2026, 0, 1, 12, 0, 0)
    const resetsAt = now / 1000 + 3600 + 5 * 60

    const surface = parseErrorSurface({ layer: 'provider', code: 'rate_limit', retryable: true, resets_at: resetsAt })

    expect(surface?.resetsAt).toBe(resetsAt)

    const at = new Date(resetsAt * 1000)
    const clock = `${String(at.getHours()).padStart(2, '0')}:${String(at.getMinutes()).padStart(2, '0')}`

    expect(formatResetClock(surface!.resetsAt!)).toBe(clock)
    expect(formatErrorDiagnostics({ errorText: 'x', surface })).toContain('resets_at: ')
  })

  it('schedules nothing once the reset has passed or when the backend sent none', () => {
    const now = Date.now()

    expect(scheduledRetryDelayMs(now / 1000 - 60, now)).toBeNull()
    expect(scheduledRetryDelayMs(undefined, now)).toBeNull()
    expect(parseErrorSurface({ layer: 'provider', code: 'rate_limit', retryable: true })?.resetsAt).toBeUndefined()
    expect(
      parseErrorSurface({ layer: 'provider', code: 'rate_limit', retryable: true, resets_at: 'soon' })?.resetsAt
    ).toBeUndefined()
  })
})

describe('out of credits (not a window plan)', () => {
  it('offers Billing, then another provider, for Nous and other providers alike', () => {
    for (const provider of ['nous', 'example']) {
      const surface = parseErrorSurface({ code: 'billing', layer: 'billing', provider, retryable: false })

      expect(errorCardActions(surface)).toEqual({ primary: 'open_billing', secondary: 'switch_provider' })
      expect(errorCardShowsDiagnostics(surface)).toBe(true)
    }
  })
})

describe('error card actions: one main action, at most one second option', () => {
  const at = (surface: Record<string, unknown>) => errorCardActions(parseErrorSurface(surface))
  const later = Math.floor(Date.now() / 1000) + 600

  it('a plan limit switches to the recommended model, else spends credits', () => {
    const limit = (credits: string, suggestions: unknown[]) => ({
      code: 'usage_window',
      layer: 'billing',
      retryable: true,
      usage_limit: { credits: { action: credits }, suggestions }
    })

    const suggestion = { label: 'Model Free', model: 'example/free', provider: 'nous' }

    expect(at(limit('add_credits', [suggestion]))).toEqual({ primary: 'switch_to_model', secondary: 'open_billing' })
    expect(at(limit('use_credits', [suggestion]))).toEqual({ primary: 'switch_to_model', secondary: 'use_credits' })
    expect(at({ ...limit('add_credits', []), resets_at: later })).toEqual({
      primary: 'open_billing',
      secondary: 'retry_at_reset'
    })
    // Too far ahead for a browser timer (a monthly window): no Retry until it passes.
    expect(at({ ...limit('add_credits', []), resets_at: later + 30 * 86_400 })).toEqual({ primary: 'open_billing' })
    // The reset has passed: the allowance is back, so a plain Retry.
    expect(at({ ...limit('add_credits', []), resets_at: later - 1200 })).toEqual({
      primary: 'open_billing',
      secondary: 'retry'
    })
    // An older backend sends no structured limit: Billing, or another model.
    expect(at({ code: 'usage_window', layer: 'billing', retryable: true })).toEqual({
      primary: 'open_billing',
      secondary: 'choose_model'
    })
  })

  it('offers another provider only when the provider side failed', () => {
    expect(at({ code: 'mystery', layer: 'provider', retryable: false }).primary).toBe('switch_provider')
    expect(at({ code: 'mystery', layer: 'gateway', retryable: false }).primary).toBeNull()
    expect(at({ code: 'mystery', layer: 'disk', retryable: false }).primary).toBeNull()
    expect(at({ code: 'mystery', layer: 'gateway', retryable: true }).primary).toBe('retry')
  })

  it('keeps an immediate Retry beside the scheduled one for a rate limit with a known reset', () => {
    expect(at({ code: 'rate_limit', layer: 'provider', resets_at: later, retryable: true })).toEqual({
      primary: 'retry_at_reset',
      secondary: 'retry'
    })
  })

  it('a stuck tool loop retries or starts over', () => {
    expect(at({ code: 'loop_error', layer: 'runtime', retryable: true })).toEqual({
      primary: 'retry',
      secondary: 'start_new_session'
    })
  })

  it('points a privacy block at the provider page only when one is known', () => {
    expect(
      at({ code: 'provider_policy_blocked', layer: 'provider', provider: 'openrouter', retryable: false })
    ).toEqual({ primary: 'open_provider_settings', secondary: 'choose_model' })
    expect(
      at({ code: 'provider_policy_blocked', layer: 'provider', provider: 'OpenRouter', retryable: false })
    ).toEqual({ primary: 'open_provider_settings', secondary: 'choose_model' })
    expect(at({ code: 'provider_policy_blocked', layer: 'provider', provider: 'acme', retryable: false })).toEqual({
      primary: 'choose_model'
    })
  })

  it('names the severity from what the user can still do', () => {
    const severity = (surface: Record<string, unknown>) => errorCardSeverity(parseErrorSurface(surface))

    expect(severity({ code: 'rate_limit', layer: 'provider', retryable: true })).toBe('degraded')
    expect(severity({ code: 'truncated', layer: 'provider', retryable: true })).toBe('degraded')
    expect(severity({ code: 'free_tier_model_not_free', layer: 'provider', retryable: false })).toBe('degraded')
    expect(severity({ auth_kind: 'api_key', code: 'auth', layer: 'auth', retryable: false })).toBe('blocking')
    expect(severity({ code: 'agent_init_failed', layer: 'runtime', retryable: true })).toBe('blocking')
    expect(severity({ code: 'SESSION_OWNER_UNCONFIRMED', layer: 'gateway', retryable: false })).toBe('blocking')
  })
})

describe('signed-out OAuth provider auth surfaces (HADESK-207)', () => {
  it('routes OAuth-only providers to sign-in even when an older backend omitted auth_kind', () => {
    for (const [provider, label] of [
      ['nous', 'Nous Portal'],
      ['openai-codex', 'ChatGPT or Codex Subscription'],
      ['xai-oauth', 'xAI Grok'],
      ['minimax-oauth', 'MiniMax']
    ] as const) {
      const surface = parseErrorSurface({ code: 'auth_permanent', layer: 'auth', provider, retryable: false })!
      expect(surface.authKind).toBe('oauth')
      expect(surface.providerLabel).toBe(label)
      expect(errorCardActions(surface)).toEqual({ primary: 'sign_in_again', secondary: 'retry' })
      expect(errorCardText(en.assistant.thread, surface).title).not.toMatch(/API key/i)
    }
  })

  it('recovers Nous and sibling OAuth sign-in from a bare older-backend auth surface using the error text', () => {
    const bare = { code: 'auth_permanent', layer: 'auth', retryable: false }
    const nous = parseErrorSurface(bare, '⚠️ Hermes is not logged into Nous Portal.')!
    expect(nous).toMatchObject({ authKind: 'oauth', provider: 'nous', providerLabel: 'Nous Portal' })
    expect(errorCardActions(nous)).toEqual({ primary: 'sign_in_again', secondary: 'retry' })
    expect(errorCardText(en.assistant.thread, nous).title).not.toMatch(/API key/i)

    const codex = parseErrorSurface(
      bare,
      '⚠️ No Codex credentials stored. Run `hermes auth add openai-codex --type oauth` to authenticate.'
    )!
    expect(codex).toMatchObject({ authKind: 'oauth', provider: 'openai-codex' })
    expect(errorCardActions(codex)).toEqual({ primary: 'sign_in_again', secondary: 'retry' })

    // Control: a genuine API-key auth failure without OAuth wording still offers Update API key.
    const keyFailure = parseErrorSurface(bare, 'HTTP 401: invalid api key')!
    expect(keyFailure.authKind).toBeUndefined()
    expect(errorCardActions(keyFailure)).toEqual({ primary: 'update_api_key', secondary: 'retry' })

    // Control: an explicit backend auth_kind='api_key' is never overridden.
    const explicitKey = parseErrorSurface(
      { ...bare, auth_kind: 'api_key', provider: 'openrouter' },
      'Hermes is not logged into Nous Portal.'
    )!
    expect(explicitKey.authKind).toBe('api_key')
    expect(errorCardActions(explicitKey)).toEqual({ primary: 'update_api_key', secondary: 'retry' })

    // Discontinued qwen-oauth must not be backfilled to a broken sign-in CTA.
    const qwenBySlug = parseErrorSurface({ ...bare, provider: 'qwen-oauth' })!
    expect(qwenBySlug.authKind).toBeUndefined()
    expect(errorCardActions(qwenBySlug).primary).not.toBe('sign_in_again')

    const qwenByText = parseErrorSurface(bare, 'Qwen CLI credentials not found.')!
    expect(qwenByText.authKind).toBeUndefined()
    expect(qwenByText.provider).toBeUndefined()
    expect(errorCardActions(qwenByText).primary).not.toBe('sign_in_again')
  })

  it('suppresses blind retry and retry_at_reset across every action branch when toolsMayHaveRun is true', () => {
    const resetsAt = Math.floor(Date.now() / 1000) + 120
    const windowCase = {
      code: 'usage_window',
      layer: 'billing',
      resets_at: resetsAt,
      retryable: false,
      tools_may_have_run: true,
      usage_limit: { credits: { action: 'add_credits' }, suggestions: [] }
    }
    const authCase = {
      auth_kind: 'oauth',
      code: 'auth',
      layer: 'auth',
      provider: 'nous',
      retryable: false,
      tools_may_have_run: true
    }
    const cases = [
      { code: 'rate_limit', layer: 'provider', resets_at: resetsAt, retryable: false, tools_may_have_run: true },
      windowCase,
      { code: 'free_tier_outage', layer: 'provider', retryable: false, tools_may_have_run: true },
      { code: 'loop_error', layer: 'gateway', retryable: false, tools_may_have_run: true },
      authCase
    ]

    for (const payload of cases) {
      const surface = parseErrorSurface(payload)!
      expect(surface.toolsMayHaveRun).toBe(true)
      const actions = errorCardActions(surface)
      expect(actions.primary).not.toBe('retry')
      expect(actions.primary).not.toBe('retry_at_reset')
      expect(actions.secondary).not.toBe('retry')
      expect(actions.secondary).not.toBe('retry_at_reset')
    }

    // Non-retry primary actions remain intact when toolsMayHaveRun strips only the secondary retry.
    expect(errorCardActions(parseErrorSurface(authCase)!)).toEqual({ primary: 'sign_in_again' })
    expect(errorCardActions(parseErrorSurface(windowCase)!)).toEqual({ primary: 'open_billing' })
  })

  it('routes compression_auth_failure to Choose compression model and Start new chat with backend message', () => {
    const withMsg = parseErrorSurface({
      code: 'compression_auth_failure',
      layer: 'gateway',
      message: 'Could not compress the conversation for gpt-5.4 because the compression provider failed.',
      model: 'gpt-5.4',
      provider: 'openai-codex',
      retryable: false
    })!

    expect(errorCardActions(withMsg)).toEqual({
      primary: 'choose_compression_model',
      secondary: 'start_new_session'
    })
    expect(errorCardSeverity(withMsg)).toBe('blocking')
    expect(errorCardText(en.assistant.thread, withMsg)).toEqual({
      body: 'Could not compress the conversation for gpt-5.4 because the compression provider failed.',
      title: en.assistant.thread.errorCodes.compression_auth_failure.title
    })

    const withoutMsg = parseErrorSurface({
      code: 'compression_auth_failure',
      layer: 'gateway',
      retryable: false
    })!
    expect(errorCardText(en.assistant.thread, withoutMsg)).toEqual({
      body: en.assistant.thread.errorCodes.compression_auth_failure.body,
      title: en.assistant.thread.errorCodes.compression_auth_failure.title
    })
  })
})
