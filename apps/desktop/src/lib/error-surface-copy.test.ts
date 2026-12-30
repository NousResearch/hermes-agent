import { expect, it } from 'vitest'

import { TRANSLATIONS } from '@/i18n'

import { errorCardActions, parseErrorSurface } from './error-surface'
import { errorCardText } from './error-surface-copy'

it('keeps the Claude Code renewal step and offers Retry instead of updating an API key', () => {
  const message = 'Renew your login in Claude Code on this Mac, then retry.'
  const surface = parseErrorSurface({
    layer: 'auth',
    code: 'claude_code_refresh_blocked',
    auth_kind: 'oauth',
    provider: 'anthropic',
    provider_label: 'Anthropic',
    message,
    retryable: false
  })
  const copy = errorCardText(TRANSLATIONS.en.assistant.thread, surface)
  expect(copy.title).toContain('Claude Code')
  expect(copy.body).toBe(message)
  expect(errorCardActions(surface)).toEqual({ primary: 'retry', secondary: 'sign_in_again' })
})

const codes = [
  'provider_policy_blocked',
  'data_policy_denied',
  'content_policy_blocked',
  'format_error',
  'invalid_response',
  'empty_response',
  'rate_limit',
  'upstream_rate_limit',
  'overloaded',
  'server_error',
  'timeout',
  'ssl_cert_verification'
] as const

it.each(['zh', 'zh-hant', 'ja'] as const)(
  'renders provider errors in %s without losing the failing provider identity',
  locale => {
    for (const layer of ['network', 'provider', 'endpoint', 'streaming'] as const) {
      const surface = parseErrorSurface({ layer, code: 'unknown_failure', retryable: true })
      const copy = errorCardText(TRANSLATIONS[locale].assistant.thread, surface)
      const english = errorCardText(TRANSLATIONS.en.assistant.thread, surface)
      expect(copy.title, layer).not.toBe(english.title)
      expect(copy.body, layer).not.toBe(english.body)
    }

    expect(TRANSLATIONS[locale].assistant.thread.errorGenericProvider).not.toBe(
      TRANSLATIONS.en.assistant.thread.errorGenericProvider
    )

    for (const code of codes) {
      const surface = parseErrorSurface({
        layer: 'provider',
        code,
        provider: 'fixture-provider',
        provider_label: 'Provider Ω',
        retryable: true
      })

      const copy = errorCardText(TRANSLATIONS[locale].assistant.thread, surface)
      const english = errorCardText(TRANSLATIONS.en.assistant.thread, surface)
      expect(copy.title, code).not.toBe(english.title)
      expect(copy.body, code).not.toBe(english.body)
      expect(copy.body, code).toContain('Provider Ω')
      expect(copy.body, code).not.toContain('fixture-provider')
    }
  }
)

it('does not blame a slow reply when the provider could not be reached', () => {
  // The backend stamps `timeout` for refused connections and DNS failures too
  // (agent/error_classifier.py _CONNECTION_MESSAGE_PATTERNS).
  const surface = parseErrorSurface({
    layer: 'provider',
    code: 'timeout',
    provider_label: 'OpenCode Go',
    retryable: true
  })

  const copy = errorCardText(TRANSLATIONS.en.assistant.thread, surface)

  expect(copy.title).toBe("Can't reach OpenCode Go")
  expect(copy.body).toContain("couldn't reach OpenCode Go")
  expect(copy.body).not.toMatch(/in time|slow/i)
})

it('sends a data-policy refusal to another model, or to an upgrade when every free model is refused', () => {
  const refused = { layer: 'provider', code: 'data_policy_denied', retryable: false, provider: 'nous' }
  const paid = parseErrorSurface({ ...refused, model: 'moonshotai/kimi-k3' })
  const free = parseErrorSurface({ ...refused, model: 'stepfun/step-3.7-flash:free', free_model: true })
  const thread = TRANSLATIONS.en.assistant.thread

  expect(errorCardActions(paid)).toEqual({ primary: 'choose_model', secondary: 'start_new_session' })
  expect(errorCardActions(free)).toEqual({ primary: 'upgrade_plan', secondary: 'start_new_session' })
  expect(errorCardText(thread, paid).body).toContain('kimi-k3 on nous may train on your data')
  expect(errorCardText(thread, free).title).toBe("Free models can't read this chat")
})

it('words a rate limit that names its reset as a usage quota, and one that names none as a busy moment', () => {
  const thread = TRANSLATIONS.en.assistant.thread
  const now = Math.floor(Date.now() / 1000)
  const base = {
    layer: 'provider',
    code: 'rate_limit',
    retryable: true,
    provider_label: 'ChatGPT or Codex Subscription'
  }

  const busy = errorCardText(thread, parseErrorSurface(base))
  expect(busy.title).toBe('ChatGPT or Codex Subscription is busy right now')

  const quota = errorCardText(thread, parseErrorSurface({ ...base, resets_at: now + 3600 }))
  expect(quota.title).toBe('ChatGPT or Codex Subscription usage limit reached')
  expect(quota.body).toMatch(/resets at \d\d:\d\d/)

  const reset = errorCardText(thread, parseErrorSurface({ ...base, resets_at: now - 60 }))
  expect(reset.title).toBe('ChatGPT or Codex Subscription usage limit reached')
  expect(reset.body).toBe('Your ChatGPT or Codex Subscription usage limit has reset. Retry to send it again.')
})

// What agent/turn_recovery.py::_fair_share_copy sends for a Nous model at its fair-share limit.
const GUIDANCE =
  'Available now with /model: a/one:free, b/two:free.\n\nFor a higher limit: https://portal.example/upgrade'

it.each([
  { offset: 3600, state: 'a reset still ahead' },
  { offset: -60, state: 'a reset already passed' },
  { state: 'no reset named' },
  { state: 'a tool that may have run', toolsMayHaveRun: true }
])('adds the rate-limit guidance to the card with $state', ({ offset, toolsMayHaveRun }) => {
  const wire = {
    layer: 'provider',
    code: 'rate_limit',
    provider_label: 'Nous Portal',
    retryable: !toolsMayHaveRun,
    ...(offset === undefined ? {} : { resets_at: Math.floor(Date.now() / 1000) + offset }),
    ...(toolsMayHaveRun ? { tools_may_have_run: true } : {})
  }

  const plain = parseErrorSurface(wire)
  const guided = parseErrorSurface({ ...wire, message: GUIDANCE })

  for (const { assistant } of Object.values(TRANSLATIONS)) {
    const { body, title } = errorCardText(assistant.thread, plain)

    expect(errorCardText(assistant.thread, guided)).toEqual({ body: `${body}\n\n${GUIDANCE}`, title })
  }

  expect(errorCardActions(guided)).toEqual(errorCardActions(plain))
})
