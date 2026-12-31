import { expect, it } from 'vitest'

import { TEST_CATALOGS } from '@/i18n/catalogs.test-util'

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
  const copy = errorCardText(TEST_CATALOGS.en.assistant.thread, surface)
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

it.each(['zh', 'zh-hant', 'ja', 'ru'] as const)(
  'renders provider errors in %s without losing the failing provider identity',
  locale => {
    for (const layer of ['network', 'provider', 'endpoint', 'streaming'] as const) {
      const surface = parseErrorSurface({ layer, code: 'unknown_failure', retryable: true })
      const copy = errorCardText(TEST_CATALOGS[locale].assistant.thread, surface)
      const english = errorCardText(TEST_CATALOGS.en.assistant.thread, surface)
      expect(copy.title, layer).not.toBe(english.title)
      expect(copy.body, layer).not.toBe(english.body)
    }

    expect(TEST_CATALOGS[locale].assistant.thread.errorGenericProvider).not.toBe(
      TEST_CATALOGS.en.assistant.thread.errorGenericProvider
    )

    for (const code of codes) {
      const surface = parseErrorSurface({
        layer: 'provider',
        code,
        provider: 'fixture-provider',
        provider_label: 'Provider Ω',
        retryable: true
      })

      const copy = errorCardText(TEST_CATALOGS[locale].assistant.thread, surface)
      const english = errorCardText(TEST_CATALOGS.en.assistant.thread, surface)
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

  const copy = errorCardText(TEST_CATALOGS.en.assistant.thread, surface)

  expect(copy.title).toBe("Can't reach OpenCode Go")
  expect(copy.body).toContain("couldn't reach OpenCode Go")
  expect(copy.body).not.toMatch(/in time|slow/i)
})

it('sends a data-policy refusal to another model, or to an upgrade when every free model is refused', () => {
  const refused = { layer: 'provider', code: 'data_policy_denied', retryable: false, provider: 'nous' }
  const paid = parseErrorSurface({ ...refused, model: 'moonshotai/kimi-k3' })
  const free = parseErrorSurface({ ...refused, model: 'stepfun/step-3.7-flash:free', free_model: true })
  const thread = TEST_CATALOGS.en.assistant.thread

  expect(errorCardActions(paid)).toEqual({ primary: 'choose_model', secondary: 'start_new_session' })
  expect(errorCardActions(free)).toEqual({ primary: 'upgrade_plan', secondary: 'start_new_session' })
  expect(errorCardText(thread, paid).body).toContain('kimi-k3 on nous may train on your data')
  expect(errorCardText(thread, free).title).toBe("Free models can't read this chat")
})

it('words a rate limit that names its reset as a usage quota, and one that names none as a busy moment', () => {
  const thread = TEST_CATALOGS.en.assistant.thread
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
