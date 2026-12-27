// Resolves the error card's title/body for a failed turn from the i18n tables
// (`assistant.thread.errorCodes` / `errorAuthKinds` / `errorLayers`), so the
// inline card and the global gateway-error toast read the same words for the
// same failure. Sibling of error-surface.ts because i18n/types.ts imports the
// code list from there — importing Translations back would be a cycle.

import type { ErrorCardCopy, Translations } from '@/i18n/types'

import {
  errorCardKey,
  type ErrorSurface,
  formatResetClock,
  isFreeTierSurface,
  scheduledRetryDelayMs
} from './error-surface'

export interface ErrorCardText {
  title: string
  body: string
}

const render = (value: ErrorCardCopy['title'], provider: string, model = '') =>
  typeof value === 'function' ? value(provider, model) : value

/** Model name for copy: the descriptor's model without its vendor prefix
 *  ("anthropic/claude-sonnet-5" → "claude-sonnet-5"). */
export function errorModelName(surface?: ErrorSurface | null): string {
  const model = surface?.model?.trim() || ''

  return model.includes('/') ? model.slice(model.lastIndexOf('/') + 1) : model
}

/** The failing provider's display name for copy — the descriptor's label,
 *  else its id, else the generic "the AI service". */
export function errorProviderName(thread: Translations['assistant']['thread'], surface?: ErrorSurface | null): string {
  return surface?.providerLabel || surface?.provider || thread.errorGenericProvider
}

const BACKEND_SENTENCE_CODES: ReadonlySet<string> = new Set(['usage_window', 'compression_auth_failure'])

function usesBackendSentence(surface: ErrorSurface | null | undefined): boolean {
  return Boolean(surface && (isFreeTierSurface(surface) || BACKEND_SENTENCE_CODES.has(surface.code)))
}

function oauthCardText(thread: Translations['assistant']['thread'], surface: ErrorSurface, provider: string) {
  const renewedExternally = surface.code === 'claude_code_refresh_blocked'

  return {
    body: (renewedExternally && surface.message) || thread.errorOauthExpired(provider),
    title: render(thread.errorAuthKinds.oauth.title, renewedExternally ? 'Claude Code' : provider)
  }
}

export function errorCardText(
  thread: Translations['assistant']['thread'],
  surface: ErrorSurface | null | undefined
): ErrorCardText {
  const provider = errorProviderName(thread, surface)
  const model = errorModelName(surface)

  // A credential rejection is worded by HOW the provider is credentialed
  // (key vs sign-in), which the code alone (`auth`) cannot tell.
  if (surface?.layer === 'auth' && surface.authKind === 'oauth') {
    return oauthCardText(thread, surface, provider)
  }

  if (surface?.layer === 'auth' && surface.authKind === 'api_key') {
    const copy = thread.errorAuthKinds.api_key

    return { body: render(copy.body, provider, model), title: render(copy.title, provider, model) }
  }

  // A rate limit on the user's own account that names its reset moment is a usage quota
  // (a subscription window), not a busy moment: say so, and name the reset or that it passed.
  // An upstream limit is not the user's quota, so it keeps its "busy" title.
  if (surface?.code === 'rate_limit' && surface.resetsAt !== undefined) {
    return {
      body:
        surface.resetsAt * 1000 <= Date.now()
          ? thread.errorRateLimitQuotaResetBody(provider)
          : thread.errorRateLimitResetBody(provider, formatResetClock(surface.resetsAt)),
      title: thread.errorRateLimitQuotaTitle(provider)
    }
  }

  // An upstream limit whose reset moment is known names it instead of "wait a moment".
  if (
    surface?.code === 'upstream_rate_limit' &&
    surface.resetsAt !== undefined &&
    scheduledRetryDelayMs(surface.resetsAt) !== null
  ) {
    const copy = thread.errorCodes[surface.code]

    return {
      body: thread.errorRateLimitResetBody(provider, formatResetClock(surface.resetsAt)),
      title: render(copy.title, provider, model)
    }
  }

  if (surface?.code === 'data_policy_denied' && surface.freeModel) {
    const copy = thread.errorDataPolicyFreeModel

    return { body: render(copy.body, provider, model), title: render(copy.title, provider, model) }
  }

  const key = errorCardKey(surface)

  if ('code' in key) {
    const copy = thread.errorCodes[key.code]

    // Free-tier, usage-window, and compression-access refusals arrive with the backend's own
    // sentence (the wait, model, or failure detail); the table body is only the fallback for an older backend.
    const ownSentence = usesBackendSentence(surface)

    const body = surface?.retryable === false && copy.bodyNoRetry ? copy.bodyNoRetry : copy.body

    return {
      body: (ownSentence && surface?.message) || render(body, provider, model),
      title: render(copy.title, provider, model)
    }
  }

  // Pre-turn gateway refusals carry the server's own actionable sentence; it
  // is the body, not a generic gloss with the useful text buried in a toast.
  return { body: surface?.message || thread.errorLayerBodies[key.layer], title: thread.errorLayers[key.layer] }
}
