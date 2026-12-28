import { isGatewayReauthRequired } from '@hermes/shared'

const AUTH_REJECTION_RE =
  /(?:^|\b(?:HTTP|status|Error:)\s*)(401|403)(?::|\s|$)|\bUnauthorized\b|\bsession_expired\b|\bno_cookie\b|\binvalid_or_expired_session\b/i

/** True when a backend request failed on an expired or rejected session (401/403). */
export function isAuthRejection(error: unknown): boolean {
  if (!error) {
    return false
  }

  if (isGatewayReauthRequired(error)) {
    return true
  }

  if (typeof error === 'object') {
    const record = error as {
      isReauthRequired?: unknown
      needsOauthLogin?: unknown
      status?: unknown
      statusCode?: unknown
    }

    if (
      record.needsOauthLogin === true ||
      record.isReauthRequired === true ||
      record.status === 401 ||
      record.status === 403 ||
      record.statusCode === 401 ||
      record.statusCode === 403
    ) {
      return true
    }
  }

  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''

  return AUTH_REJECTION_RE.test(message)
}
