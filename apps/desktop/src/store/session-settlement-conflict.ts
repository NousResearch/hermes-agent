const expectedReason = /^(?:session_busy|session_unread|revision_conflict|stale_generation|unknown_execution)(?::|$)/

/** A background eligibility race, not a transport or owner outage. Desktop's
 * IPC wrapper loses status properties, but preserves '<status>: <JSON body>'. */
export function isSettlementEligibilityConflict(error: unknown): boolean {
  const facts = error && typeof error === 'object' ? (error as { statusCode?: unknown; status?: unknown }) : undefined
  const status = Number(facts?.statusCode ?? facts?.status)
  if (Number.isFinite(status) && status !== 409) {
    return false
  }
  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''
  if (expectedReason.test(message)) {
    return true
  }
  const payload = message.match(/(?:^\s*|error:\s*)409:\s*(\{.*\})\s*$/is)?.[1]
  if (!payload) {
    return false
  }
  try {
    const body: unknown = JSON.parse(payload)
    return Boolean(
      body &&
      typeof body === 'object' &&
      'detail' in body &&
      typeof body.detail === 'string' &&
      expectedReason.test(body.detail)
    )
  } catch {
    return false
  }
}
