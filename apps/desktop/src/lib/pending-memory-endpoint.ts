// `/memory pending` probes the review endpoint before opening its dialog, so
// an older runtime that predates `GET /api/memory/pending` keeps its existing
// backend text output instead of failing in the dialog.

import { isMissingRestEndpoint } from '@/lib/gateway-rpc'

function statusOf(error: unknown): number | null {
  if (!error || typeof error !== 'object') {
    return null
  }

  const record = error as { status?: unknown; statusCode?: unknown }

  for (const value of [record.statusCode, record.status]) {
    if (typeof value === 'number' && Number.isInteger(value)) {
      return value
    }
  }

  return null
}

/** True when the backend has no pending-memory route (404) or refuses the method (405). */
export function isMissingPendingMemoryEndpoint(error: unknown): boolean {
  const status = statusOf(error)

  if (status === 404 || status === 405 || isMissingRestEndpoint(error)) {
    return true
  }

  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''

  // Electron IPC strips `statusCode` and wraps the message (`Error invoking remote
  // method 'hermes:api': Error: 405: {...}`), so match both bare and Error-prefixed 404/405.
  return /(?:^\s*|error:\s*)40[45]\b/i.test(message)
}
