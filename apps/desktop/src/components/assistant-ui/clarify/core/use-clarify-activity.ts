import { useCallback, useRef } from 'react'

import { type ClarifyRequest, reportClarifyActivity } from '@/store/clarify'

/** At most one report per this long: far below any clarify timeout, far above a keystroke. */
const REPORT_EVERY_MS = 5_000

/**
 * The callback a question card calls on every pick and keystroke: it tells the gateway someone is answering
 * `request`, so the question is not skipped under their hands. The gateway owns the timeout and starts it
 * again; one that is older has no `clarify.activity` and refuses, which leaves its timeout as it was.
 */
export function useClarifyActivity(
  gateway: null | Parameters<typeof reportClarifyActivity>[0],
  request: ClarifyRequest | null
): () => void {
  const last = useRef({ at: 0, id: '' })

  return useCallback(() => {
    const now = Date.now()

    if (!gateway || !request || (last.current.id === request.requestId && now - last.current.at < REPORT_EVERY_MS)) {
      return
    }

    last.current = { at: now, id: request.requestId }
    reportClarifyActivity(gateway, request)?.catch(() => undefined)
  }, [gateway, request])
}
