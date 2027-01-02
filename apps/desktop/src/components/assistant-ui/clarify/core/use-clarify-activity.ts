import { useCallback } from 'react'

import { useAnswerActivity } from '@/lib/use-answer-activity'
import { type ClarifyRequest, reportClarifyActivity } from '@/store/clarify'

/**
 * The callback a question card calls on every pick and keystroke: it tells the gateway someone is answering
 * `request`, so the question is not skipped under their hands. The gateway owns the timeout and starts it
 * again; one that is older has no `clarify.activity` and refuses, which leaves its timeout as it was.
 */
export function useClarifyActivity(
  gateway: null | Parameters<typeof reportClarifyActivity>[0],
  request: ClarifyRequest | null
): () => void {
  const report = useCallback(
    () => (gateway && request ? reportClarifyActivity(gateway, request) : undefined),
    [gateway, request]
  )

  return useAnswerActivity(gateway && request?.requestId, report)
}
