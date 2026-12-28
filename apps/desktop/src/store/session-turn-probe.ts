import type { PromptReceiptResult } from '@hermes/shared'

export type LiveTurnVerdict = 'ended' | 'running' | 'unknown'

interface LiveTurnStatusResponse {
  sessions?: { id?: string; status?: string }[]
}

/** What one `session.active_list` snapshot says about `runtimeId`'s turn. A
 *  runtime missing from a well-formed list has been reaped: its turn is over.
 *  `starting` is an agent build for a turn the backend accepted. */
export function liveTurnVerdict(
  response: LiveTurnStatusResponse | null | undefined,
  runtimeId: string
): LiveTurnVerdict {
  if (!Array.isArray(response?.sessions)) {
    return 'unknown'
  }

  const status = response.sessions.find(session => session.id?.trim() === runtimeId)?.status

  if (status === undefined || status === 'idle') {
    return 'ended'
  }

  return status === 'starting' || status === 'waiting' || status === 'working' ? 'running' : 'unknown'
}

export async function checkLiveTurn(
  runtimeId: string,
  admissionId: string | undefined,
  request: <R>(method: string, params: Record<string, unknown>) => Promise<R>
): Promise<LiveTurnVerdict> {
  try {
    const response = await request<LiveTurnStatusResponse>('session.active_list', {})
    const verdict = liveTurnVerdict(response, runtimeId)

    // Before the first frame, an idle session can still have this send queued.
    // Only the matching admission can confirm it finished without being seen.
    if (verdict !== 'ended' || !admissionId) {
      return verdict
    }

    const receipt = await request<PromptReceiptResult>('prompt.receipt', {
      session_id: runtimeId,
      admission_id: admissionId
    })

    return receipt.admission_id === admissionId && receipt.status === 'terminal' ? 'ended' : 'unknown'
  } catch {
    return 'unknown'
  }
}
