import { $gateway } from '@/store/gateway'
import { approvalKindFields, isTurnApproval, receiveApprovalRequest, replayPendingApproval } from '@/store/prompts'
import type { SessionResumeResult } from '@/types/hermes'

/** Re-park a resume snapshot's pending approval. True when the session's turn waits on it: a
 *  command or job approval. A folder or site card marks its session by being parked. */
export function restorePendingApproval(response: SessionResumeResult, sessionId: string): boolean {
  const pending = response.pending_approval

  if (!pending) {
    return false
  }

  const kindFields = approvalKindFields(pending as Record<string, unknown>)

  // The live `approval` server request (re-delivered from `open_requests`
  // before this ran) already parked itself with the same queue id; don't
  // clobber it with a copy that can only answer through the RPC fallback.
  // The store parks nothing for a folder or site request that names no folder or site.
  void receiveApprovalRequest(null, {
    allowPermanent: pending.allow_permanent !== false,
    choices: pending.choices,
    command: pending.command ?? '',
    description: pending.description ?? 'dangerous command',
    requestId: typeof pending.request_id === 'string' ? pending.request_id : undefined,
    sessionId,
    smartReason: typeof pending.smart_reason === 'string' ? pending.smart_reason : undefined,
    smartDenied: pending.smart_denied === true,
    why: typeof pending.why === 'string' && pending.why ? pending.why : undefined,
    ...kindFields
  })
  void replayPendingApproval($gateway.get(), sessionId).catch(() => undefined)

  return isTurnApproval(kindFields)
}
