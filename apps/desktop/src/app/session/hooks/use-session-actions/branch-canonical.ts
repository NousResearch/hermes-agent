import { getAllSessionMessages } from '@/hermes'
import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { connectionWire, primaryWireSource } from '@/store/connection-wire'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $connection } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'

import { branchThroughRowId, selectMessageBranch } from './branch-boundary'
import type { BranchMessage } from './utils'

const positiveInteger = (value: unknown): number | undefined =>
  typeof value === 'number' && Number.isInteger(value) && value > 0 ? value : undefined

/** Resolve a direct canonical-wire branch boundary without hydrating the full transcript
 *  when the target bubble already carries a positive durable row id. Legacy and unnegotiated
 *  wires slice by full-transcript `count` and return `directThroughRowId: undefined`. */
export function resolveDirectCanonicalBranch(
  ownerRoute: SessionOwnerRoute | undefined,
  messages: ChatMessage[],
  messageId: string | undefined,
  historyRowId: null | number | undefined
): { directThroughRowId: number | undefined; localBranch: BranchMessage[] } {
  const isCanonicalWire =
    connectionWire(ownerRoute ?? primaryWireSource($primaryGatewayRoute.get(), $connection.get())) === 'canonical'
  const localBranch = messageId && historyRowId === undefined ? selectMessageBranch(messages, null, messageId) : []

  if (!isCanonicalWire || !messageId) {
    return { directThroughRowId: undefined, localBranch }
  }

  const fromHistory = positiveInteger(historyRowId)

  if (fromHistory !== undefined) {
    return { directThroughRowId: fromHistory, localBranch }
  }

  const localThroughRowId = localBranch.at(-1)?.source.id === messageId ? branchThroughRowId(localBranch) : undefined

  return { directThroughRowId: positiveInteger(localThroughRowId), localBranch }
}

export function resolveForkSeed(params: {
  branchedMessageCount: unknown
  effectiveBranchMessages: BranchMessage[]
  responseBranchMessagesLength: number
  throughMessageId: number | undefined
}): { forkMessageCount: number; messages: ChatMessage[] } {
  const visibleBranchCount = params.effectiveBranchMessages.filter(({ source }) => !source.hidden).length
  const isTruncatedCanonicalSeed =
    params.throughMessageId !== undefined &&
    params.responseBranchMessagesLength === 0 &&
    typeof params.branchedMessageCount === 'number' &&
    params.branchedMessageCount > params.effectiveBranchMessages.length

  return {
    forkMessageCount: isTruncatedCanonicalSeed ? (params.branchedMessageCount as number) : visibleBranchCount,
    messages: isTruncatedCanonicalSeed ? [] : params.effectiveBranchMessages.map(({ source }) => source)
  }
}

export const resolveThroughRowId = (throughMessageId: number | undefined, branchMessages: BranchMessage[]) =>
  throughMessageId ?? branchThroughRowId(branchMessages)

export const resolveBranchMessages = (
  directThroughRowId: number | undefined,
  localBranch: BranchMessage[],
  messages: ChatMessage[],
  authoritativeMessages: ChatMessage[] | null,
  messageId: string | undefined,
  historyRowId: null | number | undefined
): BranchMessage[] =>
  directThroughRowId !== undefined
    ? localBranch
    : selectMessageBranch(messages, authoritativeMessages, messageId, historyRowId)

export async function hydrateBranchAuthoritativeMessages(
  messageId: string | undefined,
  storedSessionId: null | string,
  directThroughRowId: number | undefined,
  ownerOrProfile: SessionOwnerRoute | null | string | undefined
): Promise<{ authoritativeMessages: ChatMessage[] | null; readError: unknown }> {
  if (!messageId || !storedSessionId || directThroughRowId !== undefined) {
    return { authoritativeMessages: null, readError: undefined }
  }

  try {
    const persisted = await getAllSessionMessages(storedSessionId, ownerOrProfile)
    const hydrated = toChatMessages(persisted.messages)

    return { authoritativeMessages: hydrated.length ? hydrated : null, readError: undefined }
  } catch (error) {
    // The branch RPC has a backend-side display projection fallback; a history page has none.
    return { authoritativeMessages: null, readError: error }
  }
}

export const isMissingBranchTarget = (
  messageId: string | undefined,
  directThroughRowId: number | undefined,
  branchMessages: BranchMessage[]
): boolean => Boolean(messageId && directThroughRowId === undefined && !branchMessages.length)

export const resolveBranchCount = (
  messageId: string | undefined,
  directThroughRowId: number | undefined,
  branchMessages: BranchMessage[]
): number | undefined => {
  if (!messageId) {
    return undefined
  }

  return directThroughRowId !== undefined ? Math.max(1, branchMessages.length) : branchMessages.length
}
