import { getAllSessionMessages } from '@/hermes'
import { type ChatMessage, messageRowIds, toChatMessages } from '@/lib/chat-messages'
import { connectionWire, primaryWireSource } from '@/store/connection-wire'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $connection } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'

import { branchThroughRowId, selectMessageBranch } from './branch-boundary'
import type { BranchMessage } from './utils'

const positiveInteger = (value: unknown): number | undefined =>
  typeof value === 'number' && Number.isInteger(value) && value > 0 ? value : undefined

const receiptMatchesFinalRow = (target: ChatMessage, finalRowId: number): boolean => {
  const turn = target.persistedTurn
  if (turn === undefined) {
    return !target.id.startsWith('assistant-stream-')
  }
  const turnIds = turn.row_ids.filter(id => positiveInteger(id) !== undefined)
  return (
    turn.complete === true &&
    positiveInteger(turn.final_assistant_row_id) === finalRowId &&
    turnIds.length > 0 &&
    Math.max(...turnIds) <= finalRowId
  )
}

const completeAssistantRowId = (target: ChatMessage, maxId: number, blockTail: boolean): number | undefined => {
  const settled =
    !blockTail && target.durableComplete === true && !target.interim && !target.interrupted && !target.recovered
  const lastTextIdx = settled ? target.parts.findLastIndex(part => part.type === 'text') : -1
  const lastText = lastTextIdx >= 0 ? target.parts[lastTextIdx] : undefined
  const lastRowId = lastText?.type === 'text' ? positiveInteger(lastText.sourceRowId) : undefined
  const trailingTool = target.parts.findLastIndex(part => part.type === 'tool-call') > lastTextIdx
  return lastRowId === maxId && !trailingTool && receiptMatchesFinalRow(target, lastRowId) ? lastRowId : undefined
}

const completeTargetRowId = (target: ChatMessage, isLast: boolean, sessionBusy: boolean): number | undefined => {
  const allIds = target.pending || target.error ? [] : messageRowIds(target)
  const maxId = allIds.length ? Math.max(...allIds) : undefined
  if (maxId === undefined) {
    return undefined
  }
  if (target.role === 'user') {
    return positiveInteger(target.rowId) === maxId ? maxId : undefined
  }
  return target.role === 'assistant' ? completeAssistantRowId(target, maxId, sessionBusy && isLast) : undefined
}

export const patchForkTileIfSeeded = (
  patchTile: (sessionId: string, patch: { runtimeId: string }) => void,
  routedSessionId: string,
  runtimeId: string,
  throughMessageId: number | undefined,
  forkSeed: { forkMessageCount: number; messages: ChatMessage[] }
): void => {
  if (throughMessageId === undefined || forkSeed.messages.length > 0 || forkSeed.forkMessageCount === 0) {
    patchTile(routedSessionId, { runtimeId })
  }
}

/** Skip full hydration only when the fork stays on canonical wire, is not from a history page,
 *  targets the main pane (not a tile), and hits a provably complete durable row. Otherwise
 *  returns `directThroughRowId: undefined` so the caller hydrates exactly as on main. */
export function resolveDirectCanonicalBranch(
  ownerRoute: SessionOwnerRoute | undefined,
  messages: ChatMessage[],
  messageId: string | undefined,
  historyRowId: null | number | undefined,
  opensInMainPane: boolean,
  sessionBusy: boolean
): { directThroughRowId: number | undefined; localBranch: BranchMessage[] } {
  const isCanonicalWire =
    connectionWire(ownerRoute ?? primaryWireSource($primaryGatewayRoute.get(), $connection.get())) === 'canonical'
  const localBranch = messageId && historyRowId === undefined ? selectMessageBranch(messages, null, messageId) : []

  if (!isCanonicalWire || !messageId || historyRowId !== undefined || !opensInMainPane) {
    return { directThroughRowId: undefined, localBranch }
  }

  const target = localBranch.at(-1)?.source
  const directThroughRowId =
    target?.id === messageId ? completeTargetRowId(target, target === messages.at(-1), sessionBusy) : undefined

  return { directThroughRowId, localBranch }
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
