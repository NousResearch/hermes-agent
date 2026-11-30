import type { ChatMessage } from '@/lib/chat-messages'
import { notify } from '@/store/notifications'

import { branchThroughRowId } from './branch-boundary'
import { toBranchMessages } from './utils'

export type LiveBranchSnapshot = 'completed' | 'progress'

export function branchRpc(count: number | undefined, snapshot: LiveBranchSnapshot | undefined) {
  return count === undefined && !snapshot ? 'session.branch_whole' : 'session.branch'
}

export function selectedLiveBranch(messages: ChatMessage[], messageId: string | undefined) {
  const index = messages.findIndex(message => message.id === messageId)
  const prefix = toBranchMessages(messages.slice(0, index + 1))

  return prefix.at(-1)?.source.id === messageId && branchThroughRowId(prefix) ? prefix : null
}

export function branchUsesForeground(snapshot: string | undefined, parent: string | null, current: string | null) {
  return !snapshot && parent !== null && parent === current
}

export function mayRetryBranchWithLegacyMethod(snapshot: string | undefined, missingMethod: boolean) {
  return !snapshot && missingMethod
}

interface LiveBranchSelection {
  messages: ChatMessage[]
  messageId: string | undefined
  describe: Promise<{ capabilities?: string[] }>
  contextDrift?: () => string | null
  copy: { sessionBusy: string; branchStopCurrent: string; nothingToBranch: string; branchNoText: string }
}

export async function resolveLiveBranch({ messages, messageId, describe, contextDrift, copy }: LiveBranchSelection) {
  const snapshot: LiveBranchSnapshot = messageId ? 'completed' : 'progress'
  const prefix = messageId ? selectedLiveBranch(messages, messageId) : []
  const owner = await describe.catch(() => null)

  if (!Array.isArray(owner?.capabilities) || !owner.capabilities.includes(`branch-${snapshot}-v1`)) {
    notify({ kind: 'warning', title: copy.sessionBusy, message: copy.branchStopCurrent })

    return null
  }

  if (contextDrift?.()) { return null }

  if (!prefix) {
    notify({ kind: 'warning', title: copy.nothingToBranch, message: copy.branchNoText })
  }

  return prefix ? { prefix, snapshot } : null
}
