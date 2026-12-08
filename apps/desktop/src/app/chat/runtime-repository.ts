import { fromThreadMessageLike, getAutoStatus } from '@assistant-ui/core/internal'
import type { ExportedMessageRepository, ThreadMessage } from '@assistant-ui/react'
import { useMemo, useRef, useState } from 'react'

import { renderedRowIds } from '@/components/assistant-ui/thread/row-keys'
import type { ChatMessage } from '@/lib/chat-messages'
import { withUniqueToolCallIdsWithinMessage } from '@/lib/chat-messages'
import { coalesceToolOnlyAssistants, createToolMergeCache, toRuntimeMessage } from '@/lib/chat-runtime'

import { MessageIdAliases } from './message-id-aliases'

// The exact fallback status ExportedMessageRepository.fromBranchableArray uses.
// Normalization happens HERE, once per message, so the cached record below is
// already the final ThreadMessage the runtime consumes.
const FALLBACK_STATUS = getAutoStatus(false, false, false, false, undefined)

/**
 * ChatMessage[] -> assistant-ui message repository, with a WeakMap identity
 * cache so unchanged messages convert once (and a tool-merge cache that folds
 * tool-only assistant turns into their neighbour). Shared by the main chat's
 * runtime boundary and session tiles — one transcript pipeline, N surfaces.
 *
 * The cache stores NORMALIZED messages. `fromBranchableArray` maps the whole
 * array through `fromThreadMessageLike` on every call, so building the export
 * with it threw away the cache's reference identity once per streamed delta —
 * re-normalizing the entire settled transcript ~30x/s. Normalizing inside the
 * cache miss keeps identity stable for settled turns, which is what lets the
 * runtime reconcile detect that only the tail moved.
 *
 * Each message is handed to assistant-ui under its `aliases` id (see
 * MessageIdAliases): the id it was first shown under, so a settling turn's
 * stored re-read updates the mounted messages instead of replacing them.
 */
export function useRuntimeMessageRepository(
  messages: ChatMessage[],
  aliases?: MessageIdAliases
): ExportedMessageRepository {
  const cacheRef = useRef(new WeakMap<ChatMessage, ThreadMessage>())
  const presentedCacheRef = useRef(new WeakMap<ThreadMessage, ThreadMessage>())
  const toolMergeCacheRef = useRef(createToolMergeCache())
  const [ownAliases] = useState(() => new MessageIdAliases())
  const ledger = aliases ?? ownAliases

  return useMemo(() => {
    const rows: { message: ChatMessage; runtimeMessage: ThreadMessage }[] = []
    const seenIds = new Set<string>()

    for (const message of coalesceToolOnlyAssistants(messages, toolMergeCacheRef.current)) {
      // A repeated id is a transcript bug upstream, but it must not reach the
      // repository: MessageRepository throws on the second link ("A message
      // with the same id already exists in the parent tree") and takes the
      // whole workspace pane down with it. Keep the first occurrence — the
      // later copy carries the same id, so it is the row we already rendered.
      if (seenIds.has(message.id)) {
        continue
      }

      seenIds.add(message.id)

      const cachedMessage = cacheRef.current.get(message)

      let runtimeMessage = cachedMessage

      if (!runtimeMessage) {
        // Guard against two `tool-call` parts of one message sharing a
        // `toolCallId`: assistant-ui's `useResources` throws on the duplicate
        // key and crash-loops the renderer (#87857). Same class of defensive
        // dedup as the repeated-`message.id` skip above, one level down at the
        // parts. Only a cache miss needs it: the cached record is already the
        // normalized result, and rebuilding the parts array for every settled
        // row on each streamed delta is pure waste.
        const deduped = withUniqueToolCallIdsWithinMessage(message)

        runtimeMessage = fromThreadMessageLike(toRuntimeMessage(deduped), message.id, FALLBACK_STATUS)
        cacheRef.current.set(message, runtimeMessage)
      }

      rows.push({ message, runtimeMessage })
    }

    const presentedIds = ledger.resolve(
      rows.map(({ message, runtimeMessage }) => ({ id: message.id, rows: renderedRowIds(runtimeMessage) }))
    )

    const items: { message: ThreadMessage; parentId: string | null }[] = []
    const branchParentByGroup = new Map<string, string | null>()
    let visibleParentId: string | null = null
    let headId: string | null = null

    rows.forEach(({ message, runtimeMessage }, index) => {
      const id = presentedIds[index]!
      let parentId = visibleParentId

      if (message.role === 'assistant' && message.branchGroupId) {
        if (!branchParentByGroup.has(message.branchGroupId)) {
          branchParentByGroup.set(message.branchGroupId, visibleParentId)
        }

        parentId = branchParentByGroup.get(message.branchGroupId) ?? null
      }

      items.push({ message: presentedAs(presentedCacheRef.current, runtimeMessage, id), parentId })

      if (!message.hidden) {
        visibleParentId = id
        headId = id
      }
    })

    return { headId, messages: items }
  }, [ledger, messages])
}

// One aliased copy per normalized message, so an unchanged aliased row keeps its
// reference identity across builds just like an unaliased one.
function presentedAs(cache: WeakMap<ThreadMessage, ThreadMessage>, message: ThreadMessage, id: string): ThreadMessage {
  if (message.id === id) {
    return message
  }

  const cached = cache.get(message)

  if (cached?.id === id) {
    return cached
  }

  const presented = { ...message, id } as ThreadMessage
  cache.set(message, presented)

  return presented
}
