import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import type { ArtifactRecord as IndexedItem } from '@/app/artifacts/artifact-utils'
import { chatKey, type IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { useAgentRoutines } from '@/app/routines/routines-by-agent'
import type { CronJob } from '@/hermes'
import { $artifactRegistry, type ArtifactRecord } from '@/store/artifacts'
import { $activeConnectionId } from '@/store/connections'
import { $itemIndex, ensureChatIndexed, ownerKeyOf, peekOwnerIndex } from '@/store/item-index'
import { $workingSessionIds } from '@/store/session-states'

import type { ChatOwner } from '../use-chat-owner'

export interface ChatItems {
  /** Pages, graphics and code the transcript promoted to artifacts (newest first). */
  artifacts: ArtifactRecord[]
  /** Images and files from the shared item index (newest first). */
  files: IndexedItem[]
  links: IndexedItem[]
  chat: IndexedChat | undefined
  /** The routines of the chat's agent. */
  routines: CronJob[]
  /** Everything above: the one count the simple-mode button and the pane's head both show. */
  total: number
}

type ChatOwnItems = Omit<ChatItems, 'routines' | 'total'>

const NONE: ChatOwnItems = { artifacts: [], files: [], links: [], chat: undefined }

/** One chat's items: its artifacts from the transcript's registry, its images, files and links from
 *  the item index the Library shares (store/item-index.ts), read from the index of the machine that
 *  owns the chat and indexed on first sight when the index has not read it yet; and its agent's
 *  routines, which a draft has too. */
export function useChatItems(sessionId: null | string, owner: ChatOwner): ChatItems {
  const active = useStore($activeConnectionId)
  const workingSessionIds = useStore($workingSessionIds)
  const indexOwner = ownerKeyOf(owner.connectionId ?? active)
  const index = useStore($itemIndex)[indexOwner] ?? peekOwnerIndex(indexOwner)
  const registry = useStore($artifactRegistry)
  const routines = useAgentRoutines(owner)
  const { row } = owner
  const rowRef = useRef(row)
  rowRef.current = row
  const [failedRow, setFailedRow] = useState<typeof row>(undefined)
  const retryVersionRef = useRef(0)
  const lastRetriedRowRef = useRef<typeof row>(undefined)
  const isWorking = Boolean(sessionId && workingSessionIds.includes(sessionId))
  const rowId = row?.id ?? null
  const rowProfile = row?.profile ?? ''
  const rowConnectionId = row?.connection_id ?? ''
  const rowMessageCount = row?.message_count ?? 0
  const rowLastActive = row?.last_active ?? 0
  const targetChatKey = rowId
    ? chatKey(ownerKeyOf(rowConnectionId || indexOwner), rowProfile || 'default', rowId)
    : null

  if (failedRow && failedRow !== row && lastRetriedRowRef.current !== row) {
    lastRetriedRowRef.current = row
    retryVersionRef.current += 1
  }

  const retryVersion = retryVersionRef.current
  useEffect(() => {
    const currentRow = rowRef.current

    if (!currentRow || !rowId || !targetChatKey) {
      return
    }

    // Live items enter via recordChatMessages while a turn streams: defer REST
    // re-indexing until the turn becomes idle only when a transcript-backed entry
    // (marker !== null) already exists for this exact connection + profile + session.
    const cached = peekOwnerIndex(indexOwner).snapshot.chats[targetChatKey]
    const hasCached = Boolean(cached && cached.marker !== null)

    if (isWorking && hasCached) {
      return
    }

    let cancelled = false

    void ensureChatIndexed(currentRow, indexOwner).then(ok => {
      if (cancelled) {
        return
      }

      setFailedRow(ok ? undefined : currentRow)
    })

    return () => {
      cancelled = true
    }
  }, [
    indexOwner,
    isWorking,
    retryVersion,
    rowConnectionId,
    rowId,
    rowLastActive,
    rowMessageCount,
    rowProfile,
    targetChatKey
  ])
  const own = useMemo(() => {
    if (!sessionId) {
      return NONE
    }

    // Unknown (undefined) matches by id alone. A known owner is compared as the index stores it, where
    // a row with no profile is the default's.
    const profile = owner.profile ?? (row ? row.profile : undefined)

    const chat = Object.values(index.snapshot.chats).find(
      entry => entry.sessionId === sessionId && (profile === undefined || entry.profile === (profile || 'default'))
    )

    const items = chat?.items ?? []
    const artifacts = [...(registry[sessionId] ?? [])].sort((left, right) => right.updatedAt - left.updatedAt)
    const files = items.filter(item => item.kind !== 'link')
    const links = items.filter(item => item.kind === 'link')

    return { artifacts, files, links, chat }
  }, [index.snapshot.chats, owner.profile, registry, row, sessionId])

  return {
    ...own,
    routines,
    total: own.artifacts.length + own.files.length + own.links.length + routines.length
  }
}
