import { useStore } from '@nanostores/react'
import { useEffect, useMemo } from 'react'

import type { ArtifactRecord as IndexedItem } from '@/app/artifacts/artifact-utils'
import { useAgentRoutines } from '@/app/routines/routines-by-agent'
import type { CronJob } from '@/hermes'
import { $artifactRegistry, type ArtifactRecord } from '@/store/artifacts'
import { $activeConnectionId } from '@/store/connections'
import { $libraryItems, type IndexedChat, libraryItemsOf, ownerKeyOf, refreshLibraryItems } from '@/store/library-items'
import { $workingSessionIds } from '@/store/session-states'

import type { ChatOwner } from '../use-chat-owner'

import { $shownChatLinks, type ChatLink } from './chat-links'

export interface ChatItems {
  /** Pages, graphics and code the transcript promoted to artifacts (newest first). */
  artifacts: ArtifactRecord[]
  /** What Hermes made in this chat, from the list the Library shares (newest first). */
  files: IndexedItem[]
  /** Web links the chat's replies name, while its messages are on screen. */
  links: ChatLink[]
  chat: IndexedChat | undefined
  /** The routines of the chat's agent. */
  routines: CronJob[]
  /** Everything above: the one count the simple-mode button and the pane's head both show. */
  total: number
}

type ChatOwnItems = Omit<ChatItems, 'links' | 'routines' | 'total'>

const NONE: ChatOwnItems = { artifacts: [], files: [], chat: undefined }
const NO_LINKS: ChatLink[] = []

/** One chat's items: its artifacts from the transcript's registry, what Hermes made in it from the
 *  list the Library shares (store/library-items.ts), read from the machine that owns the chat; and
 *  its agent's routines, which a draft has too. */
export function useChatItems(sessionId: null | string, owner: ChatOwner): ChatItems {
  const active = useStore($activeConnectionId)
  const workingSessionIds = useStore($workingSessionIds)
  const listOwner = ownerKeyOf(owner.connectionId ?? active)
  const list = useStore($libraryItems)[listOwner] ?? libraryItemsOf(listOwner)
  const registry = useStore($artifactRegistry)
  const routines = useAgentRoutines(owner)
  const shown = useStore($shownChatLinks)
  const links = sessionId && shown.sessionId === sessionId ? shown.links : NO_LINKS
  const { row } = owner
  const isWorking = Boolean(sessionId && workingSessionIds.includes(sessionId))
  const rowId = row?.id ?? null
  const rowMessageCount = row?.message_count ?? 0
  const rowLastActive = row?.last_active ?? 0

  // The list is asked for again when the chat has moved on; a running turn asks once, when it ends.
  useEffect(() => {
    if (rowId && !isWorking) {
      void refreshLibraryItems('changed', listOwner)
    }
  }, [isWorking, listOwner, rowId, rowLastActive, rowMessageCount])

  // This panel follows its chat: it shows what the Library is still holding back.
  const chats = (list.waiting ?? list).chats

  const own = useMemo(() => {
    if (!sessionId) {
      return NONE
    }

    // Unknown (undefined) matches by id alone. A known owner is compared as the list names it, where
    // a row with no profile is the default's.
    const profile = owner.profile ?? (row ? row.profile : undefined)

    const chat = Object.values(chats).find(
      entry => entry.sessionId === sessionId && (profile === undefined || entry.profile === (profile || 'default'))
    )

    const artifacts = [...(registry[sessionId] ?? [])].sort((left, right) => right.updatedAt - left.updatedAt)

    return { artifacts, chat, files: chat?.items ?? [] }
  }, [chats, owner.profile, registry, row, sessionId])

  return {
    ...own,
    links,
    routines,
    total: own.artifacts.length + own.files.length + links.length + routines.length
  }
}
