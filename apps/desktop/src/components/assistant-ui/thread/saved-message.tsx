import { useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { createContext, type ReactNode, type RefObject, useContext, useEffect, useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useSavedMessages } from '@/app/chat/use-saved-messages'
import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { Bookmark, BookmarkFilled } from '@/lib/icons'
import { notifyError } from '@/store/notifications'
import { $savedMessageJump, type SavedMessage, type SavedMessageTarget, setMessageSaved } from '@/store/saved-messages'
import { ownerLookupSessionRows, sessionMatchesStoredId } from '@/store/session'
import { isSessionOwnerRoute, type SessionOwnerScope } from '@/store/session-request-router'

import { TIMELINE_REVEAL_EVENT, timelinePreview, type TimelineRevealRequest } from './timeline-data'

type Source = Omit<SavedMessageTarget, 'rowId'>
const SavedContext = createContext<{ source: Source; ids: Set<number> } | null>(null)

/** One read per transcript, not per message or streaming delta. */
export function SavedMessageProvider({ children, owner }: { children: ReactNode; owner: SessionOwnerScope }) {
  const view = useSessionView()
  const sessionId = useStore(view.$transcriptStoredId)
  const selected = useStore(view.$storedId)
  const route = isSessionOwnerRoute(owner) ? owner : undefined
  const saved = useSavedMessages(route)
  const value = useMemo(() => {
    if (!sessionId || sessionId !== selected || !saved || !route) {
      return null
    }

    return {
      source: { ...route, sessionId },
      ids: new Set(
        saved.rows
          .filter(
            row =>
              row.sessionId === sessionId &&
              (row.targetProfile ?? route.profile) === (route.targetProfile ?? route.profile)
          )
          .map(row => row.rowId)
      )
    }
  }, [sessionId, selected, saved, route])

  return <SavedContext.Provider value={value}>{children}</SavedContext.Provider>
}

export function SavedMessageButton({ role, text }: { role: SavedMessage['role']; text: string }) {
  const context = useContext(SavedContext)
  const { t } = useI18n()
  const rowId = useAuiState(state => state.message.metadata?.custom?.rowId as number | undefined)
  const timestamp = useAuiState(state => state.message.createdAt?.getTime())

  if (!context || !rowId || !text.trim()) {
    return null
  }
  const { source, ids } = context
  const saved = ids.has(rowId)
  const label = saved ? t.artifacts.removeBookmark : t.artifacts.saveMessage
  const Icon = saved ? BookmarkFilled : Bookmark

  function toggle(id: number) {
    const { sessionId, profile, connectionId } = source
    const row = ownerLookupSessionRows().find(
      item =>
        sessionMatchesStoredId(item, sessionId) &&
        (item.profile || 'default') === profile &&
        (item.connection_id || 'local') === connectionId
    )
    const item = {
      sessionId,
      role,
      rowId: id,
      timestamp: timestamp ?? Date.now(),
      title: row?.title || sessionId,
      preview: timelinePreview(text, 480)
    }
    if (!setMessageSaved(source, item, !saved)) {
      notifyError(null, t.artifacts.bookmarkFailed)
    }
  }

  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        aria-pressed={saved}
        className="pointer-events-auto size-5 pointer-coarse:size-11"
        onClick={event => {
          event.stopPropagation()
          toggle(rowId)
        }}
        size="icon"
        type="button"
        variant="ghost"
      >
        <Icon className="size-3.5" />
      </Button>
    </Tip>
  )
}

export function useSavedMessageJump(viewport: RefObject<HTMLElement | null>, visible: boolean) {
  const context = useContext(SavedContext)
  const { connectionId, profile, targetProfile, sessionId } = context?.source ?? {}
  const request = useStore($savedMessageJump)
  const { t } = useI18n()
  const missing = t.artifacts.bookmarkMissing

  useEffect(() => {
    const el = viewport.current
    if (
      !el ||
      !visible ||
      !request ||
      request.sessionId !== sessionId ||
      request.connectionId !== connectionId ||
      request.profile !== profile ||
      (request.targetProfile ?? request.profile) !== (targetProfile ?? profile)
    ) {
      return
    }
    const controller = new AbortController()
    const detail: TimelineRevealRequest = {
      id: `history:${request.rowId}`,
      rowId: request.rowId,
      signal: controller.signal,
      complete: id => {
        if (controller.signal.aborted || $savedMessageJump.get() !== request) {
          return
        }
        $savedMessageJump.set(null)
        const node = id && el.querySelector<HTMLElement>(`[data-message-id="${CSS.escape(id)}"]`)
        if (!node) {
          notifyError(null, missing)
          return
        }
        node.scrollIntoView?.({ block: 'center' })
        node.setAttribute('data-reply-highlight', '')
        window.setTimeout(() => node.removeAttribute('data-reply-highlight'), 1600)
      }
    }
    el.dispatchEvent(new CustomEvent(TIMELINE_REVEAL_EVENT, { detail }))

    return () => controller.abort()
  }, [connectionId, profile, targetProfile, sessionId, request, visible, viewport, missing])
}
