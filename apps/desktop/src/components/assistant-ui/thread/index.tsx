import './redesign.css'

import { useStore } from '@nanostores/react'
import { createContext, memo, useCallback, useContext, useMemo, useRef, useState } from 'react'

import { ChatEmptySlot } from '@/components/assistant-ui/chat-empty-slot'
import { AssistantMessage } from '@/components/assistant-ui/thread/assistant-message'
import { bindChatEmptyOwner } from '@/components/assistant-ui/thread/empty-host'
import { ThreadMessageList } from '@/components/assistant-ui/thread/list'
import { BackgroundResumeNotice, CenteredThreadSpinner } from '@/components/assistant-ui/thread/status'
import { SystemMessage } from '@/components/assistant-ui/thread/system-message'
import { ThreadTimeline } from '@/components/assistant-ui/thread/timeline'
import { useTranscriptWindow } from '@/components/assistant-ui/thread/transcript-window'
import { type RestoreMessageTarget } from '@/components/assistant-ui/thread/types'
import { useDelayedLoading } from '@/components/assistant-ui/thread/use-delayed-loading'
import { UserEditComposer } from '@/components/assistant-ui/thread/user-edit-composer'
import { UserMessage } from '@/components/assistant-ui/thread/user-message'
import { Intro, type IntroProps } from '@/components/chat/intro'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import type { HermesGateway } from '@/hermes'
import { useI18n } from '@/i18n'
import { type ChatMessage, messageRowIds } from '@/lib/chat-messages'
import { $webappSignedOut } from '@/store/boot'
import { notifyError } from '@/store/notifications'

type ThreadLoadingState = 'response' | 'session'

interface ThreadEditContextValue {
  cwd: string | null
  gateway: HermesGateway | null
  sessionId: string | null
}

// Edit-composer context. The composer only exists while a message is being
// edited, and it mounts deep inside the memo'd ThreadMessageList, so the
// edit context can neither ride the component-map memo deps (that remints
// the component types on every session switch and remounts the outgoing
// transcript) nor sit in a render-time ref (a mounted composer never
// re-reads it when a same-session change leaves every list prop
// referentially equal). Context solves both: the component type stays
// stable, and a changed value propagates straight to the mounted consumer.
const ThreadEditContext = createContext<ThreadEditContextValue>({ cwd: null, gateway: null, sessionId: null })

interface ThreadProps {
  clampToComposer?: boolean
  cwd?: string | null
  gateway?: HermesGateway | null
  intro?: IntroProps
  loading?: ThreadLoadingState
  /** `historyRowId` is set for a bubble on a history page: see historyBranchRowId. */
  onBranchInNewChat?: (messageId: string, historyRowId?: null | number, worktree?: boolean) => void
  onCancel?: () => Promise<void> | void
  onDismissError?: (messageId: string) => void
  onRestoreToMessage?: (messageId: string, target?: RestoreMessageTarget) => Promise<void> | void
  /** Reload from a failed-turn notice's anchor. The prompt action re-admits the
   *  turn it closes (prompt + original attachment refs), never a newer one. */
  onRetryFailedTurn?: (parentId: string | null) => Promise<void> | void
  sessionId?: string | null
  sessionKey?: string | null
  scrollProfile?: string
}

// A history page (a timeline-rail jump) is a display window, not the live
// transcript, so its bubbles are named to Branch by the last durable row they
// show; the branch is then cut from the full transcript at the bubble showing
// that row, never by the bubble's position on the page. Null for a page bubble
// with no row (nothing to branch from).
function historyBranchRowId(page: readonly ChatMessage[], messageId: string): null | number {
  const message = page.find(candidate => candidate.id === messageId)
  const rows = message ? messageRowIds(message) : []

  return rows.length ? Math.max(...rows) : null
}

// memo'd on purpose, and load-bearing for session-switch cost. ChatView
// re-renders on every route change (it reads `location`), and this subtree is
// the entire transcript — without a bail-out here the router's context update
// rebuilds every message of the OUTGOING thread before it is replaced. The
// props above are all stable across a plain re-render (see the component-map
// and loadingIndicator memos below), so the only thing that gets through is a
// genuine change.
export const Thread = memo(function Thread({
  clampToComposer = false,
  cwd = null,
  gateway = null,
  intro,
  loading,
  onBranchInNewChat,
  onCancel,
  onDismissError,
  onRestoreToMessage,
  onRetryFailedTurn,
  sessionId = null,
  scrollProfile,
  sessionKey
}: ThreadProps) {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const { currentMessages, isHistorical } = useTranscriptWindow()
  // A signed-out Webapp tab keeps no conversation on the page under its sign-in view; the
  // Messages mount again from the session once the tab signs back in.
  const signedOut = useStore($webappSignedOut)
  // A warm/cached switch lands inside this quiet window, so it never flashes a
  // spinner on the way to its transcript. Slow loads still get the loader.
  const showSessionSpinner = useDelayedLoading(loading === 'session')

  // A history page is read-only except Branch, which copies the full transcript
  // through the clicked row. Restore stays live-only: it rewinds the live chat.
  if (isHistorical) {
    onCancel = undefined
    onDismissError = undefined
    onRestoreToMessage = undefined
    onRetryFailedTurn = undefined
  }

  const [restoreConfirmTarget, setRestoreConfirmTarget] = useState<
    (RestoreMessageTarget & { messageId: string }) | null
  >(null)

  const closeRestoreConfirm = useCallback(() => setRestoreConfirmTarget(null), [])

  const confirmRestore = useCallback(() => {
    if (!restoreConfirmTarget || !onRestoreToMessage) {
      throw new Error('Restore is unavailable for this message.')
    }

    const { messageId, text, userOrdinal } = restoreConfirmTarget

    closeRestoreConfirm()
    void Promise.resolve(onRestoreToMessage(messageId, { text, userOrdinal })).catch((error: unknown) => {
      notifyError(error, 'Restore failed')
    })
  }, [closeRestoreConfirm, onRestoreToMessage, restoreConfirmTarget])

  const requestRestoreConfirm = useCallback((messageId: string, target: RestoreMessageTarget) => {
    setRestoreConfirmTarget({ messageId, ...target })
  }, [])

  // The values in this map are component *types*: when their identity
  // changes, React unmounts and remounts every visible message — async
  // re-rendered parts (shiki code blocks) collapse and re-expand, so the
  // whole thread visibly jumps. Parents re-render on unrelated state
  // (e.g. the 15s status-snapshot poll in the desktop controller) and
  // can't be trusted to keep callback identities stable (see #38333), so
  // route the callbacks through a ref instead of listing them as memo
  // deps. Only their definedness stays a dep — it gates UI (the user
  // Stop button, the restore-confirm affordance). Assigned during render
  // (the useStoreSelector pattern) so the ref never lags a render.
  //
  // cwd / gateway / sessionId stay OUT of the memo deps for the same
  // reason: all three change on EVERY session switch, so listing them
  // re-minted these types mid-switch and remounted the entire OUTGOING
  // transcript — thousands of renders of a thread that was about to be
  // replaced, all of it before the resume RPC had even been sent. They
  // reach the edit composer through ThreadEditContext instead (see above).
  const callbacks = {
    historyPage: isHistorical ? currentMessages : null,
    onBranchInNewChat,
    onCancel,
    onDismissError,
    onRestoreToMessage,
    onRetryFailedTurn
  }

  const callbacksRef = useRef(callbacks)
  callbacksRef.current = callbacks

  // Only changes identity when one of the three values does, so Thread
  // re-renders for unrelated reasons never re-render the composer.
  const editContext = useMemo(() => ({ cwd, gateway, sessionId }), [cwd, gateway, sessionId])

  const hasBranchInNewChat = Boolean(onBranchInNewChat)
  const hasCancel = Boolean(onCancel)
  const hasDismissError = Boolean(onDismissError)
  const hasRestoreToMessage = Boolean(onRestoreToMessage)
  const hasRetryFailedTurn = Boolean(onRetryFailedTurn)

  const messageComponents = useMemo(
    () => ({
      AssistantMessage: () => (
        <AssistantMessage
          onBranchInNewChat={
            hasBranchInNewChat
              ? (messageId, worktree) => {
                  const { historyPage, onBranchInNewChat: branch } = callbacksRef.current
                  const rowId = historyPage ? historyBranchRowId(historyPage, messageId) : undefined

                  // A plain branch keeps its original call shape; only the worktree fork adds the flag.
                  if (worktree) {
                    branch?.(messageId, rowId, true)
                  } else if (historyPage) {
                    branch?.(messageId, rowId)
                  } else {
                    branch?.(messageId)
                  }
                }
              : undefined
          }
          onDismissError={hasDismissError ? messageId => callbacksRef.current.onDismissError?.(messageId) : undefined}
        />
      ),
      SystemMessage: () => (
        <SystemMessage
          onRetryFailedTurn={
            hasRetryFailedTurn ? parentId => callbacksRef.current.onRetryFailedTurn?.(parentId) : undefined
          }
        />
      ),
      UserEditComposer: () => {
        const { cwd: editCwd, gateway: editGateway, sessionId: editSessionId } = useContext(ThreadEditContext)

        return <UserEditComposer cwd={editCwd} gateway={editGateway} sessionId={editSessionId} />
      },
      UserMessage: () => (
        <UserMessage
          onCancel={hasCancel ? () => callbacksRef.current.onCancel?.() : undefined}
          onRequestRestoreConfirm={hasRestoreToMessage ? requestRestoreConfirm : undefined}
        />
      )
    }),
    [hasBranchInNewChat, hasCancel, hasDismissError, hasRestoreToMessage, hasRetryFailedTurn, requestRestoreConfirm]
  )

  // Core's splash belongs to a fresh draft; a session that exists but has
  // nothing in it yet gets whichever plugin owns it. The slot often renders
  // nothing, which costs an empty container — harmless, since there is no
  // content to lay out until the first message swaps this branch out.
  // A routing switch empties the viewport while the next transcript loads. The
  // empty slot is the session's landing/empty state, not a loading state: it
  // must not paint for those frames or the switch reads as "this chat is
  // empty" before its messages arrive (HADESK-620).
  const emptyBody =
    loading === 'session' ? null : intro ? <Intro {...intro} /> : sessionId ? <ChatEmptySlot sessionId={sessionId} /> : null

  const emptyPlaceholder = emptyBody ? (
    <div
      className="flex min-h-0 w-full flex-col items-center justify-center pt-[var(--composer-measured-height)]"
      data-chat-empty-host={intro ? undefined : ''}
      ref={intro ? undefined : bindChatEmptyOwner}
    >
      {emptyBody}
    </div>
  ) : undefined

  // Stable element identity, for the same reason the component map above is
  // memoized: this is a prop of the memo'd ThreadMessageList, so a fresh
  // element every render defeats the bail-out and drags the whole transcript
  // into the switch's render pass. It takes no props, so one element is
  // always correct.
  const loadingIndicator = useMemo(() => <BackgroundResumeNotice />, [])

  return (
    <ThreadEditContext.Provider value={editContext}>
      <div
        className="relative grid h-full min-h-0 max-w-full grid-rows-[minmax(0,1fr)] overflow-hidden bg-transparent contain-[layout_paint]"
        data-slot="thread"
      >
        {!signedOut && (
          <>
            <ThreadMessageList
              clampToComposer={clampToComposer}
              components={messageComponents}
              emptyPlaceholder={emptyPlaceholder}
              loadingIndicator={loadingIndicator}
              scrollProfile={scrollProfile}
              sessionId={sessionId}
              sessionKey={sessionKey}
              sessionLoading={loading === 'session'}
            />
            {showSessionSpinner && <CenteredThreadSpinner />}
            <ThreadTimeline />
          </>
        )}
        <ConfirmDialog
          confirmLabel={copy.restoreConfirm}
          description={copy.restoreBody}
          destructive
          onClose={closeRestoreConfirm}
          onConfirm={confirmRestore}
          open={Boolean(restoreConfirmTarget)}
          title={copy.restoreTitle}
        />
      </div>
    </ThreadEditContext.Provider>
  )
})
