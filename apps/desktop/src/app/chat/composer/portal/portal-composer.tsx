import { useAui, useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useDraftOwner } from '@/app/chat/sidebar/provisional-chats'
import { sessionCreatedThisRun } from '@/app/session/hooks/use-session-actions/created-this-run'
import { Slot as ContribSlot } from '@/contrib/react/slot'
import { useI18n } from '@/i18n'
import { iconSize, Loader2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { isFreshDraftScope } from '@/store/composer'
import { $interfaceMode } from '@/store/interface-mode'
import { DEFAULT_AGENT_DISPLAY_NAME } from '@/store/profile'

import { AttachmentList } from '../attachments'
import { COMPOSER_AREAS } from '../contrib'
import { ModelPill } from '../model-pill'
import { ReasoningPill } from '../reasoning-pill'
import { type ComposerScope, useComposerScope } from '../scope'

import { PortalPrimaryActions } from './portal-actions'
import { PortalAttachMenu } from './portal-attach-menu'
import { PortalDictationTranscript } from './portal-dictation-transcript'
import { PortalMicButton } from './portal-mic-button'
import { PortalLiveWords } from './portal-mic-waveform'
import { PortalMoreMenu } from './portal-more-menu'
import { PortalCyclingPlaceholder } from './portal-placeholder'
import { PortalVoiceOptionsMenu } from './portal-voice-options-menu'
import { PortalVoiceStrip, useAgentName } from './portal-voice-strip'
import type { PortalComposerProps } from './types'
import { usePortalAnnouncements } from './use-portal-announcements'
import { usePortalComposerExpanded } from './use-portal-composer-grown'
import { usePortalVoiceMetrics } from './use-portal-voice-metrics'

/** Dictation's words while it streams, then a spinner + "Transcribing" until the final transcript
 *  lands in the draft. The status region stays mounted so screen readers hear it appear. */
function DictationFeedback({ dictation }: Pick<PortalComposerProps, 'dictation'>) {
  const { t } = useI18n()
  const { activity, status } = dictation
  const pending = status === 'transcribing'

  return (
    <div className="portal-dictation-feedback" data-pending={pending ? '' : undefined}>
      {status !== 'idle' && <PortalDictationTranscript live={status === 'recording'} partial={activity.partial} />}
      <div className="portal-dictation-pending" data-slot="portal-dictation-pending" role="status">
        {pending && (
          <>
            <Loader2 aria-hidden className={cn('animate-spin', iconSize.sm)} />
            {t.composer.transcribing}
          </>
        )}
      </div>
    </div>
  )
}

/** Pure view flags, kept out of the component so its branch count stays flat. */
function composerView(state: {
  attachments: number
  composing: boolean
  dictating: boolean
  hasDraftContent: boolean
}) {
  return {
    // Dictation keeps the whole card: chips, the queued line and every control stay put.
    showAttachments: state.attachments > 0,
    // Any typed character takes the hint down, spaces and line breaks included. The break an emptied
    // editor keeps for its caret never reaches the text. An IME keeps its preedit in the editor
    // before committing it to composer state, so the text stays empty the whole time; the cycling
    // headline must not paint over that text either (#164399).
    showPlaceholder: !state.hasDraftContent && !state.dictating && !state.composing
  }
}

/** The name of the agent the next message goes to: the open chat's owner, or the agent a new chat is
 *  pinned to. An open chat whose owner is not known yet keeps the general name. */
function useRecipientName(scope: ComposerScope): string {
  const storedId = useStore(useSessionView().$storedId)
  const draft = useDraftOwner()
  const owner = scope.profile ? scope : draft
  const name = useAgentName(owner.profile, owner.connectionId)

  return storedId && !scope.profile ? DEFAULT_AGENT_DISPLAY_NAME : name
}

/** The chat's actual owner: a Bot chat's scope names it even while the active profile differs. */
function composerOwner(scope: ComposerScope, profile?: null | string) {
  return { connectionId: scope.connectionId ?? null, profile: scope.profile || profile }
}

/** Rotate starter phrases only on an untouched, idle, fresh empty chat (main or new tab/split). */
function placeholderStopped(state: {
  attachments: number
  busy: boolean
  conversationActive: boolean
  dictating: boolean
  empty: boolean
  messagesEmpty: boolean
  scopeKey: string
  touched: boolean
}): boolean {
  const freshScope =
    state.scopeKey === 'new' || isFreshDraftScope(state.scopeKey) || sessionCreatedThisRun(state.scopeKey)
  const freshChat = state.messagesEmpty && freshScope

  return (
    !freshChat ||
    state.touched ||
    !state.empty ||
    state.attachments > 0 ||
    state.dictating ||
    state.conversationActive ||
    state.busy
  )
}

/**
 * Everything inside the composer card, for the redesign only. Classic never mounts it.
 *
 * The card is Yuna's grid: the queued line, the attachment chips, then one lane of
 * `add · field · tools`. Simple's `Approvals off` chip is NOT here — it renders out in
 * `ChatBar`, under the card, so the card itself is always a single 52–54px bar.
 */
export function PortalComposer(props: PortalComposerProps) {
  const {
    attachments,
    autoSpeak,
    busy,
    canSteer,
    canSubmit,
    cardWaiting = false,
    composing,
    conversation,
    dictation,
    disabled,
    editorRef,
    hasComposerPayload,
    hideModelPill = false,
    input,
    model,
    onDictate,
    onInsertText,
    onOpenUrlDialog,
    onPickFiles,
    onPickFilesOrPhotos,
    onPickFolders,
    onPickImages,
    onQueue,
    onRemoveAttachment,
    onStartConversation,
    onSteer,
    onStop,
    onToggleAutoSpeak,
    profile,
    queuedOverlapsDrawer = false,
    queuedPrompts,
    scopeKey
  } = props
  const { t } = useI18n()
  const c = t.composer
  const advanced = useStore($interfaceMode) === 'advanced'
  const scope = useComposerScope()
  const { connectionId: effectiveConnectionId, profile: effectiveProfile } = composerOwner(scope, profile)
  const aui = useAui()
  // Subscribe only to the empty/non-empty boolean edge instead of full `composer.text` so typing
  // characters 2..N never re-renders the entire Portal composer card chrome.
  // Whitespace alone does not keep the dictation card in its two-row shape.
  const empty = useAuiState(selector => selector.composer.text.trim().length === 0)
  const hasDraftContent = useAuiState(selector => selector.composer.text.length > 0)
  // Subscribe to the per-session boolean atom instead of assistant-ui's thread selector so
  // streaming deltas (~30/s) and keystrokes never run a Proxy snapshot check here.
  const messagesEmpty = useStore(useSessionView().$messagesEmpty)
  // Track live draft length only while transcribing so idle typing never re-renders the card.
  const transcribingDraftLength = useAuiState(selector =>
    dictation.status === 'transcribing' ? selector.composer.text.length : -1
  )
  const getDraftLength = useCallback(() => aui.composer().getState().text.length, [aui])
  const grown = usePortalComposerExpanded(editorRef, attachments.length)
  const agent = useRecipientName(scope)
  const [touched, setTouched] = useState(false)
  const dictating = dictation.status !== 'idle'
  const { announce, region } = props

  useEffect(() => setTouched(false), [scopeKey])

  // Mount auto-focus is not a user interaction: the editor takes focus on every new chat, and
  // treating that as "touched" stopped the placeholder on its first frame. Latch only on a real
  // gesture or on a state the person caused (typing, a file, dictation, Talk, a running turn).
  useEffect(() => {
    if (attachments.length > 0 || dictating || conversation.active || busy) {
      setTouched(true)
    }
  }, [attachments.length, busy, conversation.active, dictating])

  usePortalVoiceMetrics({ autoSpeak })

  usePortalAnnouncements({
    announce,
    agentName: agent,
    attachments,
    busy,
    conversationActive: conversation.active,
    conversationMuted: conversation.muted,
    conversationStatus: conversation.status,
    getDraftLength,
    transcribingDraftLength,
    voiceStatus: dictation.status
  })

  // Automatic wake-ups (a blocked Kanban card, a background result) are the queue panel's to
  // label; the card's line previews only what the user queued themselves (HADESK-1478).
  const queued = queuedPrompts.find(entry => !entry.automatic)
  const view = composerView({ attachments: attachments.length, composing, dictating, hasDraftContent })

  if (conversation.active) {
    return (
      <div className="portal-composer-body" data-slot="portal-composer-body" data-voice-active>
        {/* What the caller is saying, until the chat shows it (a "You said" line or their prompt). */}
        <PortalLiveWords wordsStore={conversation.wordsStore} />
        <PortalVoiceStrip
          connectionId={effectiveConnectionId}
          conversation={conversation}
          disabled={disabled}
          profile={effectiveProfile}
        />
        {region}
      </div>
    )
  }

  return (
    <div
      className="portal-composer-body"
      data-dictating={dictating ? '' : undefined}
      data-empty={empty ? '' : undefined}
      data-expanded={grown || dictating ? '' : undefined}
      data-slot="portal-composer-body"
    >
      {queued && !queuedOverlapsDrawer && (
        <div className="portal-composer-queued" data-slot="portal-composer-queued">
          <span className="portal-composer-queued-label">{c.queuedForRun}</span>
          <span className="truncate">{queued.displayText || queued.text}</span>
        </div>
      )}
      {view.showAttachments && (
        <AttachmentList attachments={attachments} onRemove={onRemoveAttachment} portal />
      )}
      <div className="portal-composer-add flex items-center" data-slot="composer-leading-actions">
          <PortalAttachMenu
            advanced={advanced}
            disabled={disabled}
            onInsertText={onInsertText}
            onOpenUrlDialog={onOpenUrlDialog}
            onPickFiles={onPickFiles}
            onPickFilesOrPhotos={onPickFilesOrPhotos}
            onPickFolders={onPickFolders}
            onPickImages={onPickImages}
          />
          <ContribSlot area={COMPOSER_AREAS.leading} />
        </div>
      <div
        className={cn('portal-composer-field')}
        onInputCapture={() => setTouched(true)}
        onKeyDownCapture={() => setTouched(true)}
        onPointerDownCapture={() => setTouched(true)}
      >
        {input}
        <PortalCyclingPlaceholder
          agent={agent}
          scopeKey={scopeKey}
          stopped={placeholderStopped({
            attachments: attachments.length,
            busy,
            conversationActive: conversation.active,
            dictating,
            empty,
            messagesEmpty,
            scopeKey,
            touched
          })}
          visible={view.showPlaceholder}
        />
      </div>
      {/* Dictation on: the words stream in under the draft as they are spoken, and stay until the
          transcript takes their place in it (dictation off). Every control stays where it was. */}
      <DictationFeedback dictation={dictation} />
        <div className="portal-composer-tools" data-slot="composer-tools">
          {!hideModelPill && (
            <div className="portal-composer-model" data-slot="portal-composer-model-slot">
              <ModelPill disabled={disabled} model={model} />
              <ReasoningPill disabled={disabled} model={model} />
            </div>
          )}
          {/* Mic · `…` · primary move as one unit: when the lane wraps, the model pill keeps a line
              of its own instead of stranding Send under it. */}
          <div className="portal-composer-actions">
            <div className="portal-composer-voice" data-slot="portal-composer-voice">
              <PortalMicButton
                disabled={disabled}
                levelStore={dictation.activity.levelStore}
                onDictate={() => {
                  setTouched(true)
                  onDictate()
                }}
                status={dictation.status}
              />
              <PortalVoiceOptionsMenu
                autoSpeak={autoSpeak}
                disabled={disabled}
                onToggleAutoSpeak={onToggleAutoSpeak}
                profile={profile}
              />
            </div>
            <div className="portal-composer-more-slot">
              <PortalMoreMenu
                autoSpeak={autoSpeak}
                disabled={disabled}
                model={model}
                onToggleAutoSpeak={onToggleAutoSpeak}
                profile={profile}
              />
            </div>
            <div className="portal-composer-trail flex items-center" data-slot="composer-trailing-actions">
              <ContribSlot area={COMPOSER_AREAS.actions} />
              <PortalPrimaryActions
                busy={busy}
                canSteer={canSteer}
                canSubmit={canSubmit}
                cardWaiting={cardWaiting}
                disabled={disabled}
                hasComposerPayload={hasComposerPayload}
                onQueue={onQueue}
                onStartConversation={() => {
                  setTouched(true)
                  onStartConversation()
                }}
                onSteer={onSteer}
                onStop={onStop}
              />
            </div>
          </div>
        </div>
      <ContribSlot area={COMPOSER_AREAS.bottom} />
      {region}
    </div>
  )
}
