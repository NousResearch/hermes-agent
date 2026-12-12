import { useAui, useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { Slot as ContribSlot } from '@/contrib/react/slot'
import { useI18n } from '@/i18n'
import { AudioLines, iconSize } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $interfaceMode } from '@/store/interface-mode'

import { AttachmentList } from '../attachments'
import { COMPOSER_AREAS } from '../contrib'
import { useVoiceLivePrewarm } from '../hooks/use-voice-live-prewarm'
import { ModelPill } from '../model-pill'
import { ReasoningPill } from '../reasoning-pill'
import { type ComposerScope, useComposerScope } from '../scope'

import { PortalPrimaryActions } from './portal-actions'
import { PortalAttachMenu } from './portal-attach-menu'
import { PortalDictationStrip } from './portal-dictation-strip'
import { PortalDictationTranscript } from './portal-dictation-transcript'
import { PortalMicButton } from './portal-mic-button'
import { PortalMoreMenu } from './portal-more-menu'
import { PortalPlaceholder, useCyclingPlaceholder } from './portal-placeholder'
import { PortalVoiceOptionsMenu } from './portal-voice-options-menu'
import { PortalVoiceStrip, useAgentName } from './portal-voice-strip'
import { PORTAL_TIP_DELAY } from './tip'
import type { PortalComposerProps } from './types'
import { usePortalAnnouncements } from './use-portal-announcements'
import { usePortalComposerGrown } from './use-portal-composer-grown'
import { usePortalVoiceMetrics } from './use-portal-voice-metrics'


/** Pure view flags, kept out of the component so its branch count stays flat. */
function composerView(state: {
  attachments: number
  composing: boolean
  dictating: boolean
  hasTypedChar: boolean
  queued: boolean
}) {
  return {
    showAttachments: state.attachments > 0 && !state.dictating,
    // Any typed character takes the hint down, a space included, as in the classic editor
    // (`markEditorEmptiness`); only line breaks, which the editor's scaffolding can leave in an
    // emptied draft, keep it. An IME keeps its preedit in the editor before committing it to
    // composer state, so the text stays empty the whole time; the cycling headline must not
    // paint over that text either (#164399).
    showPlaceholder: !state.hasTypedChar && !state.dictating && !state.composing,
    showQueued: state.queued && !state.dictating
  }
}

/** The chat's actual owner: a Bot chat's scope names it even while the active profile differs. */
function composerOwner(scope: ComposerScope, profile?: null | string) {
  return { connectionId: scope.connectionId ?? null, profile: scope.profile || profile }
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
  // A stray newline is not a draft: the editor's own scaffolding (and a Shift+Enter the person
  // then undid) must not keep the dictation card in its two-row shape.
  const empty = useAuiState(selector => selector.composer.text.trim().length === 0)
  const hasTypedChar = useAuiState(selector => /[^\r\n]/.test(selector.composer.text))
  // Track live draft length only while transcribing so idle typing never re-renders the card.
  const transcribingDraftLength = useAuiState(selector =>
    dictation.status === 'transcribing' ? selector.composer.text.length : -1
  )
  const getDraftLength = useCallback(() => aui.composer().getState().text.length, [aui])
  const grown = usePortalComposerGrown(editorRef, attachments.length)
  const agent = useAgentName(effectiveProfile, effectiveConnectionId)
  const [touched, setTouched] = useState(false)
  // The folded tools panel: the bottom row keeps only this toggle and the primary
  // action; everything else (attach, model, voice, more) hides until expanded.
  const [toolsOpen, setToolsOpen] = useState(false)
  const prewarmVoice = useVoiceLivePrewarm(!disabled && !busy)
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

  const queued = queuedPrompts[0]
  const view = composerView({ attachments: attachments.length, composing, dictating, hasTypedChar, queued: Boolean(queued) })
  const placeholder = useCyclingPlaceholder({
    agent,
    scopeKey,
    stopped: touched || !empty || attachments.length > 0 || dictating || conversation.active || busy
  })

  if (conversation.active) {
    return (
      <div className="portal-composer-body" data-slot="portal-composer-body" data-voice-active>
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
      {view.showQueued && !queuedOverlapsDrawer && (
        <div className="portal-composer-queued" data-slot="portal-composer-queued">
          <span className="portal-composer-queued-label">{c.queuedForRun}</span>
          <span className="truncate">{queued.displayText || queued.text}</span>
        </div>
      )}
      {view.showAttachments && (
        <AttachmentList attachments={attachments} onRemove={onRemoveAttachment} portal />
      )}
      {/* The dictation strip IS the card's row: `+` and the tool lane stand down (Yuna's
          prototype hides `.add` and `.tools` in both dictating modes). */}
      {!dictating && toolsOpen && (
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
      )}
      <div
        className={cn('portal-composer-field')}
        onInputCapture={() => setTouched(true)}
        onKeyDownCapture={() => setTouched(true)}
        onPointerDownCapture={() => setTouched(true)}
      >
        {input}
        {view.showPlaceholder && <PortalPlaceholder {...placeholder} />}
      </div>
      {!dictating && (
        <div className="portal-composer-tools" data-slot="composer-tools">
          {toolsOpen && !hideModelPill && (
            <div className="portal-composer-model" data-slot="portal-composer-model-slot">
              <ModelPill disabled={disabled} model={model} />
              <ReasoningPill disabled={disabled} model={model} />
            </div>
          )}
          {/* Mic · `…` · primary move as one unit. The lane is nowrap (portal-composer.css):
              the model pill truncates before anything wraps under a second line. */}
          <div className="portal-composer-actions">
            {toolsOpen && (
              <div className="portal-composer-voice" data-slot="portal-composer-voice">
                <PortalMicButton disabled={disabled} onDictate={() => { setTouched(true); onDictate() }} status={dictation.status} />
                <PortalTalkButton disabled={disabled} onStart={() => { setTouched(true); onStartConversation() }} prewarm={prewarmVoice} />
                <PortalVoiceOptionsMenu
                  autoSpeak={autoSpeak}
                  disabled={disabled}
                  onToggleAutoSpeak={onToggleAutoSpeak}
                  profile={profile}
                />
              </div>
            )}
            {toolsOpen && (
              <div className="portal-composer-more-slot">
                <PortalMoreMenu
                  autoSpeak={autoSpeak}
                  disabled={disabled}
                  model={model}
                  onToggleAutoSpeak={onToggleAutoSpeak}
                  profile={profile}
                />
              </div>
            )}
            <div className="portal-composer-trail flex items-center" data-slot="composer-trailing-actions">
              <ContribSlot area={COMPOSER_AREAS.actions} />
              {/* The only door to the folded controls: expand/collapse the tools panel. */}
              <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.moreOptions} placement="control">
                <Button
                  aria-expanded={toolsOpen}
                  aria-label={c.moreOptions}
                  className={cn(GHOST_ICON_BTN, 'portal-composer-tools-toggle')}
                  disabled={disabled}
                  onClick={() => setToolsOpen(value => !value)}
                  size="icon"
                  type="button"
                  variant="ghost"
                >
                  <Codicon name={toolsOpen ? 'chevron-right' : 'chevron-left'} size="1rem" />
                </Button>
              </Tip>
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
      )}
      {/* The streamed words ride in above the strip; the draft stays in the editor above them. */}
      {dictating && (
        <>
          <PortalDictationTranscript live={dictation.status === 'recording'} partial={dictation.activity.partial} />
          <PortalDictationStrip
            activity={dictation.activity}
            cancel={() => {
              announce(c.dictationCanceled)
              dictation.cancel()
            }}
            onStop={dictation.stop}
            onStopAndSend={dictation.stopAndSend}
          />
        </>
      )}
      <ContribSlot area={COMPOSER_AREAS.bottom} />
      {region}
    </div>
  )
}

/** Voice conversation entry — moved off the primary circle into the expanded tools panel. */
function PortalTalkButton({ disabled, onStart, prewarm }: { disabled: boolean; onStart: () => void; prewarm: () => void }) {
  const { t } = useI18n()
  const c = t.composer

  return (
    <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.talkToHermes} placement="control">
      <Button
        aria-label={c.talkToHermes}
        className={GHOST_ICON_BTN}
        disabled={disabled}
        onClick={onStart}
        onFocus={prewarm}
        onPointerEnter={prewarm}
        size="icon"
        type="button"
        variant="ghost"
      >
        <AudioLines className={iconSize.sm} />
      </Button>
    </Tip>
  )
}
