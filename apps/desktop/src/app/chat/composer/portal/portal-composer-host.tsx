import type { ReadableAtom } from 'nanostores'
import type { ReactNode, RefObject } from 'react'

import type { ComposerAttachment } from '@/store/composer'
import type { QueuedPromptEntry } from '@/store/composer-queue'

import type { ConversationStatus } from '../hooks/use-voice-conversation'
import type { ChatBarState, VoiceActivityState, VoiceStatus } from '../types'

import { PortalComposer } from './portal-composer'
import type { GeminiScreenShareControls } from './types'

/** The ChatBar → Portal boundary. Keeping the two grouped objects (conversation / dictation) here
 *  stops the already-long ChatBar from growing with the redesign's prop plumbing. */
interface PortalComposerHostProps {
  announce: (text: string) => void
  attachments: ComposerAttachment[]
  autoSpeak: boolean
  busy: boolean
  canSteer: boolean
  canSubmit: boolean
  cardWaiting: boolean
  cancelDictation: () => void
  /** True while an IME owns the editor; the Portal placeholder must stand down. */
  composing: boolean
  conversation: {
    levelStore: ReadableAtom<number>
    micLevelStore: ReadableAtom<number>
    muted: boolean
    end: () => Promise<void> | void
    start: () => Promise<void> | void
    stopTurn: () => void
    toggleMute: () => void
    status: ConversationStatus
    wordsStore: ReadableAtom<string>
  }
  conversationActive: boolean
  dictate: () => void
  disabled: boolean
  editorRef: RefObject<HTMLDivElement | null>
  guidedChat: boolean
  hasComposerPayload: boolean
  input: ReactNode
  model: ChatBarState['model']
  onEndConversation: () => void
  onInsertText: (text: string) => void
  onOpenUrlDialog: () => void
  onPickFiles?: () => void
  onPickFilesOrPhotos?: () => void
  onPickFolders?: () => void
  onPickImages?: () => void
  onQueue: () => void
  onRemoveAttachment?: (id: string) => void
  onStartConversation: () => void
  onSteer: () => void
  onStop: () => void
  onToggleAutoSpeak: () => void
  profile?: null | string
  queuedOverlapsDrawer: boolean
  screenShare?: GeminiScreenShareControls | null
  region: ReactNode
  queuedPrompts: QueuedPromptEntry[]
  scopeKey: string
  stopAndSend: () => void
  voiceActivityState: VoiceActivityState
  voiceStatus: VoiceStatus
}

export function PortalComposerHost(props: PortalComposerHostProps) {
  return (
    <PortalComposer
      announce={props.announce}
      attachments={props.attachments}
      autoSpeak={props.autoSpeak}
      busy={props.busy}
      canSteer={props.canSteer}
      canSubmit={props.canSubmit}
      cardWaiting={props.cardWaiting}
      composing={props.composing}
      conversation={{
        active: props.conversationActive,
        levelStore: props.conversation.levelStore,
        micLevelStore: props.conversation.micLevelStore,
        muted: props.conversation.muted,
        onEnd: props.onEndConversation,
        onStart: props.onStartConversation,
        onStopTurn: props.conversation.stopTurn,
        onToggleMute: props.conversation.toggleMute,
        screenShare: props.screenShare ?? undefined,
        status: props.conversation.status,
        wordsStore: props.conversation.wordsStore
      }}
      dictation={{
        activity: props.voiceActivityState,
        cancel: props.cancelDictation,
        status: props.voiceStatus,
        stop: props.dictate,
        stopAndSend: props.stopAndSend
      }}
      disabled={props.disabled}
      editorRef={props.editorRef}
      hasComposerPayload={props.hasComposerPayload}
      hideModelPill={props.guidedChat}
      input={props.input}
      model={props.model}
      onDictate={props.dictate}
      onInsertText={props.onInsertText}
      onOpenUrlDialog={props.onOpenUrlDialog}
      onPickFiles={props.onPickFiles}
      onPickFilesOrPhotos={props.onPickFilesOrPhotos}
      onPickFolders={props.onPickFolders}
      onPickImages={props.onPickImages}
      onQueue={props.onQueue}
      onRemoveAttachment={props.onRemoveAttachment}
      onStartConversation={props.onStartConversation}
      onSteer={props.onSteer}
      onStop={props.onStop}
      onToggleAutoSpeak={props.onToggleAutoSpeak}
      profile={props.profile}
      queuedOverlapsDrawer={props.queuedOverlapsDrawer}
      queuedPrompts={props.queuedPrompts}
      region={props.region}
      scopeKey={props.scopeKey}
    />
  )
}
