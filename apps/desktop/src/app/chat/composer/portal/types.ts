import type { ReadableAtom } from 'nanostores'
import type { ReactNode, RefObject } from 'react'

import type { ComposerAttachment } from '@/store/composer'
import type { QueuedPromptEntry } from '@/store/composer-queue'

import type { ConversationStatus } from '../hooks/use-voice-conversation'
import type { ChatBarState, VoiceActivityState, VoiceStatus } from '../types'

/** The redesign composer's whole surface. Classic keeps its own tree and never reads this. */
export interface PortalComposerProps {
  announce: (text: string) => void
  attachments: ComposerAttachment[]
  autoSpeak: boolean
  busy: boolean
  canSteer: boolean
  canSubmit: boolean
  cardWaiting?: boolean
  /** True while an IME owns the editor: its uncommitted preedit must not be covered. */
  composing: boolean
  conversation: PortalConversation
  dictation: PortalDictation
  disabled: boolean
  editorRef: RefObject<HTMLDivElement | null>
  hasComposerPayload: boolean
  /** The visible editor and its directive state, built by ChatBar. */
  input: ReactNode
  model: ChatBarState['model']
  onDictate: () => void
  onInsertText: (text: string) => void
  onOpenUrlDialog: () => void
  onPickFiles?: () => void
  onPickFilesOrPhotos?: () => void
  onPickFolders?: () => void
  onPickImages?: () => void
  onQueue: () => void
  onRemoveAttachment?: (id: string) => void
  onStartConversation: () => void
  onSteer?: () => void
  onStop: () => void
  onToggleAutoSpeak: () => void
  profile?: null | string
  /** The one polite region, owned above both composer bodies so the Stop/Esc halt can write to it. */
  region: ReactNode
  queuedPrompts: QueuedPromptEntry[]
  /** True when the status drawer above the card already lists the queue, so the card must not
   *  repeat it (HADESK-378 #16). */
  queuedOverlapsDrawer?: boolean
  /** Resets the cycling placeholder for a fresh draft / another chat. */
  scopeKey: string
  hideModelPill?: boolean
}

export interface GeminiScreenShareControls {
  active: boolean
  available: boolean
  onStart: () => void
  onStop: () => void
}

export interface PortalConversation {
  active: boolean
  levelStore: ReadableAtom<number>
  /** The user's mic loudness 0..1 (the strip's waveform); `levelStore` can follow the reply instead. */
  micLevelStore: ReadableAtom<number>
  muted: boolean
  /** Gemini Live screen sharing; absent unless a connected Gemini call can share. */
  screenShare?: GeminiScreenShareControls
  onEnd: () => void
  onStart: () => void
  onStopTurn: () => void
  onToggleMute: () => void
  status: ConversationStatus
  /** What the user is saying that is not in the chat yet (display only; '' when nothing is). */
  wordsStore: ReadableAtom<string>
}

export interface PortalDictation {
  activity: VoiceActivityState
  cancel: () => void
  /** Stop and transcribe into the draft. */
  stop: () => void
  status: VoiceStatus
  stopAndSend: () => void
}
