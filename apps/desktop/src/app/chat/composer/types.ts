import type { ReadableAtom } from 'nanostores'
import type { ReactNode } from 'react'

import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'
import type { HermesGateway, ResolvedOwner } from '@/hermes'
import type { VoiceAside } from '@/lib/voice-aside'

import type { ChatConnectionStatus } from '../connection-status'
import type { DroppedFile } from '../hooks/use-composer-actions'

export interface ContextSuggestion {
  text: string
  display: string
  meta?: string
}

export interface QuickModelOption {
  provider: string
  providerName: string
  model: string
}

export interface ChatBarState {
  model: {
    model: string
    provider: string
    canSwitch: boolean
    loading?: boolean
    quickModels?: QuickModelOption[]
    /** Reused status-bar dropdown (built with gateway + selectModel upstream). */
    modelMenuContent?: ReactNode
    /** The reasoning pill's dropdown (same host + controller as the model menu). */
    reasoningMenuContent?: ReactNode
    /** False when the catalog says the active model has no reasoning control;
     *  undefined while unknown (loading) so the pill stays put. */
    supportsReasoning?: boolean
    /** The level `agent.reasoning_overrides` sets for this model: its default instead of the profile's. */
    configuredEffort?: null | string
    supportsFast?: boolean
    supportsUltrafast?: boolean
    /** This account's budget for a `…-900k` large-context pick (`capabilities.context_window`). */
    contextWindow?: null | number
    /** Every id the current provider's endpoint lists: what tells `<model>/<account>` from `<vendor>/<model>`. */
    listedModels?: readonly string[]
    /** The provider's published retirement day for this model (`YYYY-MM-DD`). */
    retiresOn?: string
  }
  tools: { enabled: boolean; label: string; suggestions?: ContextSuggestion[] }
  voice: { enabled: boolean; active: boolean }
}

export interface ChatBarProps {
  busy: boolean
  disabled: boolean
  /** This chat's own machine: whether Send is held, its name, and the inline
   *  unreachable notice above the composer (app/chat/connection-status). */
  connection?: ChatConnectionStatus
  focusKey?: string | null
  /** Durable scope for the current sessionless new-chat lifecycle. */
  freshDraftKey?: string
  state: ChatBarState
  gateway?: HermesGateway | null
  queueSessionKey?: string | null
  /** The routed session's transcript/runtime is still being resumed. The draft stays editable, but
   *  runtime-bound actions (send, model switch) are held and the queue does not auto-drain into a
   *  runtime that may still be the previous chat's. */
  sessionLoading?: boolean
  sessionId?: string | null
  /** The tile's routed profile: scopes the slash palette while a draft has no session yet. */
  profile?: string | null
  cwd?: string | null
  /** The redesign's empty-chat landing around the composer: the greeting that sits above it, moving
   *  with it wherever it docks. */
  landing?: { above: ReactNode }
  // `advance`: an interrupt that exists to reach the queue (Send now), not a person's Stop.
  onCancel: (intent?: 'advance') => Promise<void> | void
  onChangeCwd?: (cwd: string, sessionId?: string) => Promise<void>
  onAddContextRef?: (refText: string, label?: string, detail?: string) => void
  onAddUrl?: (url: string) => void
  onAttachImageBlob?: (blob: Blob, isCurrent?: () => boolean) => Promise<boolean | void> | boolean | void
  onAttachDroppedItems?: (candidates: DroppedFile[], isCurrent?: () => boolean) => Promise<boolean | void> | boolean | void
  onAttachPastedText?: (text: string) => Promise<boolean> | boolean
  onPasteClipboardImage?: (opts?: { silent?: boolean }) => Promise<boolean> | void
  onPickFiles?: () => void
  onPickFilesOrPhotos?: () => void
  onPickFolders?: () => void
  onPickImages?: () => void
  onRemoveAttachment?: (id: string) => void
  /** `voiceAside`: a voice chat heard the correction said aloud (lib/voice-aside.ts). */
  onSteer?: (text: string, mode?: 'interrupt' | 'steer', voiceAside?: VoiceAside) => Promise<boolean> | boolean
  /** Delivers words to the running turn mid-turn with no new user turn (gateway session.steer);
   *  `voiceAside` when a voice chat heard them said aloud (lib/voice-aside.ts). */
  onSteerHidden?: (text: string, voiceAside?: VoiceAside) => Promise<boolean> | boolean
  /** Create a chat for a voice call the live voice answers itself, with no turn (`said`: its
   *  preview). Resolves to the new runtime id, or null when none was created. */
  onStartVoiceChat?: (said: string) => Promise<null | string>
  onSubmit: (value: string, options?: SubmitTextOptions) => Promise<boolean> | boolean
  onTranscribeAudio?: (audio: Blob, owner?: ResolvedOwner, handsFree?: boolean) => Promise<string>
}

export type VoiceStatus = 'idle' | 'recording' | 'transcribing'

export interface VoiceActivityState {
  elapsedSeconds: number
  /** Read by the meter component only; see useMicRecorder. */
  levelStore: ReadableAtom<number>
  /** Live STT text so far (stt.streaming); '' when none. */
  partial?: string
  status: VoiceStatus
}
