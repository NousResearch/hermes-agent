import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { $voiceConversationStartRequest } from '@/store/composer'
import { notifyError } from '@/store/notifications'
import { $autoSpeakReplies, setAutoSpeakReplies } from '@/store/voice-prefs'

import { onComposerDictationRequest, onComposerVoiceToggleRequest } from '../focus'

import type { UseComposerVoiceArgs } from './use-composer-voice'
import type { ComposerVoiceActions, ComposerVoiceView, PendingVoiceAction } from './use-composer-voice-bridge'

const LazyComposerVoiceBridge = lazy(() => import('./use-composer-voice-bridge'))

function sameComposerVoiceView(a: ComposerVoiceView, b: ComposerVoiceView): boolean {
  return (
    a.conversationLevelStore === b.conversationLevelStore &&
    a.conversationMicLevelStore === b.conversationMicLevelStore &&
    a.conversationMuted === b.conversationMuted &&
    a.conversationStatus === b.conversationStatus &&
    a.conversationWordsStore === b.conversationWordsStore &&
    a.voiceActivityElapsedSeconds === b.voiceActivityElapsedSeconds &&
    a.voiceActivityLevelStore === b.voiceActivityLevelStore &&
    a.voiceActivityPartial === b.voiceActivityPartial &&
    a.voiceActivityStatus === b.voiceActivityStatus &&
    a.voiceConversationActive === b.voiceConversationActive &&
    a.voiceStatus === b.voiceStatus
  )
}

const IDLE_LEVEL_STORE = atom(0)
const IDLE_WORDS_STORE = atom('')

const IDLE_VOICE_VIEW: ComposerVoiceView = {
  conversationLevelStore: IDLE_LEVEL_STORE,
  conversationMicLevelStore: IDLE_LEVEL_STORE,
  conversationMuted: false,
  conversationStatus: 'idle',
  conversationWordsStore: IDLE_WORDS_STORE,
  voiceActivityElapsedSeconds: 0,
  voiceActivityLevelStore: IDLE_LEVEL_STORE,
  voiceActivityPartial: '',
  voiceActivityStatus: 'idle',
  voiceConversationActive: false,
  voiceStatus: 'idle'
}

/**
 * Cold-boot shell around `useComposerVoice`. Keeps the entire voice engine
 * (recorder, chained & live conversation, TTS playback, barge-in, WebRTC/WS
 * audio stacks) out of the initial bundle and off every idle `ChatBar` render
 * until the user invokes dictation, voice chat, a voice hotkey/start request,
 * or enables auto-speak.
 */
export function useLazyComposerVoice(args: UseComposerVoiceArgs) {
  const { t } = useI18n()
  const autoSpeakReplies = useStore($autoSpeakReplies)
  const voiceStartRequest = useStore($voiceConversationStartRequest)
  const shouldPreActivate =
    autoSpeakReplies || (args.target === 'main' && !args.disabled && voiceStartRequest !== null)

  const [activated, setActivated] = useState(shouldPreActivate)
  const [bridgeMounted, setBridgeMounted] = useState(false)
  const [view, setView] = useState<ComposerVoiceView>(IDLE_VOICE_VIEW)
  const actionsRef = useRef<ComposerVoiceActions | null>(null)
  const pendingActionRef = useRef<PendingVoiceAction>(null)

  useEffect(() => {
    if (shouldPreActivate && !activated) {
      setActivated(true)
    }
  }, [activated, shouldPreActivate])

  const handleViewChange = useCallback((next: ComposerVoiceView) => {
    setView(prev => (sameComposerVoiceView(prev, next) ? prev : next))
  }, [])

  const triggerAction = useCallback((action: Exclude<PendingVoiceAction, null>) => {
    const actions = actionsRef.current

    if (actions) {
      if (action === 'dictate') {
        actions.dictate()
      } else {
        actions.startConversation()
      }

      return
    }

    pendingActionRef.current = pendingActionRef.current === action ? null : action
    setActivated(true)
  }, [])

  // While the lazy bridge hasn't mounted yet, listen for the composer voice
  // and dictation hotkeys so the first press loads and starts seamlessly. Once
  // the bridge mounts, `useComposerVoice` owns both listeners directly.
  useEffect(() => {
    if (bridgeMounted) {
      return
    }

    return onComposerVoiceToggleRequest(
      toggled => toggled === args.target && !args.disabled && triggerAction('startConversation')
    )
  }, [args.disabled, args.target, bridgeMounted, triggerAction])

  useEffect(() => {
    if (bridgeMounted) {
      return
    }

    return onComposerDictationRequest(
      requested => requested === args.target && !args.disabled && triggerAction('dictate')
    )
  }, [args.disabled, args.target, bridgeMounted, triggerAction])

  const dictate = useCallback(() => {
    triggerAction('dictate')
  }, [triggerAction])

  const startConversation = useCallback(() => {
    triggerAction('startConversation')
  }, [triggerAction])

  const endConversation = useCallback(() => {
    if (actionsRef.current) {
      actionsRef.current.endConversation()
    } else if (pendingActionRef.current === 'startConversation') {
      pendingActionRef.current = null
    }
  }, [])

  const cancelDictation = useCallback(() => {
    if (actionsRef.current) {
      actionsRef.current.cancelDictation()
    } else if (pendingActionRef.current === 'dictate') {
      pendingActionRef.current = null
    }
  }, [])

  const stopAndSend = useCallback(() => {
    actionsRef.current?.stopAndSend()
  }, [])

  const handleToggleAutoSpeak = useCallback(() => {
    if (actionsRef.current) {
      actionsRef.current.handleToggleAutoSpeak()

      return
    }

    void setAutoSpeakReplies(!$autoSpeakReplies.get()).catch(error =>
      notifyError(error, t.settings.config.autosaveFailed)
    )
  }, [t])

  const conversationEnd = useCallback(() => actionsRef.current?.conversationEnd(), [])
  const conversationStart = useCallback(() => {
    if (actionsRef.current) {
      return actionsRef.current.conversationStart()
    }

    triggerAction('startConversation')
  }, [triggerAction])
  const conversationStopTurn = useCallback(() => {
    actionsRef.current?.conversationStopTurn()
  }, [])
  const conversationToggleMute = useCallback(() => {
    actionsRef.current?.conversationToggleMute()
  }, [])

  const conversation = useMemo(
    () => ({
      end: conversationEnd,
      levelStore: view.conversationLevelStore,
      micLevelStore: view.conversationMicLevelStore,
      muted: view.conversationMuted,
      start: conversationStart,
      status: view.conversationStatus,
      stopTurn: conversationStopTurn,
      toggleMute: conversationToggleMute,
      wordsStore: view.conversationWordsStore
    }),
    [
      conversationEnd,
      conversationStart,
      conversationStopTurn,
      conversationToggleMute,
      view.conversationLevelStore,
      view.conversationMicLevelStore,
      view.conversationMuted,
      view.conversationStatus,
      view.conversationWordsStore
    ]
  )

  const voiceActivityState = useMemo(
    () => ({
      elapsedSeconds: view.voiceActivityElapsedSeconds,
      levelStore: view.voiceActivityLevelStore,
      partial: view.voiceActivityPartial,
      status: view.voiceActivityStatus
    }),
    [
      view.voiceActivityElapsedSeconds,
      view.voiceActivityLevelStore,
      view.voiceActivityPartial,
      view.voiceActivityStatus
    ]
  )

  const voiceHost = activated ? (
    <Suspense fallback={null}>
      <LazyComposerVoiceBridge
        actionsRef={actionsRef}
        args={args}
        onMountChange={setBridgeMounted}
        onViewChange={handleViewChange}
        pendingActionRef={pendingActionRef}
      />
    </Suspense>
  ) : null

  return {
    cancelDictation,
    conversation,
    dictate,
    endConversation,
    handleToggleAutoSpeak,
    startConversation,
    stopAndSend,
    stopDictation: dictate,
    voiceActivityState,
    voiceConversationActive: view.voiceConversationActive,
    voiceHost,
    voiceStatus: view.voiceStatus
  }
}
