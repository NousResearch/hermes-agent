import { type MutableRefObject, useLayoutEffect } from 'react'

import { useComposerVoice, type UseComposerVoiceArgs } from './use-composer-voice'

export type PendingVoiceAction = 'dictate' | 'startConversation' | null

export type ComposerVoiceResult = ReturnType<typeof useComposerVoice>

export interface ComposerVoiceActions {
  cancelDictation: ComposerVoiceResult['cancelDictation']
  conversationEnd: ComposerVoiceResult['conversation']['end']
  conversationStart: ComposerVoiceResult['conversation']['start']
  conversationStopTurn: ComposerVoiceResult['conversation']['stopTurn']
  conversationToggleMute: ComposerVoiceResult['conversation']['toggleMute']
  dictate: ComposerVoiceResult['dictate']
  endConversation: ComposerVoiceResult['endConversation']
  handleToggleAutoSpeak: ComposerVoiceResult['handleToggleAutoSpeak']
  startConversation: ComposerVoiceResult['startConversation']
  stopAndSend: ComposerVoiceResult['stopAndSend']
}

export interface ComposerVoiceView {
  conversationLevelStore: ComposerVoiceResult['conversation']['levelStore']
  conversationMicLevelStore: ComposerVoiceResult['conversation']['micLevelStore']
  conversationMuted: ComposerVoiceResult['conversation']['muted']
  conversationStatus: ComposerVoiceResult['conversation']['status']
  conversationWordsStore: ComposerVoiceResult['conversation']['wordsStore']
  voiceActivityElapsedSeconds: ComposerVoiceResult['voiceActivityState']['elapsedSeconds']
  voiceActivityLevelStore: ComposerVoiceResult['voiceActivityState']['levelStore']
  voiceActivityPartial: ComposerVoiceResult['voiceActivityState']['partial']
  voiceActivityStatus: ComposerVoiceResult['voiceActivityState']['status']
  voiceConversationActive: ComposerVoiceResult['voiceConversationActive']
  voiceStatus: ComposerVoiceResult['voiceStatus']
}

interface ComposerVoiceBridgeProps {
  actionsRef: MutableRefObject<ComposerVoiceActions | null>
  args: UseComposerVoiceArgs
  onMountChange: (mounted: boolean) => void
  onViewChange: (view: ComposerVoiceView) => void
  pendingActionRef: MutableRefObject<PendingVoiceAction>
}

export default function ComposerVoiceBridge({
  actionsRef,
  args,
  onMountChange,
  onViewChange,
  pendingActionRef
}: ComposerVoiceBridgeProps) {
  const voice = useComposerVoice(args)

  actionsRef.current = {
    cancelDictation: voice.cancelDictation,
    conversationEnd: voice.conversation.end,
    conversationStart: voice.conversation.start,
    conversationStopTurn: voice.conversation.stopTurn,
    conversationToggleMute: voice.conversation.toggleMute,
    dictate: voice.dictate,
    endConversation: voice.endConversation,
    handleToggleAutoSpeak: voice.handleToggleAutoSpeak,
    startConversation: voice.startConversation,
    stopAndSend: voice.stopAndSend
  }

  useLayoutEffect(() => {
    onMountChange(true)

    return () => {
      actionsRef.current = null
      onMountChange(false)
    }
  }, [actionsRef, onMountChange])

  useLayoutEffect(() => {
    onViewChange({
      conversationLevelStore: voice.conversation.levelStore,
      conversationMicLevelStore: voice.conversation.micLevelStore,
      conversationMuted: voice.conversation.muted,
      conversationStatus: voice.conversation.status,
      conversationWordsStore: voice.conversation.wordsStore,
      voiceActivityElapsedSeconds: voice.voiceActivityState.elapsedSeconds,
      voiceActivityLevelStore: voice.voiceActivityState.levelStore,
      voiceActivityPartial: voice.voiceActivityState.partial,
      voiceActivityStatus: voice.voiceActivityState.status,
      voiceConversationActive: voice.voiceConversationActive,
      voiceStatus: voice.voiceStatus
    })
  }, [
    onViewChange,
    voice.conversation.levelStore,
    voice.conversation.micLevelStore,
    voice.conversation.muted,
    voice.conversation.status,
    voice.conversation.wordsStore,
    voice.voiceActivityState.elapsedSeconds,
    voice.voiceActivityState.levelStore,
    voice.voiceActivityState.partial,
    voice.voiceActivityState.status,
    voice.voiceConversationActive,
    voice.voiceStatus
  ])

  useLayoutEffect(() => {
    const pending = pendingActionRef.current

    if (!pending) {
      return
    }

    pendingActionRef.current = null

    if (pending === 'dictate') {
      voice.dictate()
    } else if (pending === 'startConversation') {
      voice.startConversation()
    }
  })

  return null
}
