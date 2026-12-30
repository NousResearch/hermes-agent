import { useEffect, useRef } from 'react'

import { useI18n } from '@/i18n'
import { pathLeaf } from '@/lib/display-path'
import type { ComposerAttachment } from '@/store/composer'

import type { ConversationStatus } from '../hooks/use-voice-conversation'
import type { VoiceStatus } from '../types'

interface PortalAnnouncementsOptions {
  agentName: string
  announce: (text: string) => void
  attachments: ComposerAttachment[]
  busy: boolean
  conversationActive: boolean
  conversationMuted: boolean
  conversationStatus: ConversationStatus
  getDraftLength: () => number
  /** Live draft length while transcribing, or `-1` otherwise (avoids per-keystroke subscriptions when idle). */
  transcribingDraftLength: number
  voiceStatus: VoiceStatus
}

/**
 * The single polite region's content. Only real state EDGES are announced: a start, a finished
 * transcription, a new turn, a voice state change, an added file. Counters, typing and streaming
 * never write here.
 */
export function usePortalAnnouncements({
  agentName,
  announce,
  attachments,
  busy,
  conversationActive,
  conversationMuted,
  conversationStatus,
  getDraftLength,
  transcribingDraftLength,
  voiceStatus
}: PortalAnnouncementsOptions) {
  const { t } = useI18n()
  const c = t.composer
  const previous = useRef({
    attachments: attachments.length,
    busy,
    conversationActive,
    conversationMuted,
    conversationStatus,
    draftLength: transcribingDraftLength >= 0 ? transcribingDraftLength : 0,
    voiceStatus
  })

  useEffect(() => {
    const before = previous.current.voiceStatus
    const beforeLength = previous.current.draftLength
    const nextLength =
      voiceStatus === 'transcribing'
        ? transcribingDraftLength >= 0
          ? transcribingDraftLength
          : getDraftLength()
        : voiceStatus === 'idle' && before === 'transcribing'
          ? getDraftLength()
          : beforeLength

    previous.current.voiceStatus = voiceStatus
    previous.current.draftLength = nextLength

    if (voiceStatus === 'recording' && before === 'idle') {
      announce(c.dictationStarted)
    }

    // A silent, failed or canceled take leaves the draft untouched: only a transcript that actually
    // landed in the message earns "Dictation added".
    if (voiceStatus === 'idle' && before === 'transcribing' && nextLength > beforeLength) {
      announce(c.dictationAdded)
    }
  }, [announce, c.dictationAdded, c.dictationStarted, getDraftLength, transcribingDraftLength, voiceStatus])
  useEffect(() => {
    const wasBusy = previous.current.busy
    previous.current.busy = busy

    if (busy && !wasBusy) {
      announce(c.hermesWorking)
    }
  }, [announce, busy, c.hermesWorking])

  useEffect(() => {
    const wasActive = previous.current.conversationActive
    const wasMuted = previous.current.conversationMuted
    const wasStatus = previous.current.conversationStatus
    previous.current.conversationActive = conversationActive
    previous.current.conversationMuted = conversationMuted
    previous.current.conversationStatus = conversationStatus

    if (conversationActive && !wasActive) {
      announce(c.announceListening(agentName))
    }

    if (conversationActive && wasActive) {
      if (conversationMuted && !wasMuted) {
        announce(c.hermesMuted(agentName))
      }

      if (!conversationMuted && wasMuted) {
        announce(c.announceListening(agentName))
      }
    }

    if (conversationActive && conversationStatus === 'speaking' && wasStatus !== 'speaking') {
      announce(c.announceTalking(agentName))
    }

    // Back from a spoken reply to the ear: a state edge worth saying, but not on the start edge
    // above (that already announced listening).
    if (
      conversationActive &&
      wasActive &&
      !conversationMuted &&
      conversationStatus === 'listening' &&
      wasStatus !== 'listening'
    ) {
      announce(c.announceListening(agentName))
    }

    if (!conversationActive && wasActive) {
      announce(c.voiceConversationEnded)
    }
  }, [agentName, announce, c, conversationActive, conversationMuted, conversationStatus])

  useEffect(() => {
    const before = previous.current.attachments
    previous.current.attachments = attachments.length

    if (attachments.length > before) {
      const added = attachments[attachments.length - 1]

      if (added) {
        announce(c.fileAdded(pathLeaf(added.path || added.label)))
      }
    }
  }, [announce, attachments, c])

  return { announce }
}
