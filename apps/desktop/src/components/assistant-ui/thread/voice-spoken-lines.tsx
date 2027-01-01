import { useStore } from '@nanostores/react'
import { memo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { SCAFFOLD_GLYPH_CLASS, SCAFFOLD_LABEL_CLASS } from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import { AudioLines, Mic } from '@/lib/icons'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import {
  $voiceSpokenLines,
  VOICE_CALL_TURN,
  type VoiceSpokenLinePlacement,
  voiceSpokenLinesFor,
  voiceTurnKey
} from '@/store/voice-spoken-lines'

/**
 * What Voice Chat said out loud in a turn that is not its answer ("One moment.", "Still
 * researching, comparing what I found."), and what the user said to a live voice that answered it
 * itself ("You said: What have you found so far?"), as quiet caption rows in the transcript's
 * scaffold style. Display only: the lines come from store/voice-spoken-lines.ts, never from the session's
 * messages, so the agent's history does not hold them.
 */
export const VoiceSpokenLines = memo(function VoiceSpokenLines({
  asides = 0,
  className,
  placement,
  turnId
}: {
  /** The lines said after this many of the turn's voice-aside rows (they follow that row). */
  asides?: number
  className?: string
  placement: VoiceSpokenLinePlacement
  turnId: string
}) {
  const { t } = useI18n()

  const lines = voiceSpokenLinesFor(useStore($voiceSpokenLines), turnId).filter(
    line => line.placement === placement && (line.asides ?? 0) === asides
  )

  if (!lines.length) {
    return null
  }

  return (
    <ul
      aria-label={t.assistant.thread.saidAloud}
      className={cn('flex min-w-0 flex-col gap-0.5', className)}
      data-asides={asides || undefined}
      data-conversation-scaffold=""
      data-placement={placement}
      data-slot="aui_voice-spoken-lines"
    >
      {lines.map(line => (
        <li
          className="flex min-w-0 items-start gap-1.5"
          data-speaker={line.speaker ?? 'voice'}
          key={`${line.at}:${line.speaker ?? ''}:${line.text}`}
        >
          <span
            aria-hidden="true"
            className={`${SCAFFOLD_GLYPH_CLASS} h-(--conversation-line-height) text-(--conversation-scaffold-meta)`}
          >
            {line.speaker === 'user' ? <Mic size={12} /> : <AudioLines size={12} />}
          </span>
          <span className={`${SCAFFOLD_LABEL_CLASS} min-w-0 italic`}>
            {line.speaker === 'user' && <span className="not-italic">{t.assistant.thread.youSaid} </span>}
            {line.text}
          </span>
        </li>
      ))}
    </ul>
  )
})

/** The turn that holds what was said in this chat before its first prompt; null in a draft. */
function useVoiceCallTurn(): null | string {
  const chatId = useStore(useSessionView().$transcriptStoredId)

  return chatId ? voiceTurnKey(chatId, VOICE_CALL_TURN) : null
}

/** Whether a call opens this chat: its captions are text to scroll even before the first message. */
export function useVoiceCallSpoken(): boolean {
  const turnId = useVoiceCallTurn()

  return useStoreSelector($voiceSpokenLines, turns => turnId !== null && voiceSpokenLinesFor(turns, turnId).length > 0)
}

/** What was said in this chat before its first prompt (`VOICE_CALL_TURN`): a call the voice
 *  answered itself, which opens the chat. */
export const VoiceCallLines = memo(function VoiceCallLines() {
  const turnId = useVoiceCallTurn()

  return turnId ? <VoiceSpokenLines className="mb-(--conversation-turn-gap)" placement="work" turnId={turnId} /> : null
})
