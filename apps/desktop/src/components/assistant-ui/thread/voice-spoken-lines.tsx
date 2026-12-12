import { useStore } from '@nanostores/react'
import { memo } from 'react'

import { SCAFFOLD_GLYPH_CLASS, SCAFFOLD_LABEL_CLASS } from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import { AudioLines, Mic } from '@/lib/icons'
import { $voiceSpokenLines, type VoiceSpokenLinePlacement, voiceSpokenLinesFor } from '@/store/voice-spoken-lines'

/**
 * What Voice Chat said out loud in a turn that is not its answer ("One moment.", "Still
 * researching, comparing what I found."), and what the user said to a live voice that answered it
 * itself ("You said: What have you found so far?"), as quiet caption rows in the transcript's
 * scaffold style. Display only: the lines come from store/voice-spoken-lines.ts, never from the session's
 * messages, so the agent's history does not hold them.
 */
export const VoiceSpokenLines = memo(function VoiceSpokenLines({
  asides = 0,
  placement,
  turnId
}: {
  /** The lines said after this many of the turn's voice-aside rows (they follow that row). */
  asides?: number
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
      className="flex min-w-0 flex-col gap-0.5"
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
