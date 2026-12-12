import { useStore } from '@nanostores/react'
import { memo } from 'react'

import { SCAFFOLD_GLYPH_CLASS, SCAFFOLD_LABEL_CLASS } from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import { AudioLines } from '@/lib/icons'
import {
  $voiceSpokenLines,
  type VoiceSpokenLinePlacement,
  voiceSpokenLinesFor
} from '@/store/voice-spoken-lines'

/**
 * What Voice Chat said out loud in a turn that is not its answer ("One moment.", "Still
 * researching, comparing what I found."), as quiet caption rows in the transcript's scaffold
 * style. Display only: the lines come from store/voice-spoken-lines.ts, never from the session's
 * messages, so the agent's history does not hold them.
 */
export const VoiceSpokenLines = memo(function VoiceSpokenLines({
  placement,
  turnId
}: {
  placement: VoiceSpokenLinePlacement
  turnId: string
}) {
  const { t } = useI18n()
  const lines = voiceSpokenLinesFor(useStore($voiceSpokenLines), turnId).filter(line => line.placement === placement)

  if (!lines.length) {
    return null
  }

  return (
    <ul
      aria-label={t.assistant.thread.saidAloud}
      className="flex min-w-0 flex-col gap-0.5"
      data-conversation-scaffold=""
      data-placement={placement}
      data-slot="aui_voice-spoken-lines"
    >
      {lines.map(line => (
        <li className="flex min-w-0 items-start gap-1.5" key={`${line.at}:${line.text}`}>
          <span aria-hidden="true" className={`${SCAFFOLD_GLYPH_CLASS} h-(--conversation-line-height) text-(--conversation-scaffold-meta)`}>
            <AudioLines size={12} />
          </span>
          <span className={`${SCAFFOLD_LABEL_CLASS} min-w-0 italic`}>{line.text}</span>
        </li>
      ))}
    </ul>
  )
})
