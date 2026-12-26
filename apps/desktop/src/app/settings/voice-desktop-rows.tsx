import { useStore } from '@nanostores/react'

import { SegmentedControl } from '@/components/ui/segmented-control'
import { useI18n } from '@/i18n'
import {
  $autoSpeakReplies,
  $spokenAcknowledgementMode,
  setAutoSpeakReplies,
  setSpokenAcknowledgementMode
} from '@/store/voice-prefs'

import { ListRow, ToggleRow } from './primitives'
import { SettingsCard } from './settings-card'

type VoiceDesktopRow = 'readAloud' | 'recordingShortcut' | 'spokenAcknowledgements'

/** Which voice tab each Desktop-only row belongs to: the read-aloud switch introduces the
 *  text-to-speech settings (its copy points at "Read Responses Aloud" below it), the recording
 *  shortcut and spoken-acknowledgements rows belong with voice conversation. A page drawn without
 *  a tab keeps all three. */
const ROWS_BY_SUBPAGE: Record<string, readonly VoiceDesktopRow[]> = {
  conversation: ['recordingShortcut', 'spokenAcknowledgements'],
  speech: ['readAloud']
}

const ALL_ROWS: readonly VoiceDesktopRow[] = ['readAloud', 'recordingShortcut', 'spokenAcknowledgements']

/** Desktop's own rows on app Settings → Voice, each on its own tab rather than repeated above
 *  every tab's settings. */
export function VoiceDesktopRows({ subpage }: { subpage?: string }) {
  const { t } = useI18n()
  const c = t.settings.config
  const readAloud = useStore($autoSpeakReplies)
  const spokenAcknowledgements = useStore($spokenAcknowledgementMode)
  const rows = subpage === undefined ? ALL_ROWS : (ROWS_BY_SUBPAGE[subpage] ?? [])

  if (rows.length === 0) {
    return null
  }

  return (
    <SettingsCard>
      {/* Desktop's own read-aloud switch: the same preference as the composer's toggle, for
          every window and profile. voice.auto_tts below stays the messaging/CLI setting of
          the profile being edited (#119885). */}
      {rows.includes('readAloud') && (
        <ToggleRow
          checked={readAloud}
          description={c.desktopReadAloudDesc}
          label={c.desktopReadAloudTitle}
          onChange={on => void setAutoSpeakReplies(on)}
        />
      )}
      {rows.includes('spokenAcknowledgements') && (
        <ListRow
          action={
            <SegmentedControl
              onChange={value => void setSpokenAcknowledgementMode(value)}
              options={[
                { id: 'on', label: c.spokenAcknowledgementsOn },
                { id: 'text', label: c.spokenAcknowledgementsTextOnly },
                { id: 'off', label: c.spokenAcknowledgementsOff }
              ]}
              value={spokenAcknowledgements}
            />
          }
          description={c.spokenAcknowledgementsDesc}
          title={c.spokenAcknowledgementsTitle}
        />
      )}
      {rows.includes('recordingShortcut') && (
        <ListRow description={c.voiceShortcutHintDesc} title={c.voiceShortcutHintTitle} />
      )}
    </SettingsCard>
  )
}
