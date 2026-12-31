import { useStore } from '@nanostores/react'

import { useI18n } from '@/i18n'
import { $readAloudUnheard, setReadAloudUnheard } from '@/store/read-aloud-unheard'

import { ReadAloudVolumeSlider } from '../chat/composer/read-aloud-volume'

import { ListRow, ToggleRow } from './primitives'
import { SettingsCard } from './settings-card'

interface ReadAloudSettingsProps {
  activeSectionId: string
  subpage?: string
}

/** Device-local read-aloud settings, on the Voice section's speech page. The read-aloud banner shows
 *  the same volume slider. */
export function ReadAloudSettings({ activeSectionId, subpage = 'speech' }: ReadAloudSettingsProps) {
  const { t } = useI18n()
  const unheard = useStore($readAloudUnheard)

  if (activeSectionId !== 'voice' || subpage !== 'speech') {
    return null
  }

  return (
    <SettingsCard>
      <ListRow action={<ReadAloudVolumeSlider className="w-40" />} title={t.composer.readAloudVolume} />
      <ToggleRow
        checked={unheard}
        description={t.composer.readAloudUnheardDescription}
        label={t.composer.readAloudUnheard}
        onChange={setReadAloudUnheard}
      />
    </SettingsCard>
  )
}
