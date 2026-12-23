import { useI18n } from '@/i18n'

import { ReadAloudVolumeSlider } from '../chat/composer/read-aloud-volume'

import { ListRow } from './primitives'
import { SettingsCard } from './settings-card'

interface ReadAloudVolumeSettingProps {
  activeSectionId: string
  subpage?: string
}

/** Device-local read-aloud volume, on the Voice section's speech page. The read-aloud banner shows
 *  the same slider. */
export function ReadAloudVolumeSetting({ activeSectionId, subpage = 'speech' }: ReadAloudVolumeSettingProps) {
  const { t } = useI18n()

  if (activeSectionId !== 'voice' || subpage !== 'speech') {
    return null
  }

  return (
    <SettingsCard>
      <ListRow action={<ReadAloudVolumeSlider className="w-40" />} title={t.composer.readAloudVolume} />
    </SettingsCard>
  )
}
