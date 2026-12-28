import { useStore } from '@nanostores/react'

import { useI18n } from '@/i18n'
import { $preparingPlugins } from '@/store/boot'

/** What the composer says while Hermes starts: the rebuild after an update names itself, since it takes minutes. */
export function useStartingText(): string {
  const { t } = useI18n()
  const preparingPlugins = useStore($preparingPlugins)

  return preparingPlugins ? t.composer.placeholderPreparingPlugins : t.composer.placeholderStarting
}
