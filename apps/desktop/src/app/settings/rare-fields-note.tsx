import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { openSettingsSearch } from '@/store/command-palette'

import { useSettingsOwner } from './profile-scope'
import { rareFieldsCopy } from './rare-fields-copy'

/** The page's last line: how many settings it leaves out, and the search that finds them. */
export function RareFieldsNote({ count }: { count: number }) {
  const { locale, t } = useI18n()
  const owner = useSettingsOwner()

  if (count === 0) {
    return null
  }

  return (
    <p
      className="mt-6 [.global-settings-overview>&]:mt-0 flex flex-wrap items-baseline gap-x-2 text-[length:var(--portal-type-meta-size)] text-(--ui-text-tertiary)"
      data-slot="rare-fields-note"
    >
      {rareFieldsCopy(locale).notShown(count)}
      <Button onClick={() => openSettingsSearch(owner)} size="inline" type="button" variant="text">
        {t.settings.search.menuLabel}
      </Button>
    </p>
  )
}
