import type { Translations } from '@/i18n'
import { Palette } from '@/lib/icons'

import { settingSearchTargets } from './settings-manifest'
import { type SettingsSearchEntry } from './settings-search'
import { settingsSubpageForTarget, settingsSubpageIcon, settingsSubpages } from './subpages'

/** Every search entry for the appearance tabs; classic shell must not surface redesign-only rows. */
export function appearanceSearchEntries(t: Translations, locale: string, portal: boolean): SettingsSearchEntry[] {
  const subpages = new Map(
    settingsSubpages('config:appearance').map(page => [
      page.id,
      { icon: settingsSubpageIcon(page, Palette), label: t.settings.subpages[page.labelKey] }
    ])
  )

  return settingSearchTargets(t, portal, locale)
    .filter(target => target.view === 'config:appearance')
    .map(({ description, id, keywords, label, view }) => {
      const subpage = settingsSubpageForTarget(view, undefined, id)
      const page = subpage ? subpages.get(subpage) : undefined

      return {
        context: page?.label ?? t.settings.sections.appearance,
        description,
        icon: page?.icon ?? Palette,
        id: `setting:${id}`,
        keywords,
        label,
        target: { setting: id, subpage, view }
      }
    })
}
