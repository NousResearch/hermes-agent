import type { Translations } from '@/i18n'
import type { ConfigFieldSchema, HermesConfigRecord } from '@/types/hermes'

import { SECTIONS } from './constants'
import { settingSearchTargets } from './settings-manifest'
import { buildConfigSearchEntries, type SettingsSearchEntry } from './settings-search'
import { settingsSubpageForTarget, settingsSubpageIcon, settingsSubpages } from './subpages'

interface AdvancedSearchOptions {
  activeSectionId: string
  agentModel?: boolean
  compactAgent?: boolean
  config: HermesConfigRecord | null
  locale: string
  portal: boolean
  schema: Record<string, ConfigFieldSchema> | null
  t: Translations
}

/** Every searchable row the Advanced page draws, grouped by its sub-page. */
export function advancedSearchEntries({
  activeSectionId,
  agentModel,
  compactAgent,
  config,
  locale,
  portal,
  schema,
  t
}: AdvancedSearchOptions): SettingsSearchEntry[] {
  const advanced = SECTIONS.find(section => section.id === 'advanced')

  if (activeSectionId !== 'advanced' || compactAgent || agentModel || !advanced || !config || !schema) {
    return []
  }

  const subpages = new Map(
    settingsSubpages('config:advanced').map(page => [
      page.id,
      { icon: settingsSubpageIcon(page, advanced.icon), label: t.settings.subpages[page.labelKey] }
    ])
  )
  const fieldEntries = buildConfigSearchEntries(
    schema,
    config,
    {
      fieldDescriptions: t.settings.fieldDescriptions,
      fieldLabels: t.settings.fieldLabels,
      sections: t.settings.sections
    },
    [advanced]
  ).map(entry => {
    const subpage = settingsSubpageForTarget('config:advanced', entry.target.field)
    const page = subpage ? subpages.get(subpage) : undefined

    return {
      ...entry,
      context: page?.label ?? t.settings.sections.advanced,
      icon: page?.icon ?? advanced.icon,
      target: { ...entry.target, subpage }
    }
  })

  const settingEntries = settingSearchTargets(t, portal, locale)
    .filter(target => target.view === 'config:advanced')
    .map(({ description, id, keywords, label, view }) => {
      const subpage = settingsSubpageForTarget(view, undefined, id)
      const page = subpage ? subpages.get(subpage) : undefined

      return {
        context: page?.label ?? t.settings.sections.advanced,
        description,
        icon: page?.icon ?? advanced.icon,
        id: `setting:${id}`,
        keywords,
        label,
        target: { setting: id, subpage, view }
      }
    })

  return [...fieldEntries, ...settingEntries]
}
