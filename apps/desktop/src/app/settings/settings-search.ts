import type { IconComponent } from '@/lib/icons'
import { normalizeSearchQuery, scoreSearchDocument, type SearchQuery } from '@/lib/search-match'
import { normalize } from '@/lib/text'
import type { ConfigFieldSchema, EnvVarInfo, HermesConfigRecord } from '@/types/hermes'

import { FIELD_LABELS, SECTIONS } from './constants'
import { credentialRowLabel } from './credential-key-ui'
import { fieldCopyForSchemaKey } from './field-copy'
import { prettyName, sectionFieldEntries, voiceFieldVisible } from './helpers'
import { configFieldAliases } from './settings-search-keywords'
import { settingsSubpageForTarget } from './subpages'
import type { DesktopConfigSection, SettingsView } from './types'

export type CredentialSettingsView = 'custom' | 'settings' | 'tools'

export interface SettingsSearchTarget {
  subpage?: string
  field?: string
  key?: string
  keysView?: CredentialSettingsView
  providerView?: 'accounts' | 'custom-endpoints' | 'keys'
  setting?: string
  view: SettingsView
}

export interface SettingsSearchEntry {
  aliases?: readonly string[]
  context: string
  description?: string
  icon: IconComponent
  id: string
  keywords: string[]
  label: string
  target: SettingsSearchTarget
}

interface ConfigSearchCopy {
  fieldDescriptions: Record<string, string>
  fieldLabels: Record<string, string>
  sections: Record<string, string>
}

interface CredentialSearchCopy {
  custom: string
  settings: string
  tools: string
}

export function credentialSettingsView(info: EnvVarInfo): CredentialSettingsView | null {
  if (info.channel_managed) {
    return null
  }

  if (info.category === 'tool') {
    return 'tools'
  }

  if (info.category === 'setting' || info.category === 'messaging') {
    return 'settings'
  }

  if (info.category === 'custom') {
    return 'custom'
  }

  return null
}

function configFieldLabel(key: string, copy: ConfigSearchCopy): string {
  return (
    fieldCopyForSchemaKey(copy.fieldLabels, key) ??
    fieldCopyForSchemaKey(FIELD_LABELS, key) ??
    prettyName(key.split('.').pop() ?? key)
  )
}

function configFieldDescription(key: string, field: ConfigFieldSchema, copy: ConfigSearchCopy): string {
  return fieldCopyForSchemaKey(copy.fieldDescriptions, key) ?? field.description ?? ''
}

export function buildConfigSearchEntries(
  schema: Record<string, ConfigFieldSchema> | null | undefined,
  config: HermesConfigRecord | null | undefined,
  copy: ConfigSearchCopy,
  sections: DesktopConfigSection[] = SECTIONS
): SettingsSearchEntry[] {
  if (!schema || !config) {
    return []
  }

  const sectionFields = sectionFieldEntries(schema, config)

  return sections.flatMap(section => {
    const context = copy.sections[section.id] ?? section.label
    const fields = sectionFields.get(section.id) ?? []
    const visibleFields = section.id === 'voice' ? fields.filter(([key]) => voiceFieldVisible(key, config)) : fields

    return visibleFields.map(([key, field]) => ({
      aliases: configFieldAliases(key),
      context,
      description: configFieldDescription(key, field, copy),
      icon: section.icon,
      id: `config-field:${key}`,
      keywords: ['settings', section.id, section.label, key],
      label: configFieldLabel(key, copy),
      target: {
        field: key,
        view: `config:${section.id}` as SettingsView
      }
    }))
  })
}

export function buildCredentialSearchEntries(
  vars: Record<string, EnvVarInfo> | null | undefined,
  copy: CredentialSearchCopy,
  icons: Record<CredentialSettingsView, IconComponent>
): SettingsSearchEntry[] {
  if (!vars) {
    return []
  }

  return Object.entries(vars)
    .sort(([a], [b]) => a.localeCompare(b))
    .flatMap(([key, info]) => {
      const view = credentialSettingsView(info)

      if (!view) {
        return []
      }

      return [
        {
          context: copy[view],
          description: info.description || undefined,
          icon: icons[view],
          id: `credential:${key}`,
          keywords: [key, info.url ?? '', ...(Array.isArray(info.tools) ? info.tools : [])],
          label: credentialRowLabel(key, info),
          target: {
            key,
            keysView: view,
            view: 'keys' as const
          }
        }
      ]
    })
}

/** The page a row opens, whether the row names it directly or through its field/setting. */
const entrySubpage = (entry: SettingsSearchEntry): string | undefined =>
  entry.target.subpage ?? settingsSubpageForTarget(entry.target.view, entry.target.field, entry.target.setting)

const entryKey = (entry: SettingsSearchEntry): string =>
  `${entry.target.view}\u0000${entrySubpage(entry) ?? ''}\u0000${normalize(entry.label)}`

export interface DedupedPageEntries {
  fieldEntries: SettingsSearchEntry[]
  pageEntries: SettingsSearchEntry[]
}

/**
 * A page row and the field/setting that opens the same place are one hit, not two. The deeper
 * row wins and inherits the page row's aliases and keywords, so "dark mode" still finds Theme.
 */
export function mergeDuplicatePageEntries(
  pageEntries: SettingsSearchEntry[],
  fieldEntries: SettingsSearchEntry[]
): DedupedPageEntries {
  const merged = [...fieldEntries]
  const winners = new Map<string, number>()

  merged.forEach((entry, index) => {
    const key = entryKey(entry)

    if (!winners.has(key)) {
      winners.set(key, index)
    }
  })

  const keptPages = pageEntries.filter(page => {
    const index = winners.get(entryKey(page))

    if (index === undefined) {
      return true
    }

    const winner = merged[index]

    merged[index] = {
      ...winner,
      aliases: [...new Set([...(winner.aliases ?? []), ...(page.aliases ?? [])])],
      keywords: [...new Set([...winner.keywords, ...page.keywords])]
    }

    return false
  })

  return { fieldEntries: merged, pageEntries: keptPages }
}

export function filterSettingsSearchEntries(entries: SettingsSearchEntry[], query: string): SettingsSearchEntry[] {
  const parsed: SearchQuery = normalizeSearchQuery(query)

  if (!parsed.needle) {
    return []
  }

  return entries
    .map((entry, index) => ({ entry, index, score: scoreSearchDocument(entry, parsed) }))
    .filter(result => result.score > 0)
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .map(result => result.entry)
}

/** Serialize a search target to the Settings route's query string. */
export function settingsSearchTargetQuery(target: SettingsSearchTarget): string {
  const params = new URLSearchParams()
  params.set('tab', target.view)
  const subpage = target.subpage ?? settingsSubpageForTarget(target.view, target.field, target.setting)

  if (subpage) {
    params.set('page', subpage)
  }

  if (target.providerView) {
    params.set('pview', target.providerView)
  }

  if (target.keysView) {
    params.set('kview', target.keysView)
  }

  if (target.field) {
    params.set('field', target.field)
  }

  if (target.setting) {
    params.set('setting', target.setting)
  }

  if (target.key) {
    params.set('key', target.key)
  }

  return params.toString()
}
