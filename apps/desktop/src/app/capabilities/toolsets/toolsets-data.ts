import { useQuery } from '@tanstack/react-query'

import { getToolsets, type ProfileScope, profileScopeKey } from '@/hermes'
import { enBuiltinToolsets } from '@/i18n/en_builtin_toolsets'
import type { CatalogTranslations } from '@/i18n/types_catalog'
import { isDesktopToolsetVisible } from '@/lib/desktop-toolsets'
import { normalize } from '@/lib/text'
import type { EnvVarInfo, ToolsetInfo } from '@/types/hermes'

import { includesQuery, toolNames, toolsetDisplayLabel } from '../../settings/helpers'
import type { KeyGroup } from '../../settings/keys-settings'

// Toolsets live in the RQ cache so switching tabs/pages paints the cached list
// instantly (no reload flash) and mount only fires a deduped background
// refetch. A profile swap globally invalidates (see store/profile), so this
// plain key refetches against the new backend automatically.
export const TOOLSETS_QUERY_KEY = ['toolsets-list'] as const

/** The list key for one scope: the plain key plus the Capabilities scope key,
 *  so every scoped profile keeps its own cached copy (prefix invalidations
 *  still match). */
export const toolsetsQueryKey = (profile: ProfileScope) => [...TOOLSETS_QUERY_KEY, profileScopeKey(profile)]

/** The rows a Desktop list may show: an older backend still sends the toolsets `desktop-toolsets.ts` hides. */
const desktopVisibleToolsets = (toolsets: ToolsetInfo[]) => toolsets.filter(ts => isDesktopToolsetVisible(ts.name))

export function useToolsetsQuery(profile: ProfileScope, enabled = true) {
  return useQuery({
    enabled,
    queryKey: toolsetsQueryKey(profile),
    queryFn: () => getToolsets(profile),
    select: desktopVisibleToolsets,
    staleTime: 0
  })
}

export const toolsetCalls = (toolset: ToolsetInfo, toolCalls: Record<string, number>): number =>
  toolNames(toolset).reduce((sum, name) => sum + (toolCalls[name] ?? 0), 0)

/** Browsing groups for the Tools page, by what a toolset lets the agent do.
 *  Toolsets not named here land in the trailing "More tools" group. */
export type ToolsetThemeId = 'work' | 'create' | 'recall' | 'connect' | 'more'

/** Browsing-group membership; labels and blurbs are i18n (`catalog.toolsets.themes`). */
export const TOOLSET_THEMES: ReadonlyArray<{ id: Exclude<ToolsetThemeId, 'more'>; names: readonly string[] }> = [
  {
    id: 'work',
    names: [
      'browser',
      'computer_use',
      'web',
      'terminal',
      'file',
      'code_execution',
      'cronjob',
      'kanban',
      'delegation',
      'todo',
      'clarify'
    ]
  },
  {
    id: 'create',
    names: ['vision', 'video', 'stt', 'tts', 'image_gen', 'video_gen']
  },
  {
    id: 'recall',
    names: ['memory', 'session_search', 'skills']
  },
  {
    id: 'connect',
    names: ['connections', 'a2a', 'homeassistant', 'x_search', 'messaging', 'spotify']
  }
]

export const TOOLSET_MORE_THEME: { id: ToolsetThemeId } = { id: 'more' }

/** Toolsets in the feature row, and the fewest a profile must have before the row shows. */
export const TOOLSET_FEATURE_COUNT = 4
export const TOOLSET_FEATURE_MIN = 8

/** The feature row before there's usage to rank by. */
export const TOOLSET_ESSENTIALS: readonly string[] = ['browser', 'file', 'code_execution', 'memory']

export const toolsetTheme = (name: string): { id: ToolsetThemeId } =>
  TOOLSET_THEMES.find(theme => theme.names.includes(name)) ?? TOOLSET_MORE_THEME

export function filteredToolsets(
  toolsets: ToolsetInfo[],
  query: string,
  toolCalls: Record<string, number>,
  desc: boolean,
  labels: CatalogTranslations['builtinToolsets']
): ToolsetInfo[] {
  const q = normalize(query)
  const sign = desc ? 1 : -1

  return toolsets
    .flatMap(toolset => {
      if (!isDesktopToolsetVisible(toolset.name)) {
        return []
      }

      const label = toolsetDisplayLabel(toolset)
      const id = toolset.name as keyof typeof enBuiltinToolsets
      const original = Object.hasOwn(enBuiltinToolsets, id) ? enBuiltinToolsets[id] : undefined
      const copy = original && labels[id]

      const localized = copy && original ? {
        ...toolset,
        label: label === original.label ? copy.label : toolset.label,
        description: toolset.description === original.description ? copy.description : toolset.description
      } : toolset

      const matches = !q || [toolset.name, label, toolset.description, localized.label, localized.description, ...toolNames(toolset)]
        .some(value => includesQuery(value, q))

      return matches ? [localized] : []
    })
    .sort(
      (a, b) =>
        sign * (toolsetCalls(b, toolCalls) - toolsetCalls(a, toolCalls)) ||
        toolsetDisplayLabel(a).localeCompare(toolsetDisplayLabel(b))
    )
}

export const visibleToolsetCount = (toolsets: ToolsetInfo[]) =>
  toolsets.filter(ts => isDesktopToolsetVisible(ts.name)).length

/** Tool names for the search field's rotating placeholder nudges — they teach
 *  that search understands tool names, not just titles. */
export function toolsetSearchTerms(toolsets: ToolsetInfo[]): string[] {
  return toolsets
    .filter(ts => isDesktopToolsetVisible(ts.name) && toolNames(ts).length > 0)
    .slice(0, 5)
    .map(ts => toolNames(ts)[0])
}

/** What one agent has on: its enabled toolsets and the distinct tools they bring (895:14659). */
export function enabledToolsetSummary(toolsets: ToolsetInfo[]): { toolsets: number; tools: number } {
  const on = toolsets.filter(ts => ts.enabled && isDesktopToolsetVisible(ts.name))

  return { toolsets: on.length, tools: new Set(on.flatMap(toolNames)).size }
}

/** Group an env key under the toolset that calls it (the one sharing most of its tools), so Tools ›
 *  Advanced reads by service (895:23456); keys no visible toolset calls fall under `otherLabel`. */
export function toolsetKeyGroup(toolsets: ToolsetInfo[], otherLabel: string): (info: EnvVarInfo) => KeyGroup {
  const visible = toolsets.filter(ts => isDesktopToolsetVisible(ts.name))
  const toolSets = visible.map(ts => new Set(toolNames(ts)))

  return info => {
    const overlaps = toolSets.map(names => info.tools.filter(tool => names.has(tool)).length)
    const best = Math.max(0, ...overlaps)
    const index = overlaps.indexOf(best)

    return best === 0
      ? { label: otherLabel, order: visible.length }
      : { label: toolsetDisplayLabel(visible[index]), order: index }
  }
}
