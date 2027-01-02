import { lookupSlashName } from '@hermes/shared/slash'
import { scoreSlashMenuItem } from '@hermes/shared/slash-score'

import { t } from '../i18n/runtime.js'
import type { SlashCatalog } from '../types.js'

import type { SlashCommand } from './slash/types.js'

const commandName = (command: string) => command.trim().replace(/^\//, '').split(/\s+/, 1)[0]?.toLowerCase() ?? ''

/** Ink-only names folded into `/verbose` (old -> new form). The backend's `RETIRED_COMMANDS` knows
 *  only registry names and arrives as `catalog.retired`; these were never registry commands. */
const TUI_RETIRED: Readonly<Record<string, string>> = {
  density: 'verbose density',
  detail: 'verbose details',
  details: 'verbose details'
}

/** The one-line rename notice a retired name answers with, or undefined for a live name. The
 *  backend's catalog wins; Ink's own folded names answer in the same words. */
export function retiredSlashNotice(command: string, catalog: null | SlashCatalog): string | undefined {
  const name = commandName(command).replaceAll('_', '-')

  const next = Object.hasOwn(TUI_RETIRED, name) ? TUI_RETIRED[name] : undefined

  return catalog?.retired?.[`/${name}`] ?? (next === undefined ? undefined : t('slash.retired', name, next))
}

/** A retired name is never offered (completion, /help), on any backend. */
export const isRetiredSlashCommand = (command: string, catalog: null | SlashCatalog): boolean =>
  retiredSlashNotice(command, catalog) !== undefined

/** On the shared gateway Ink runs a registry command only when it handles the bare command itself
 *  (`findLocal`: the Ink slash registry, minus a handler that `forwardsBare` to slash.exec) or the
 *  owner's slash.exec does (`commands.catalog` `slash_exec`), so completion and /help offer nothing
 *  else: `/handoff` is the classic CLI's, `/pause` a messaging chat's. A name the catalog marks
 *  nothing for (a skill, plugin, quick command or widget app) is always offered. `findLocal` is a
 *  parameter so the slash command modules can use this without importing the registry that imports
 *  them. */
export function tuiOffersSlashCommand(
  command: string,
  catalog: null | SlashCatalog,
  findLocal: (name: string) => Pick<SlashCommand, 'forwardsBare'> | undefined
): boolean {
  const name = commandName(command)

  if (isRetiredSlashCommand(name, catalog)) {
    return false
  }

  const local = findLocal(name)

  return (local !== undefined && !local.forwardsBare) || catalog?.commands?.[`/${name}`]?.slash_exec !== false
}

/** True when `command` is a registry command or alias (the catalog's `commands` names every one,
 *  messaging-only and hidden ones too) or a retired name (only in `retired`, which answers its
 *  rename notice, Ink's own folded names too): typed exactly, it is never prefix-expanded into another. */
export const isRegistrySlashCommand = (command: string, catalog: null | SlashCatalog): boolean =>
  catalog?.commands?.[`/${commandName(command)}`] !== undefined || isRetiredSlashCommand(command, catalog)

/** The commands a typed name that is not itself one could stand for: one = it runs as that command, several =
 *  ambiguous, none = the owner answers it as typed. A registry name the palette leaves out (`/platform`,
 *  `/approve`) goes to the owner as typed, which runs it or says where it runs; prefix-expanding it ran
 *  `/platforms` or `/approvals`. */
export function slashExpansions(name: string, catalog: null | SlashCatalog): string[] {
  const needle = `/${name.toLowerCase().replaceAll('_', '-')}`

  if (!catalog?.canon || lookupSlashName(catalog.canon, `/${name}`) || isRegistrySlashCommand(needle, catalog)) {
    return []
  }

  // Tiered name scoring (ported from grok-cli's slash menu): prefix
  // matches rank above substring matches, so `/hea` still resolves to
  // /heartbeat while `/beat` now finds it too instead of dead-ending.
  // Only the best tier survives — a substring hit never widens an
  // unambiguous prefix hit into an "ambiguous command" complaint.
  // Description tiers (score >= 3) are a completion-menu concern and
  // never auto-execute a command here.
  const scored = Object.entries(catalog.canon)
    .map(([alias, canon]) => ({ canon, score: scoreSlashMenuItem({ id: alias.slice(1) }, needle.slice(1)) }))
    .filter(entry => entry.score < 3)

  const best = Math.min(...scored.map(entry => entry.score))
  const matches = [...new Set(scored.filter(entry => entry.score === best).map(entry => entry.canon))]

  return matches.length === 1 && matches[0]!.toLowerCase() === needle ? [] : matches
}
