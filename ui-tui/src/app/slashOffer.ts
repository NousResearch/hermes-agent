import type { SlashCatalog } from '../types.js'

const commandName = (command: string) => command.trim().replace(/^\//, '').split(/\s+/, 1)[0]?.toLowerCase() ?? ''

/** On the shared gateway Ink runs a registry command only when it handles it itself (`isLocal`: the
 *  Ink slash registry) or the owner's slash.exec does (`commands.catalog` `slash_exec`), so completion
 *  and /help offer nothing else: `/handoff` is the classic CLI's, `/pause` a messaging chat's. A name
 *  the catalog marks nothing for (a skill, plugin, quick command or widget app) is always offered.
 *  `isLocal` is a parameter so the slash command modules can use this without importing the registry
 *  that imports them. */
export function tuiOffersSlashCommand(
  command: string,
  catalog: null | SlashCatalog,
  isLocal: (name: string) => boolean
): boolean {
  const name = commandName(command)

  return isLocal(name) || catalog?.commands?.[`/${name}`]?.slash_exec !== false
}

/** True when `command` is a registry command or alias (the catalog's `commands` names every one,
 *  messaging-only and hidden ones too): typed exactly, it is never prefix-expanded into another. */
export const isRegistrySlashCommand = (command: string, catalog: null | SlashCatalog): boolean =>
  catalog?.commands?.[`/${commandName(command)}`] !== undefined
