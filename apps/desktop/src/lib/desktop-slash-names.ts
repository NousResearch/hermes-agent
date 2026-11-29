/**
 * Desktop slash-command name resolution. The matching rule itself (case-insensitive, `_` and `-`
 * one character, exact registered spelling first) is `@hermes/shared/slash`'s, shared with the TUI;
 * this module layers the desktop's local alias table over it.
 */

import { hyphenatedSlashName, lookupSlashName } from '@hermes/shared/slash'

/** The leading command token of a typed line, lower-cased, with its slash: `/Goal x` -> `/goal`. */
export function normalizeSlashCommand(command: string): string {
  const trimmed = command.trim()

  return (trimmed.startsWith('/') ? trimmed : `/${trimmed}`).split(/\s+/, 1)[0]?.toLowerCase() || ''
}

/** The desktop's own command table: alias -> canonical, and the canonical names it curates. */
export interface LocalSlashNames {
  aliases: ReadonlyMap<string, string>
  specs: ReadonlyMap<string, unknown>
}

/** Canonical name for a normalized command: local alias, then the hyphen respelling of a local
 *  name (`/codex_runtime` -> `/codex-runtime`), then the catalog's canon, else itself. */
export function canonicalSlashName(
  normalized: string,
  local: LocalSlashNames,
  canon: Readonly<Record<string, string>> | undefined
): string {
  const hyphen = hyphenatedSlashName(normalized)
  const respelled = hyphen !== normalized && (local.aliases.get(hyphen) || (local.specs.has(hyphen) && hyphen))

  return local.aliases.get(normalized) || respelled || lookupSlashName(canon, normalized) || normalized
}

/** True when *normalized* is an alias of another command (locally or in the catalog's canon). */
export function isSlashAliasName(
  normalized: string,
  local: LocalSlashNames,
  canon: Readonly<Record<string, string>> | undefined
): boolean {
  if (local.aliases.has(normalized)) {
    return true
  }

  const resolved = lookupSlashName(canon, normalized)

  return Boolean(resolved && resolved.toLowerCase() !== normalized)
}

/** The spelling to submit for *typed*: its *canonical* name when the two differ only by `_`/`-`/case
 *  (`/my-tool` -> a plugin's `/my_tool`), so the backend sees the name it registered. An alias
 *  (`/bg` -> `/background`) is submitted as typed; the backend resolves it. */
export function submittedSlashName(typed: string, canonical: string): string {
  return hyphenatedSlashName(canonical) === hyphenatedSlashName(typed) ? canonical : typed
}
