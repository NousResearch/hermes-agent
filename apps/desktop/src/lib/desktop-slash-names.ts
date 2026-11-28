/**
 * Slash-command name matching. A command name is case-insensitive and treats `_` and `-` as one
 * character (hyphen is the canonical spelling), so `/my-tool` finds a plugin's `/my_tool`. Each
 * catalog record gets ONE hyphen-keyed index, built on first lookup; the index keeps the
 * registered spelling so callers can submit exactly what the backend registered.
 */

/** `/Reload_MCP` -> `/reload-mcp`. */
export function hyphenatedSlashName(name: string): string {
  return name.toLowerCase().replaceAll('_', '-')
}

/** The leading command token of a typed line, lower-cased, with its slash: `/Goal x` -> `/goal`. */
export function normalizeSlashCommand(command: string): string {
  const trimmed = command.trim()

  return (trimmed.startsWith('/') ? trimmed : `/${trimmed}`).split(/\s+/, 1)[0]?.toLowerCase() || ''
}

const INDEXES = new WeakMap<object, ReadonlyMap<string, string>>()

/** Hyphen spelling -> registered key. When two keys collide, the one already in hyphen
 *  spelling wins; otherwise the first registered does. */
function nameIndex(record: Readonly<Record<string, unknown>>): ReadonlyMap<string, string> {
  let index = INDEXES.get(record)

  if (!index) {
    const built = new Map<string, string>()

    for (const key of Object.keys(record)) {
      const hyphen = hyphenatedSlashName(key)

      if (!built.has(hyphen) || key.toLowerCase() === hyphen) {
        built.set(hyphen, key)
      }
    }

    INDEXES.set(record, (index = built))
  }

  return index
}

/** The key *record* registered for *name* (exact spelling first, then `_`/`-`/case-insensitive). */
export function registeredSlashKey(
  record: Readonly<Record<string, unknown>> | undefined,
  name: string
): string | undefined {
  if (!record) {
    return undefined
  }

  return Object.hasOwn(record, name) ? name : nameIndex(record).get(hyphenatedSlashName(name))
}

/** The value *record* holds for *name* under the same matching rule. */
export function lookupSlashName<T>(record: Readonly<Record<string, T>> | undefined, name: string): T | undefined {
  const key = registeredSlashKey(record, name)

  return record && key !== undefined ? record[key] : undefined
}

/** The desktop's own command table: alias -> canonical, and the canonical names it curates. */
export interface LocalSlashNames {
  aliases: ReadonlyMap<string, string>
  specs: ReadonlyMap<string, unknown>
}

/** Canonical name for a normalized command: local alias, then the hyphen respelling of a local
 *  name (`/reload_mcp` -> `/reload-mcp`), then the catalog's canon, else itself. */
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
