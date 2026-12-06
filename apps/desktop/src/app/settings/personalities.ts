import { BUILTIN_PERSONALITIES, foldPersonalityName } from '@/lib/personalities'
import type { HermesConfigRecord } from '@/types/hermes'

import { setNested } from './helpers'

/** The two blocks the runtime reads user personalities from (`hermes_cli/personality.py`,
 *  `available_personalities`); `agent.personalities` wins a name clash. */
const BLOCKS = [['personalities'], ['agent', 'personalities']] as const

/** A user-defined personality as the runtime resolves it: the folded name and the config path of
 *  the entry that wins. */
export interface CustomPersonality {
  name: string
  path: readonly string[]
  value: unknown
}

export interface PersonalityDraft {
  name: string
  description: string
  systemPrompt: string
}

export interface PersonalityDraftErrors {
  name?: 'nameRequired' | 'nameInvalid' | 'nameTaken'
  systemPrompt?: 'promptRequired'
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

function blockAt(config: HermesConfigRecord, path: readonly string[]): Record<string, unknown> {
  let node: unknown = config

  for (const key of path) {
    node = isRecord(node) ? node[key] : undefined
  }

  return isRecord(node) ? node : {}
}

/** Every raw config key that folds to *name*, in both blocks (case variants included). */
function entryPaths(config: HermesConfigRecord, name: string): string[][] {
  return BLOCKS.flatMap(block =>
    Object.keys(blockAt(config, block))
      .filter(raw => foldPersonalityName(raw) === name)
      .map(raw => [...block, raw])
  )
}

export function customPersonalities(config: HermesConfigRecord): CustomPersonality[] {
  const byName = new Map<string, CustomPersonality>()

  // Later blocks overwrite earlier ones, as the runtime's merge does.
  for (const block of BLOCKS) {
    for (const [raw, value] of Object.entries(blockAt(config, block))) {
      const name = foldPersonalityName(raw)

      if (name) {
        byName.set(name, { name, path: [...block, raw], value })
      }
    }
  }

  return [...byName.values()]
}

export function findCustomPersonality(config: HermesConfigRecord, name: unknown): CustomPersonality | undefined {
  const folded = foldPersonalityName(name)

  return folded ? customPersonalities(config).find(entry => entry.name === folded) : undefined
}

export function draftFromPersonality(entry?: CustomPersonality): PersonalityDraft {
  if (!entry) {
    return { name: '', description: '', systemPrompt: '' }
  }

  const value = entry.value

  if (isRecord(value)) {
    return {
      name: entry.name,
      description: typeof value.description === 'string' ? value.description : '',
      systemPrompt: typeof value.system_prompt === 'string' ? value.system_prompt : ''
    }
  }

  return { name: entry.name, description: '', systemPrompt: typeof value === 'string' ? value : '' }
}

// One word the `/personality <name>` command can take back: letters, digits, `-` and `_`, starting
// with a letter or digit (which also keeps `__proto__` out of the config path).
const NAME_PATTERN = /^[\p{L}\p{N}][\p{L}\p{N}_-]*$/u

/** What is wrong with a draft, per field. *editing* is the entry being changed (its name is fixed). */
export function validatePersonalityDraft(
  config: HermesConfigRecord,
  draft: PersonalityDraft,
  editing?: CustomPersonality
): PersonalityDraftErrors {
  const errors: PersonalityDraftErrors = {}

  if (!editing) {
    errors.name = personalityNameError(config, draft.name)
  }

  if (!draft.systemPrompt.trim()) {
    errors.systemPrompt = 'promptRequired'
  }

  return errors
}

function personalityNameError(config: HermesConfigRecord, raw: string): PersonalityDraftErrors['name'] {
  const name = foldPersonalityName(raw)

  if (!raw.trim()) {
    return 'nameRequired'
  }

  if (!name || !NAME_PATTERN.test(name)) {
    return 'nameInvalid'
  }

  return BUILTIN_PERSONALITIES.includes(name) || findCustomPersonality(config, name) ? 'nameTaken' : undefined
}

/** The config with *draft* saved and selected. An edit rewrites the entry where it lives and keeps
 *  the fields this form does not show (`tone`, `style`); a new one goes in the root block. */
export function withPersonality(
  config: HermesConfigRecord,
  draft: PersonalityDraft,
  editing?: CustomPersonality
): HermesConfigRecord {
  const name = editing?.name ?? foldPersonalityName(draft.name)
  const path = editing?.path ?? ['personalities', name]
  const kept = isRecord(editing?.value) ? editing.value : {}
  const description = draft.description.trim()
  const { description: _dropped, ...rest } = kept

  // A save merges the entry over the stored one, so clearing a stored description writes ''.
  const value = {
    ...rest,
    ...(description || 'description' in kept ? { description } : {}),
    system_prompt: draft.systemPrompt.trim()
  }

  const parent = path.slice(0, -1)
  const block = { ...blockAt(config, parent), [path[path.length - 1]]: value }

  return setNested(setNested(config, parent.join('.'), block), 'display.personality', name)
}

/** The config without *name* (every spelling, both blocks) and the key paths that removes. */
export function withoutPersonality(
  config: HermesConfigRecord,
  name: string
): { config: HermesConfigRecord; unset: string[][] } {
  const unset = entryPaths(config, name)
  let next = config

  for (const path of unset) {
    const parent = path.slice(0, -1)
    const { [path[path.length - 1]]: _removed, ...block } = blockAt(next, parent)
    next = setNested(next, parent.join('.'), block)
  }

  if (foldPersonalityName(blockAt(next, ['display']).personality) === name) {
    next = setNested(next, 'display.personality', '')
  }

  return { config: next, unset }
}

/** Entries of the personality blocks *base* has and *next* dropped, as config key paths. The save
 *  merges its patch over the file, which keeps a key the patch leaves out, so these travel as an
 *  explicit removal. Derived from the two snapshots, so a delete, re-create and delete again
 *  between saves still ends in the removal its last snapshot implies. */
export function removedPersonalityEntries(base: HermesConfigRecord, next: HermesConfigRecord): string[][] {
  return BLOCKS.flatMap(block => {
    const kept = blockAt(next, block)

    return Object.keys(blockAt(base, block))
      .filter(raw => !Object.prototype.hasOwnProperty.call(kept, raw))
      .map(raw => [...block, raw])
  })
}
