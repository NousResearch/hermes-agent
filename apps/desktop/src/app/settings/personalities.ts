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

/** A YAML prompt value as the runtime reads it (`prompt_text`): a string, or a list of lines. */
function promptText(value: unknown): string {
  if (value === null || value === undefined) {
    return ''
  }

  if (Array.isArray(value)) {
    return value
      .map(item => String(item).trim())
      .filter(Boolean)
      .join('\n')
  }

  return String(value).trim()
}

/** Whether a structured entry renders a prompt without `system_prompt`: the runtime appends its
 *  `tone` and `style` (`render_personality_prompt`), which this form keeps but does not show. */
function rendersWithoutPrompt(value: unknown): boolean {
  return isRecord(value) && [value.tone, value.style].some(part => Boolean(part) && promptText(part) !== '')
}

/** Every shape the config accepts (`config_defaults`): a prompt string or list of lines, or
 *  `{description, system_prompt, tone, style}`. */
export function draftFromPersonality(entry?: CustomPersonality): PersonalityDraft {
  if (!entry) {
    return { name: '', description: '', systemPrompt: '' }
  }

  const value = entry.value

  if (isRecord(value)) {
    return {
      name: entry.name,
      description: typeof value.description === 'string' ? value.description : '',
      systemPrompt: promptText(value.system_prompt)
    }
  }

  return { name: entry.name, description: '', systemPrompt: promptText(value) }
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

  if (!draft.systemPrompt.trim() && !rendersWithoutPrompt(editing?.value)) {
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

  const systemPrompt = draft.systemPrompt.trim()

  // A save merges the entry over the stored one, so clearing a stored field writes ''.
  const value = {
    ...rest,
    ...(description || 'description' in kept ? { description } : {}),
    ...(systemPrompt || 'system_prompt' in kept ? { system_prompt: systemPrompt } : {})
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
