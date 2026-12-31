import fs from 'node:fs'
import path from 'node:path'

export interface PreviewUblockSettings {
  enabled: boolean
  /** The static rulesets last read from the extension, by Preview session, for the next launch. */
  rulesets?: Record<string, string[]>
}

const DEFAULT_PREVIEW_UBLOCK_SETTINGS: PreviewUblockSettings = { enabled: false }

function readRulesets(value: unknown): Record<string, string[]> | undefined {
  if (!value || typeof value !== 'object') {
    return undefined
  }

  const entries = Object.entries(value).filter(
    (entry): entry is [string, string[]] => Array.isArray(entry[1]) && entry[1].every(id => typeof id === 'string')
  )

  return entries.length ? Object.fromEntries(entries) : undefined
}

export function readPreviewUblockSettings(settingsPath: string): PreviewUblockSettings {
  try {
    const value: unknown = JSON.parse(fs.readFileSync(settingsPath, 'utf8'))

    if (value && typeof value === 'object' && 'enabled' in value && typeof value.enabled === 'boolean') {
      const rulesets = 'rulesets' in value ? readRulesets(value.rulesets) : undefined

      return rulesets ? { enabled: value.enabled, rulesets } : { enabled: value.enabled }
    }
  } catch {
    // Missing or malformed local settings use the opt-in default.
  }

  return { ...DEFAULT_PREVIEW_UBLOCK_SETTINGS }
}

/** Keys left out of `changes` keep their saved value. */
export function writePreviewUblockSettings(settingsPath: string, changes: Partial<PreviewUblockSettings>): void {
  const directory = path.dirname(settingsPath)
  const temporaryPath = `${settingsPath}.tmp-${process.pid}`
  const settings = { ...readPreviewUblockSettings(settingsPath), ...changes }

  fs.mkdirSync(directory, { recursive: true })
  fs.writeFileSync(temporaryPath, JSON.stringify(settings, null, 2), 'utf8')
  fs.renameSync(temporaryPath, settingsPath)
}
