import * as fs from 'node:fs'
import * as path from 'node:path'

/** The classic (pre-redesign) shell: the machine-shared rollback choice `store/shell-variant.ts` reads. */
export const CLASSIC_SHELL = { 'hermes.desktop.agentShell.v1': 'false' } as const

/** Terminal discovery-splash ledger marks (`store/guidance-ledger.ts`): keeps non-onboarding
 *  E2E suites from being covered by FirstTimeSplash or RenameSplash once `$sessions` settles,
 *  without touching unrelated guidance offers (such as `usageStatsOffer`). */
export const DISCOVERY_SPLASHES_SEEN = {
  'hermes.desktop.guidance.v1': JSON.stringify({
    firstTimeSplash: 'seen',
    renameSplash: 'not_applicable'
  })
} as const

export interface SeedUiPreferencesOptions {
  /** Overwrite existing keys in `ui-preferences.json` (default `true`). Pass `false` for default
   *  harness seeds so an explicit per-spec seed written earlier is preserved. */
  overwrite?: boolean
}

function readExistingUiPreferences(file: string): {
  generation: string
  revision: number
  values: Record<string, string>
} {
  try {
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8')) as Record<string, unknown>

    const rawValues =
      parsed && typeof parsed === 'object' && !Array.isArray(parsed) && parsed.values && typeof parsed.values === 'object' && !Array.isArray(parsed.values)
        ? (parsed.values as Record<string, unknown>)
        : {}

    const values: Record<string, string> = {}

    for (const [key, value] of Object.entries(rawValues)) {
      if (typeof value === 'string') {
        values[key] = value
      }
    }

    return {
      generation: typeof parsed.generation === 'string' && parsed.generation ? parsed.generation : 'e2e-seed',
      revision: typeof parsed.revision === 'number' && Number.isInteger(parsed.revision) ? parsed.revision : 1,
      values
    }
  } catch {
    return { generation: 'e2e-seed', revision: 1, values: {} }
  }
}

/**
 * Write or merge keys into the machine's `ui-preferences.json` (the on-disk contract in
 * `electron/ui-preferences.ts`) before launch. Machine-shared keys hydrate from this file on the
 * first paint, so a value set only in localStorage would be overwritten by whatever the store holds.
 */
export function seedUiPreferences(
  hermesHome: string,
  values: Record<string, string>,
  options: SeedUiPreferencesOptions = {}
): void {
  fs.mkdirSync(hermesHome, { recursive: true })
  const file = path.join(hermesHome, 'ui-preferences.json')
  const existing = readExistingUiPreferences(file)
  const overwrite = options.overwrite ?? true
  const merged = overwrite ? { ...existing.values, ...values } : { ...values, ...existing.values }

  fs.writeFileSync(
    file,
    JSON.stringify({ version: 1, generation: existing.generation, revision: existing.revision, values: merged })
  )
}
