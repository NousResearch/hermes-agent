import * as fs from 'node:fs'
import * as os from 'node:os'
import * as path from 'node:path'

import { expect, test } from 'vitest'

import { CLASSIC_SHELL, DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from './ui-preferences-seed'

function readPrefs(home: string): { generation: string; revision: number; values: Record<string, string>; version: number } {
  return JSON.parse(fs.readFileSync(path.join(home, 'ui-preferences.json'), 'utf8'))
}

test('seedUiPreferences merges keys across calls and respects overwrite=false defaults', () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'ui-prefs-seed-'))

  try {
    // Explicit 4-mark guidance written before a default harness seed must not be clobbered.
    const explicitGuidance = JSON.stringify({
      checkIn: 'dismissed',
      firstTimeSplash: 'seen',
      renameSplash: 'not_applicable',
      usageStatsOffer: 'cleared'
    })

    seedUiPreferences(home, { 'hermes.desktop.guidance.v1': explicitGuidance })
    seedUiPreferences(home, DISCOVERY_SPLASHES_SEEN, { overwrite: false })
    expect(readPrefs(home).values['hermes.desktop.guidance.v1']).toBe(explicitGuidance)

    // Subsequent explicit shell seed preserves the guidance key instead of wiping the file.
    seedUiPreferences(home, CLASSIC_SHELL)
    expect(readPrefs(home).values).toEqual({
      'hermes.desktop.agentShell.v1': 'false',
      'hermes.desktop.guidance.v1': explicitGuidance
    })

    // Explicit seed with default overwrite=true replaces an existing default seed.
    const home2 = path.join(home, 'second')
    seedUiPreferences(home2, DISCOVERY_SPLASHES_SEEN, { overwrite: false })
    expect(JSON.parse(readPrefs(home2).values['hermes.desktop.guidance.v1']!)).toEqual({
      firstTimeSplash: 'seen',
      renameSplash: 'not_applicable'
    })
    seedUiPreferences(home2, { 'hermes.desktop.guidance.v1': explicitGuidance })
    expect(readPrefs(home2).values['hermes.desktop.guidance.v1']).toBe(explicitGuidance)
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})
