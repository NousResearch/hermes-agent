import { afterEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { normalizeSearchQuery, scoreSearchDocument } from '@/lib/search-match'

import { backupPaletteEntries, backupSettingsHrefForLegacy } from './backup-palette'

const host = vi.hoisted(() => ({ cloud: false }))

vi.mock('@/lib/hermes-cloud-host', () => ({ servedByHermesCloud: () => host.cloud }))

afterEach(() => {
  host.cloud = false
})

describe('Backup & Transfer entry points', () => {
  it('lists exactly one ⌘K row per task', () => {
    expect(backupPaletteEntries(en).map(entry => [entry.id, entry.label])).toEqual([
      ['backup-agent', 'Back up this agent'],
      ['transfer-to-cloud', 'Transfer to Hermes Cloud']
    ])
  })

  it('offers only the backup row on a Webapp Hermes Cloud serves', () => {
    host.cloud = true

    expect(backupPaletteEntries(en).map(entry => entry.id)).toEqual(['backup-agent'])
  })

  it('gates its breadcrumb and transfer words on the host', () => {
    const local = backupPaletteEntries(en)
    const localTerms = local.flatMap(entry => [...entry.keywords, ...entry.aliases])

    expect(local.every(entry => entry.context === en.settings.nav.backup)).toBe(true)
    expect(localTerms).not.toContain('import')
    expect(localTerms).not.toContain('archive')
    expect(localTerms).toEqual(expect.arrayContaining(['backup', 'transfer', 'migrate']))

    host.cloud = true

    const cloud = backupPaletteEntries(en)
    const cloudTerms = cloud.flatMap(entry => [...entry.keywords, ...entry.aliases])

    expect(cloud[0].context).toBe(en.settings.nav.backupOnly)
    expect(cloudTerms).not.toContain('transfer')
    expect(cloudTerms).not.toContain('migrate')
  })

  it('leaves Import session to the importer', () => {
    const imported = { keywords: ['import', 'claude', 'codex'], label: 'Import session' }
    const ranked = [imported, ...backupPaletteEntries(en)]
      .map(row => ({ label: row.label, score: scoreSearchDocument(row, normalizeSearchQuery('import')) }))
      .filter(entry => entry.score > 0)
      .sort((a, b) => b.score - a.score)

    expect(ranked[0]?.label).toBe('Import session')
  })

  it('forwards the portal link to Settings, keeping the agent it names', () => {
    expect(backupSettingsHrefForLegacy("?agent=Sam's%20agent")).toBe('/settings?tab=backup&cloudAgent=Sam%27s+agent')
    expect(backupSettingsHrefForLegacy('')).toBe('/settings?tab=backup')
  })
})
