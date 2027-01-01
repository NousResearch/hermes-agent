import { describe, expect, it } from 'vitest'

import type { SkillHubUpdatesResponse } from '@/api/skills'
import type { SkillInfo } from '@/types/hermes'
import type { CatalogSource } from '@/types/skill-catalog'

import type { CatalogEntry } from './catalog-data'
import official from './provider-fixtures/official-ready.json'
import search from './provider-fixtures/search-first-page.json'
import updatesReadyFixture from './provider-fixtures/updates-ready.json'
import { buildSkillCatalog, inventoryGeneration, providerUpdateVerdict } from './skill-catalog-data'

const source = official.provider_sources[0] as CatalogSource
const identifier = search.results[0].identifier
const updatesReady = updatesReadyFixture as SkillHubUpdatesResponse
const checkRow = updatesReady.updates[0]

// The provider `installed` endpoint is a bounded local read: it never knows the
// latest published version, so the row arrives with `latest_version: null` and
// the provider's generic `update` + `uninstall` offers.
function managed(overrides: Partial<Record<keyof SkillInfo, unknown>> = {}): SkillInfo {
  return {
    name: 'Example skill',
    description: 'Managed',
    category: 'uncategorized',
    enabled: true,
    provenance: 'provider',
    provider: { ...search.results[0].provider, managed_state: 'installed', actions: ['update', 'uninstall'] },
    identifier,
    target_relative_path: 'example-skill',
    installed_version: '1',
    latest_version: null,
    managed_state: 'installed',
    installation_revision: 'install-1',
    actions: ['update', 'uninstall'],
    ...overrides
  } as SkillInfo
}

function entryFor(
  skill: SkillInfo,
  updates: Parameters<typeof buildSkillCatalog>[3],
  sources: CatalogSource[] = [source]
) {
  const entry = buildSkillCatalog([skill], undefined, official as never, updates, sources).entries.find(
    row => row.identifier === identifier
  )

  expect(entry?.provider).toBeTruthy()

  return entry!
}

describe('providerUpdateVerdict', () => {
  it('is unknown until the check has answered', () => {
    expect(providerUpdateVerdict(identifier, undefined, [source])).toBe('unknown')
  })

  it('reads update_available from the check row keyed by identifier', () => {
    expect(providerUpdateVerdict(identifier, updatesReady, [source])).toBe('update_available')
    expect(providerUpdateVerdict(`${source.id}:other-skill`, updatesReady, [source])).toBe('current')
  })

  it('treats a successful check with no row for the install as current', () => {
    expect(providerUpdateVerdict(identifier, { updates: [] }, [source])).toBe('current')
    // Stock hub rows are keyed by name, never by a provider identifier.
    expect(
      providerUpdateVerdict(
        identifier,
        { updates: [{ name: 'Example skill', identifier: 'github:org/example', source: 'github' }] },
        [source]
      )
    ).toBe('current')
  })

  it('stays unknown when the check failed for the source or the source is not ready', () => {
    expect(
      providerUpdateVerdict(
        identifier,
        {
          updates: [],
          provider_errors: [{ source: source.id, code: 'timeout', message: 'Catalog request timed out.' }]
        },
        [source]
      )
    ).toBe('unknown')
    expect(
      providerUpdateVerdict(
        identifier,
        {
          updates: [],
          provider_errors: [{ source: source.id, code: 'unsupported', message: 'Method is unsupported.' }]
        },
        [source]
      )
    ).toBe('unknown')
    expect(
      providerUpdateVerdict(
        identifier,
        { updates: [], provider_errors: [{ source: 'plugin.other.team', code: 'timeout', message: '' }] },
        [source]
      )
    ).toBe('current')
    expect(providerUpdateVerdict(identifier, { updates: [] }, [{ ...source, state: 'sign_in_required' }])).toBe(
      'unknown'
    )
    expect(providerUpdateVerdict(identifier, { updates: [] }, [])).toBe('unknown')
  })

  it.each(['current', 'removed', 'pending', 'unavailable', 'blocked'] as const)(
    'maps a %s check row without inventing an update',
    state => {
      expect(providerUpdateVerdict(identifier, { updates: [{ ...checkRow, state }] }, [source])).toBe(
        state === 'current' ? 'current' : 'unknown'
      )
    }
  )

  it('treats a check row about another installed version as stale', () => {
    // The install the row describes (v1 → v2) was completed: the local row now reads the row's latest version.
    expect(providerUpdateVerdict(identifier, updatesReady, [source], '2')).toBe('current')
    // The local row moved somewhere the row never described: the re-check decides.
    expect(providerUpdateVerdict(identifier, updatesReady, [source], '3')).toBe('unknown')
    // The row describes the local version, or carries no version at all: it stands.
    expect(providerUpdateVerdict(identifier, updatesReady, [source], '1')).toBe('update_available')
    expect(
      providerUpdateVerdict(identifier, { updates: [{ ...checkRow, installed_version: null }] }, [source], '1')
    ).toBe('update_available')
    // A checked latest version that is already installed is never offered, bound or not.
    expect(
      providerUpdateVerdict(
        identifier,
        { updates: [{ ...checkRow, installed_version: null, installation_revision: null }] },
        [source],
        '2',
        'r2'
      )
    ).toBe('current')
    expect(providerUpdateVerdict(identifier, updatesReady, [source])).toBe('update_available')
  })

  it('binds an unbound check row to the inventory generation it was asked about', () => {
    const unbound = { updates: [{ ...checkRow, installed_version: null, installation_revision: null }] }
    const askedAt = (version: string, revision: string) => ({
      ...unbound,
      inventory: { [identifier]: inventoryGeneration(version, revision) }
    })

    expect(providerUpdateVerdict(identifier, askedAt('1', 'r1'), [source], '1', 'r1')).toBe('update_available')
    // Inventory moved after the check answered: the answer is not about this install.
    expect(providerUpdateVerdict(identifier, askedAt('1', 'r1'), [source], '1', 'r9')).toBe('unknown')

    // A row that names the install it checked stands on that binding, whatever inventory the
    // request was sent with: a re-check issued at 1/r1 that answers for 2/r2 offers 3.
    const bound = {
      updates: [{ ...checkRow, installed_version: '2', installation_revision: 'r2', latest_version: '3' }],
      inventory: { [identifier]: inventoryGeneration('1', 'r1') }
    }
    expect(providerUpdateVerdict(identifier, bound, [source], '2', 'r2')).toBe('update_available')
  })
})

describe('buildSkillCatalog provider update offers', () => {
  it('current: no update flag and no update action', () => {
    const entry = entryFor(managed(), { updates: [] })

    expect(entry.updateAvailable).toBe(false)
    expect(entry.management?.actions).toEqual(['uninstall'])
    expect(entry.management?.latest_version).toBeNull()
  })

  it('current overrides a stale local latest_version', () => {
    const entry = entryFor(managed({ latest_version: '2' }), { updates: [] })

    expect(entry.updateAvailable).toBe(false)
    expect(entry.management?.actions).toEqual(['uninstall'])
  })

  it('update_available: flags the update and carries the checked latest version for review', () => {
    const entry = entryFor(managed(), updatesReady)

    expect(entry.updateAvailable).toBe(true)
    expect(entry.management?.actions).toEqual(['update', 'uninstall'])
    expect(entry.management?.latest_version).toBe('2')
  })

  it('update_available never adds an action the provider did not offer', () => {
    const entry = entryFor(
      managed({
        actions: ['uninstall'],
        provider: { ...search.results[0].provider, managed_state: 'installed', actions: ['uninstall'] }
      }),
      updatesReady
    )

    expect(entry.updateAvailable).toBe(true)
    expect(entry.management?.actions).toEqual(['uninstall'])
  })

  it('rejects a check for a replaced installation even when the version did not change', () => {
    const entry = entryFor(managed({ installation_revision: 'r2' }), updatesReady)
    expect(entry.updateAvailable).toBe(false)
    expect(entry.management?.actions).toEqual(['uninstall'])
  })

  it('a stale check row for a completed update offers nothing at the new version', () => {
    const entry = entryFor(managed({ installed_version: '2', installation_revision: 'r2' }), updatesReady)

    expect(entry.updateAvailable).toBe(false)
    expect(entry.management?.actions).toEqual(['uninstall'])
    expect(entry.management?.latest_version).toBeNull()
  })

  it.each<[string, SkillHubUpdatesResponse | undefined]>([
    ['no check answer yet', undefined],
    [
      'check failed for the source',
      { updates: [], provider_errors: [{ source: source.id, code: 'busy', message: 'Catalog provider is busy.' }] }
    ]
  ])('unknown (%s): no update offer until the check reports one, uninstall stays', (_label, updates) => {
    // Right after an install the local row arrives with the provider's generic offers before the
    // check has a verdict: "Review update" must not appear on a skill that is at the latest version.
    const unknownVersion = entryFor(managed(), updates)

    expect(unknownVersion.updateAvailable).toBe(false)
    expect(unknownVersion.management?.actions).toEqual(['uninstall'])

    // A locally stamped newer version is a claim no check confirmed: still not an offer.
    const newerKnown = entryFor(managed({ latest_version: '2' }), updates)

    expect(newerKnown.updateAvailable).toBe(false)
    expect(newerKnown.management?.actions).toEqual(['uninstall'])
  })

  it('unknown never adds an action the provider did not offer', () => {
    const entry = entryFor(
      managed({
        actions: ['uninstall'],
        provider: { ...search.results[0].provider, managed_state: 'installed', actions: ['uninstall'] }
      }),
      undefined
    )

    expect(entry.management?.actions).toEqual(['uninstall'])
  })

  it('hub rows keep their name-keyed update flag', () => {
    const hub = { name: 'Hub skill', description: '', category: '', enabled: true, provenance: 'hub' } as SkillInfo
    const catalog = buildSkillCatalog(
      [hub],
      undefined,
      undefined,
      { updates: [{ name: 'Hub skill', identifier: 'github:org/hub', source: 'github' }] },
      []
    )

    expect(catalog.entries[0].updateAvailable).toBe(true)
    expect(buildSkillCatalog([hub], undefined, undefined, { updates: [] }, []).entries[0].updateAvailable).toBe(false)
  })

  const hubUpdates = {
    updates: ['notes', 'weather'].map(name => ({ name, identifier: `o/${name}`, source: 'github' }))
  }

  const row = (name: string, hub_name: null | string | undefined, path: string) =>
    ({ name, hub_name, path, description: '', category: '', enabled: true, provenance: 'hub' }) as SkillInfo

  it('keeps a skill apart from the hub install whose folder has its name', () => {
    const project = row('notes', null, '/project/notes')
    const journal = row('Journal', 'notes', '/home/skills/notes')

    for (const skills of [
      [project, journal],
      [journal, project]
    ]) {
      const catalog = buildSkillCatalog(skills, undefined, undefined, hubUpdates, [])
      const [first, second] = catalog.entries

      expect(first.id).not.toBe(second.id)
      expect(catalog.entries.every(entry => entry.id.startsWith('installed:'))).toBe(true)

      const shown = catalog.entries.map(entry => [
        catalog.skillsById.get(entry.id)?.path,
        entry.name,
        entry.updateAvailable,
        catalog.hubInstalls.get(entry.id)
      ])

      expect(shown).toContainEqual(['/project/notes', 'notes', false, undefined])
      expect(shown).toContainEqual([
        '/home/skills/notes',
        'Journal',
        true,
        { name: 'notes', updateIdentifier: 'o/notes' }
      ])
    }
  })

  it('offers nothing to act on where an older gateway calls a skill a hub install by name alone', () => {
    const listed = { installed: { 'o/weather': { name: 'weather' } } } as never
    const catalog = buildSkillCatalog(
      [row('weather', undefined, '/project/weather')],
      listed,
      undefined,
      hubUpdates,
      []
    )

    expect(catalog.hubInstalls.size).toBe(0)
    // The card's mark and its tie to the library entry stay as they were.
    expect(catalog.entries[0].updateAvailable).toBe(true)
    expect(catalog.matchInstalled({ identifier: 'o/weather' } as CatalogEntry)).toBe(catalog.entries[0])
  })
})
