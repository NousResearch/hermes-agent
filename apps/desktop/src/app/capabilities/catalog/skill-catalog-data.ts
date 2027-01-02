import type { SkillHubUpdatesResponse } from '@/api/skills'
import type { OfficialSkillInfo, SkillInfo } from '@/types/hermes'
import type { CatalogManagedInstallation, CatalogSource } from '@/types/skill-catalog'
import type { SkillHubSourcesResponse } from '@/types/skill-hub'

import { usageOf } from '../skills/skills-data'

import { type CatalogEntry, parseCatalog } from './catalog-data'

/** A `/hub/updates` answer with the managed inventory generation (identifier → version and revision) it was asked about. */
export type CheckedUpdates = SkillHubUpdatesResponse & { inventory?: Record<string, string> }

/** One managed install's inventory generation, as `CheckedUpdates.inventory` records it. */
export const inventoryGeneration = (version?: string | null, revision?: string | null) =>
  `${version ?? ''}\u0000${revision ?? ''}`

export type ProviderUpdateVerdict = 'update_available' | 'current' | 'unknown'

/**
 * What the provider `check` said about one managed install. The provider `installed`
 * row is a bounded local read and cannot know the latest published version, so only
 * the `/hub/updates` check rows (keyed by identifier) decide the update offer.
 * `/hub/updates` lists only `update_available` rows and names each source whose check
 * failed in `provider_errors`, so a ready source's install missing from a successful
 * check is current. Anything else is unknown: a pending or failed check, a source
 * that is not ready, or a row whose state is neither current nor update_available.
 * Unknown offers no update: the check decides, never the row's generic offers.
 *
 * Inventory can advance before the check refreshes; `rowIsStale` decides when a row no
 * longer describes the install. A checked latest version that is already installed is
 * never offered.
 */
export function providerUpdateVerdict(
  identifier: string,
  updatesData: CheckedUpdates | undefined,
  sources: CatalogSource[],
  installedVersion?: string | null,
  installedRevision?: string | null
): ProviderUpdateVerdict {
  const source = identifier.split(':')[0]

  if (!updatesData || sources.find(candidate => candidate.id === source)?.state !== 'ready') {
    return 'unknown'
  }
  const row = updatesData.updates.find(candidate => candidate.state && candidate.identifier === identifier)

  if (row) {
    if (installedVersion && row.latest_version === installedVersion) {
      return 'current'
    }
    if (rowIsStale(row, updatesData.inventory?.[identifier], installedVersion, installedRevision)) {
      return 'unknown'
    }

    return row.state === 'update_available' || row.state === 'current' ? row.state : 'unknown'
  }

  return (updatesData.provider_errors ?? []).some(error => error.source === source) ? 'unknown' : 'current'
}

/**
 * Whether a check row describes another install than the current inventory. A row that names
 * the installed version or revision is bound by what it names: it stands exactly when those
 * match, whatever inventory the request was sent with (a fresh 2/r2 answer to a check issued
 * at 1/r1 is about 2/r2). A row naming neither is bound only by the inventory generation its
 * request was asked about, and is stale once the inventory has moved past it.
 */
function rowIsStale(
  row: SkillHubUpdatesResponse['updates'][number],
  asked: string | undefined,
  installedVersion?: string | null,
  installedRevision?: string | null
) {
  if (row.installed_version || row.installation_revision) {
    const versionChanged = Boolean(
      installedVersion && row.installed_version && row.installed_version !== installedVersion
    )
    const revisionChanged = Boolean(
      installedRevision && row.installation_revision && row.installation_revision !== installedRevision
    )

    return versionChanged || revisionChanged
  }

  return asked !== undefined && asked !== inventoryGeneration(installedVersion, installedRevision)
}

/**
 * Management row and update flag of an installed provider row under one check verdict.
 * The provider's `installed` row carries its generic offers; only an `update_available`
 * verdict turns them into an update offer. Unknown (no answer yet, a failed check, a
 * source that is not ready) offers no update: right after an install the row lands before
 * the check has answered for it, and a skill at its latest version must not read "Review
 * update" for that window. Uninstall is never withheld.
 */
function providerInstall(
  skill: SkillInfo,
  verdict: ProviderUpdateVerdict,
  updatesData: CheckedUpdates | undefined
): { management: CatalogManagedInstallation; updateAvailable: boolean } {
  const management = skill as CatalogManagedInstallation

  if (verdict === 'update_available') {
    // The checked latest version is what an update review must ask for.
    const checked = updatesData?.updates.find(row => row.identifier === skill.identifier)?.latest_version

    return {
      management: { ...management, latest_version: checked ?? management.latest_version },
      updateAvailable: true
    }
  }

  return {
    management: { ...management, actions: (management.actions ?? []).filter(action => action !== 'update') },
    updateAvailable: false
  }
}

/** What acts on a hub install: the name it is recorded under and, with a newer version out, its identifier. */
export interface HubInstall {
  name: string
  updateIdentifier?: string
}

/** An older gateway sends no `hub_name` and calls a skill `hub` by its name alone, which a project skill can
 *  share with a hidden install. Good enough to mark a card, not to update or remove anything. */
const isHubByNameOnly = (skill: SkillInfo) => skill.hub_name === undefined && skill.provenance === 'hub'

export function buildSkillCatalog(
  skills: SkillInfo[],
  hubData: SkillHubSourcesResponse | undefined,
  officialData: { skills: OfficialSkillInfo[] } | undefined,
  updatesData: CheckedUpdates | undefined,
  sources: CatalogSource[],
  managedCheckFailed = false
) {
  const registeredSources = new Set(sources.map(source => source.id))
  const managedUpdates = managedCheckFailed ? undefined : updatesData

  // Hub rows are keyed by the name the lock file records; a provider's rows carry a `state`.
  const hubUpdates = new Map(
    (updatesData?.updates ?? []).filter(row => !row.state).map(row => [row.name, row.identifier])
  )

  const hubInstalls = new Map<string, HubInstall>()
  const installedByHubName = new Map<string, CatalogEntry>()
  const skillsById = new Map<string, SkillInfo>()
  const skillsByName = new Map(skills.filter(skill => !skill.provider).map(skill => [skill.name, skill]))
  const installedByName = new Map<string, CatalogEntry>()
  const installedByIdentifier = new Map<string, CatalogEntry>()
  const installedIdentifiers = new Set(Object.keys(hubData?.installed ?? {}))

  const localEntries = skills.flatMap(skill =>
    parseCatalog('skills', [
      {
        name: skill.name,
        description: skill.description,
        category: skill.category,
        source:
          skill.provider && skill.identifier && registeredSources.has(skill.identifier.split(':')[0])
            ? skill.identifier.split(':')[0]
            : skill.provenance === 'bundled'
              ? 'built-in'
              : skill.provenance === 'hub'
                ? 'hub'
                : 'local',
        ...(skill.provider && skill.identifier && registeredSources.has(skill.identifier.split(':')[0])
          ? {
              provider: skill.provider,
              identifier: skill.identifier,
              author: skill.provider.author,
              version: skill.installed_version
            }
          : {})
      }
    ]).map(entry => {
      const provider = entry.provider
        ? providerInstall(
            skill,
            providerUpdateVerdict(
              entry.identifier,
              managedUpdates,
              sources,
              skill.installed_version,
              skill.installation_revision
            ),
            managedUpdates
          )
        : undefined

      const hubName = entry.provider ? null : skill.hub_name
      const updateIdentifier = hubName ? hubUpdates.get(hubName) : undefined

      const installed = {
        ...entry,
        // Recorded and declared names are separate id spaces: another skill may declare a hub install's folder
        // name. The recorded one outlives an update that changes the declared one.
        id: entry.provider ? entry.identifier : hubName ? `installed:hub::${hubName}` : `installed:${skill.name}`,
        folder: skill.path,
        ...(provider ? { management: provider.management } : {}),
        installIdentifier: entry.provider ? entry.identifier : null,
        locked: !!skill.locked,
        usage: usageOf(skill),
        updateAvailable: provider
          ? provider.updateAvailable
          : updateIdentifier !== undefined || (isHubByNameOnly(skill) && hubUpdates.has(skill.name))
      }

      skillsById.set(installed.id, skill)

      if (hubName) {
        hubInstalls.set(installed.id, { name: hubName, updateIdentifier })
        installedByHubName.set(hubName, installed)
      }

      if (!entry.provider) {
        installedByName.set(skill.name, installed)
      }

      if (entry.provider) {
        installedByIdentifier.set(entry.identifier, installed)
      }

      return installed
    })
  )

  const hubRow = (recorded: string, declared = recorded) => {
    const named = installedByName.get(declared)

    return installedByHubName.get(recorded) ?? (named && isHubByNameOnly(skillsById.get(named.id)!) ? named : undefined)
  }

  for (const [identifier, record] of Object.entries(hubData?.installed ?? {})) {
    const installed = record.name ? hubRow(record.name) : undefined

    if (installed) {
      installedByIdentifier.set(identifier, installed)
    }
  }

  const official = officialData?.skills ?? []

  const officialEntries = parseCatalog(
    'skills',
    official.map(skill => ({
      ...skill,
      source: 'optional',
      installIdentifier: skill.identifier
    }))
  )

  const officialByIdentifier = new Map(officialEntries.map(entry => [entry.identifier, entry]))

  for (const skill of official) {
    if (!skill.installed) {
      continue
    }

    installedIdentifiers.add(skill.identifier)
    const installed = hubRow(skill.identifier.split('/').at(-1)!, skill.name)

    if (installed) {
      installedByIdentifier.set(skill.identifier, installed)
    }
  }

  const officialFor = (entry: CatalogEntry) => {
    if (entry.source !== 'optional') {
      return undefined
    }

    const identifier = entry.installIdentifier ?? entry.identifier
    const exact = officialByIdentifier.get(identifier)

    if (exact) {
      return exact
    }

    if (identifier !== entry.name && identifier !== `official/${entry.name}`) {
      return undefined
    }

    // Old public snapshots omit optional identifiers. Only the official
    // optional namespace can use this fallback, never community lookalikes.
    return officialEntries.find(skill => skill.name === entry.name && skill.category === entry.category)
  }

  const matchInstalled = (entry: CatalogEntry): CatalogEntry | undefined => {
    const exact = installedByIdentifier.get(entry.installIdentifier ?? entry.identifier)

    if (exact) {
      return exact
    }

    if (entry.source === 'built-in') {
      const bundled = installedByName.get(entry.name)

      if (bundled && skillsById.get(bundled.id)?.provenance === 'bundled') {
        return bundled
      }
    }

    const optional = officialFor(entry)

    return optional ? (installedByIdentifier.get(optional.identifier) ?? optional) : undefined
  }

  // CatalogBrowser merges these supplemental rows with the public feed.
  // Optional rows remain available even offline / ahead of the snapshot;
  // membership here is NOT installation — isInstalled owns that decision.
  const entries = [
    ...localEntries,
    ...officialEntries.filter(entry => !installedByIdentifier.has(entry.identifier) && !skillsByName.has(entry.name))
  ]

  return { entries, hubInstalls, skillsById, skillsByName, installedIdentifiers, matchInstalled, officialFor }
}
