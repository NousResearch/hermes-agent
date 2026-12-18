import { useQuery } from '@tanstack/react-query'
import { type ReactNode, useEffect, useMemo, useRef, useState } from 'react'

import { capabilityScoped } from '@/api/client'
import { Loader } from '@/components/ui/loader'
import { getOfficialSkills, getSkillHubUpdates, type ProfileScope, profileScopeKey } from '@/hermes'
import { useI18n } from '@/i18n'
import { memoArgs } from '@/lib/memo-args'
import { HUB_SOURCES_KEY, installHubSkill, notifyHubActionFailed, OFFICIAL_SKILLS_KEY } from '@/store/hub-actions'
import { notify } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'
import type { SkillInfo } from '@/types/hermes'
import type { SkillHubSourcesResponse } from '@/types/skill-hub'

import { skillSearchTerms, usageOf } from '../skills/skills-data'

import { CatalogAlert } from './catalog-alert'
import { CatalogBrowser } from './catalog-browser'
import { type CatalogEntry, parseCatalog } from './catalog-data'
import type { CatalogStarters } from './catalog-starters'
import { curatedSkillStarters } from './curated-starters'
import { stageStarterDraft, starterAgentFor } from './stage-starter'

interface SkillCatalogProps {
  skills: SkillInfo[]
  agentLayout?: boolean
  profile: ProfileScope
  query?: string
  onQueryChange?: (value: string) => void
  drilldownActive?: boolean
  onDrilldownChange?: (active: boolean) => void
  actions?: ReactNode
  headerActions?: ReactNode
  installedPending?: boolean
  notice?: ReactNode
  renderDetailPane?: (skill: SkillInfo) => ReactNode
  onDetailEscape?: () => boolean
  onDetailExit?: () => void
  renderInstalledDetail: (skill: SkillInfo, inDialog?: boolean) => ReactNode
  renderInstalledAction?: (skill: SkillInfo, surface?: 'detail' | 'item') => ReactNode | false
}

/** The profile's installed skills as catalog rows, with the lookups the browser matches the public
 *  feed against. Memoized across visits on the query results' identities: the browser's own
 *  ~100k-row merge is keyed on what this returns, so a fresh object per mount would redo it all. */
const installedSkillCatalog = memoArgs(function installedSkillCatalog(
  skills: SkillInfo[],
  hubData: SkillHubSourcesResponse | undefined,
  officialData: Awaited<ReturnType<typeof getOfficialSkills>> | undefined,
  updatesData: Awaited<ReturnType<typeof getSkillHubUpdates>> | undefined
) {
  const updatable = new Set((updatesData?.updates ?? []).map(row => row.name))
  const skillsById = new Map<string, SkillInfo>()
  const skillsByName = new Map(skills.map(skill => [skill.name, skill]))
  const installedByName = new Map<string, CatalogEntry>()
  const installedByIdentifier = new Map<string, CatalogEntry>()
  const installedIdentifiers = new Set(Object.keys(hubData?.installed ?? {}))

  const localEntries = parseCatalog(
    'skills',
    skills.map(skill => ({
      name: skill.name,
      description: skill.description,
      category: skill.category,
      source: skill.provenance === 'bundled' ? 'built-in' : skill.provenance === 'hub' ? 'hub' : 'local'
    }))
  ).map(entry => {
    const skill = skillsByName.get(entry.name)!

    const installed = {
      ...entry,
      id: `installed:${skill.name}`,
      installIdentifier: null,
      locked: !!skill.locked,
      usage: usageOf(skill),
      updateAvailable: skill.provenance === 'hub' && updatable.has(skill.name)
    }

    skillsById.set(installed.id, skill)
    installedByName.set(skill.name, installed)

    return installed
  })

  for (const [identifier, record] of Object.entries(hubData?.installed ?? {})) {
    const installed = record.name ? installedByName.get(record.name) : undefined

    if (installed && skillsById.get(installed.id)?.provenance === 'hub') {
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
    const installed = installedByName.get(skill.name)

    if (installed && skillsById.get(installed.id)?.provenance === 'hub') {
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

  // Skills install by name, so a same-named entry can never be added beside the installed one.
  const isInstalled = (entry: CatalogEntry) => {
    if (skillsById.has(entry.id) || skillsByName.has(entry.name)) {
      return true
    }

    const matched = matchInstalled(entry)

    if (matched && skillsById.has(matched.id)) {
      return true
    }

    const optional = officialFor(entry)

    return installedIdentifiers.has(optional?.identifier ?? entry.installIdentifier ?? entry.identifier)
  }

  // The name guarantee above only holds for first-party namespaces, where a
  // shared name is the same skill. Community feeds carry distinct skills that
  // reuse popular names, so a community row whose name is taken by an installed
  // skill is neither that skill nor installable beside it — hide it instead of
  // showing it as installed. Rows already merged into an installed one (their
  // id is the installed row's) stay visible.
  const isSuperseded = (entry: CatalogEntry) =>
    entry.source !== 'official' && !entry.id.startsWith('installed:') && skillsByName.has(entry.name)

  return { entries, skillsById, isInstalled, isSuperseded, matchInstalled, officialFor }
})

/** Public discovery and the profile's local skills share one browser. Management
 * stays in SkillsTab; catalog install actions have exactly one owner here. */
export function SkillCatalog(props: SkillCatalogProps) {
  return <ScopedSkillCatalog key={profileScopeKey(props.profile)} {...props} />
}

function ScopedSkillCatalog({
  skills,
  agentLayout,
  profile,
  query,
  onQueryChange,
  drilldownActive,
  onDrilldownChange,
  actions,
  headerActions,
  installedPending,
  notice,
  renderDetailPane,
  onDetailEscape,
  onDetailExit,
  renderInstalledDetail,
  renderInstalledAction
}: SkillCatalogProps) {
  const { t } = useI18n()
  // The redesign keeps the feed's frame still while the hub fills in; rows arrive in place.
  const redesign = usePortalShell()
  const h = t.skills.hub

  // "Try …" nudges from the user's own skills: search reads categories, not just names.
  const searchHints = useMemo(
    () => (skills.length ? skillSearchTerms(skills).map(term => t.common.tryHint(term)) : undefined),
    [skills, t]
  )

  const mounted = useRef(true)
  const pending = useRef(new Set<string>())
  const [installing, setInstalling] = useState<ReadonlySet<string>>(new Set())

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- lifecycle guard drops stale async completions; it does not mirror an atom
  useEffect(() => {
    mounted.current = true

    return () => {
      mounted.current = false
    }
  }, [])

  const {
    data: officialData,
    error: officialError,
    refetch: refreshOfficial
  } = useQuery({
    queryKey: [...OFFICIAL_SKILLS_KEY, profileScopeKey(profile)],
    queryFn: () => getOfficialSkills(profile),
    staleTime: 60_000,
    retry: false
  })

  const hasHubSkills = skills.some(skill => skill.provenance === 'hub')

  const {
    data: hubData,
    isPending: hubPending,
    error: hubError,
    refetch: refreshHub
  } = useQuery({
    queryKey: [...HUB_SOURCES_KEY, profileScopeKey(profile)],
    // SkillInfo has provenance, not a source identifier. Read the installed
    // lock map rather than guessing identity from a community skill's name.
    // The older getSkillHubSources helper cannot carry a connection pin.
    queryFn: () =>
      window.hermesDesktop.api<SkillHubSourcesResponse>({
        ...capabilityScoped(profile),
        path: '/api/skills/hub/sources',
        timeoutMs: 45_000
      }),
    enabled: hasHubSkills,
    staleTime: 60_000,
    retry: false
  })

  // Upstream check fetches every hub skill's source: cache it for a while, and
  // never let a slow or failed check hold up the page.
  const { data: updatesData } = useQuery({
    queryKey: [...HUB_SOURCES_KEY, 'updates', profileScopeKey(profile)],
    queryFn: () => getSkillHubUpdates(profile),
    enabled: hasHubSkills,
    staleTime: 15 * 60_000,
    retry: false
  })

  const catalog = installedSkillCatalog(skills, hubData, officialData, updatesData)

  const installIdentifier = (entry: CatalogEntry) => catalog.officialFor(entry)?.identifier ?? entry.installIdentifier

  const identityPending = hasHubSkills && (hubPending || Boolean(hubError))

  const install = (entry: CatalogEntry) => {
    const identifier = installIdentifier(entry)

    if (
      installedPending ||
      identityPending ||
      !identifier ||
      catalog.isInstalled(entry) ||
      pending.current.has(identifier)
    ) {
      return
    }

    pending.current.add(identifier)
    setInstalling(new Set(pending.current))
    notify({ kind: 'success', title: h.installStarted(entry.name), message: h.actionLog })
    void installHubSkill(identifier, profile)
      .catch(err => {
        if (mounted.current) {
          notifyHubActionFailed(err, h.actionFailed, entry.name, profile)
        }
      })
      .finally(() => {
        pending.current.delete(identifier)

        if (mounted.current) {
          setInstalling(new Set(pending.current))
        }
      })
  }

  // Reviewed starters for first-party skills, staged as a draft whatever the skill's state; the
  // detail says first when the agent could not use it yet.
  const starters = (entry: CatalogEntry): CatalogStarters => {
    const installed = catalog.isInstalled(entry)
    const skill = skills.find(row => row.name === entry.name)

    const off = installed && skill?.enabled === false

    return {
      prompts: curatedSkillStarters(entry),
      readiness: installed ? (off ? 'off' : 'ready') : installedPending ? 'checking' : 'uninstalled',
      onChoose: prompt => void stageStarterDraft(starterAgentFor(profile), prompt, off ? { name: entry.name } : undefined)
    }
  }

  return (
    <CatalogBrowser
      actions={actions}
      agentLayout={agentLayout}
      drilldownActive={drilldownActive}
      headerActions={headerActions}
      installedEntries={catalog.entries}
      installedPending={installedPending || identityPending}
      isInstalled={catalog.isInstalled}
      isInstalling={entry => installing.has(installIdentifier(entry) ?? '')}
      isSuperseded={catalog.isSuperseded}
      kind="skills"
      matchInstalled={catalog.matchInstalled}
      notice={
        <>
          {notice}
          {(officialError || hubError) && (
            <CatalogAlert
              onRetry={() => {
                if (officialError) {
                  void refreshOfficial()
                }

                if (hubError) {
                  void refreshHub()
                }
              }}
              retryLabel={t.skills.refresh}
              title={t.skills.skillsLoadFailed}
            >
              {(hubError ?? officialError)?.message}
            </CatalogAlert>
          )}
          {!redesign && hasHubSkills && hubPending && !installedPending && !notice && (
            <Loader
              className="mx-auto my-2 size-6 text-(--ui-text-tertiary)"
              label={t.skills.loading}
              type="rose-curve"
            />
          )}
        </>
      }
      onDetailEscape={onDetailEscape}
      onDetailExit={onDetailExit}
      onDrilldownChange={onDrilldownChange}
      onInstall={install}
      onQueryChange={onQueryChange}
      query={query}
      renderDetailPane={entry => {
        const skill = catalog.skillsById.get(entry.id)

        return skill && renderDetailPane ? renderDetailPane(skill) : null
      }}
      renderInstalledAction={(entry, surface) => {
        const skill = catalog.skillsById.get(entry.id)

        return skill && renderInstalledAction ? renderInstalledAction(skill, surface) : null
      }}
      renderInstalledDetail={(entry, inDialog) => {
        const skill = catalog.skillsById.get(entry.id)

        return skill ? renderInstalledDetail(skill, inDialog) : null
      }}
      searchHints={searchHints}
      starters={starters}
    />
  )
}
