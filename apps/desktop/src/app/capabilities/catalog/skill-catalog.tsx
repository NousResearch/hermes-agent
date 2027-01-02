import { useQuery } from '@tanstack/react-query'
import { type ReactNode, useEffect, useMemo, useRef, useState } from 'react'

import { capabilityScoped } from '@/api/client'
import { Loader } from '@/components/ui/loader'
import { getOfficialSkills, type ProfileScope, profileScopeKey } from '@/hermes'
import { useI18n } from '@/i18n'
import { memoArgs } from '@/lib/memo-args'
import { installHubSkill, notifyHubActionFailed } from '@/store/hub-actions'
import { notify } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'
import type { SkillInfo } from '@/types/hermes'
import type { CatalogSource } from '@/types/skill-catalog'
import type { SkillHubSourcesResponse } from '@/types/skill-hub'

import { skillSearchTerms } from '../skills/skills-data'

import { CatalogAlert } from './catalog-alert'
import { CatalogBrowser } from './catalog-browser'
import type { CatalogEntry } from './catalog-data'
import { useProviderAction } from './provider-action'
import { useProviderCatalog, useProviderUpdates } from './provider-catalog'
import { ProviderActions, ProviderDetail, ProviderNotices } from './provider-detail'
import { ProviderReviewDialog } from './provider-review-dialog'
import { buildSkillCatalog, type HubInstall, inventoryGeneration } from './skill-catalog-data'
import { bootstrapKey, sourceLifecycle } from './source-lifecycle'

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
  onDetailLeave?: (leave: () => void) => void
  renderInstalledDetail: (skill: SkillInfo, inDialog?: boolean, hub?: HubInstall) => ReactNode
  renderInstalledAction?: (skill: SkillInfo, surface?: 'detail' | 'item') => ReactNode | false
  /** The agent's on/off switch for a source-managed install. Enabling is an agent preference,
   *  not a source action, so it sits beside the reviewed actions; no other local action does. */
  renderManagedToggle?: (skill: SkillInfo) => ReactNode
}

/** The profile's installed skills as catalog rows, with the lookups the browser matches the public
 *  feed against. Memoized across visits on the query results' identities: the browser's own
 *  ~100k-row merge is keyed on what this returns, so a fresh object per mount would redo it all. */
const installedSkillCatalog = memoArgs(function installedSkillCatalog(...args: Parameters<typeof buildSkillCatalog>) {
  const catalog = buildSkillCatalog(...args)

  // Skills install by name, so a same-named entry can never be added beside the installed one.
  const isInstalled = (entry: CatalogEntry) => isCatalogSkillInstalled(entry, catalog)

  // The name guarantee above only holds for first-party namespaces, where a
  // shared name is the same skill. Community feeds carry distinct skills that
  // reuse popular names, so a community row whose name is taken by an installed
  // skill is neither that skill nor installable beside it — hide it instead of
  // showing it as installed. Rows already merged into an installed one (their
  // id is the installed row's) stay visible.
  const isSuperseded = (entry: CatalogEntry) =>
    !entry.provider &&
    entry.source !== 'official' &&
    !entry.id.startsWith('installed:') &&
    catalog.skillsByName.has(entry.name)

  return { ...catalog, isInstalled, isSuperseded }
})

function isCatalogSkillInstalled(entry: CatalogEntry, catalog: ReturnType<typeof buildSkillCatalog>) {
  if (entry.provider) {
    return catalog.skillsById.has(entry.id) || entry.provider.managed_state === 'installed'
  }

  if (catalog.skillsById.has(entry.id) || catalog.skillsByName.has(entry.name)) {
    return true
  }

  const matched = catalog.matchInstalled(entry)

  if (matched && catalog.skillsById.has(matched.id)) {
    return true
  }

  const optional = catalog.officialFor(entry)

  return catalog.installedIdentifiers.has(optional?.identifier ?? entry.installIdentifier ?? entry.identifier)
}

// publish() filters its descriptor array on every read; the descriptor objects still belong to
// the cached bootstrap body. Key by those objects so unchanged sources do not bust the feed memo.
const stableProviderSources = memoArgs((...sources: CatalogSource[]) => sources)

const providerSourceLabels = memoArgs((sources: CatalogSource[]) =>
  sources.length ? Object.fromEntries(sources.map(source => [source.id, source.label])) : undefined
)

/** The managed installs' generations an update check is asked about. */
const managedInventory = memoArgs((skills: SkillInfo[]) =>
  Object.fromEntries(
    skills
      .filter(skill => skill.provenance === 'provider' && skill.identifier)
      .map(skill => [skill.identifier!, inventoryGeneration(skill.installed_version, skill.installation_revision)])
  )
)

const supplementalEntries = memoArgs((catalog: ReturnType<typeof installedSkillCatalog>, ...entries: CatalogEntry[]) =>
  entries.length ? [...catalog.entries, ...entries.filter(entry => !catalog.skillsById.has(entry.id))] : catalog.entries
)

interface HubIdentityLoadingProps extends Pick<SkillCatalogProps, 'installedPending' | 'notice'> {
  hasHubSkills: boolean
  hubPending: boolean
}

/** The redesign holds its frame still while the hub fills in; classic keeps its loading cue. */
function HubIdentityLoading({ hasHubSkills, hubPending, installedPending, notice }: HubIdentityLoadingProps) {
  const { t } = useI18n()
  const redesign = usePortalShell()

  return !redesign && hasHubSkills && hubPending && !installedPending && !notice ? (
    <Loader className="mx-auto my-2 size-6 text-(--ui-text-tertiary)" label={t.skills.loading} type="rose-curve" />
  ) : null
}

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
  onDetailLeave,
  renderInstalledDetail,
  renderInstalledAction,
  renderManagedToggle
}: SkillCatalogProps) {
  const { t } = useI18n()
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

  // Descriptor authority is keyed by scope and outlives this component, like the bodies it orders.
  const scope = profileScopeKey(profile)
  const lifecycle = sourceLifecycle(scope)

  const {
    data: officialData,
    dataUpdatedAt: officialUpdatedAt,
    isPending: officialPending,
    error: officialError,
    refetch: refreshOfficial
  } = useQuery({
    queryKey: bootstrapKey('official', scope),
    queryFn: () => lifecycle.issue('official', () => getOfficialSkills(profile)),
    staleTime: 60_000,
    retry: false
  })

  const hasHubSkills = skills.some(skill => skill.provenance === 'hub')
  const hasManagedSkills = skills.some(skill => skill.provenance === 'provider')

  const {
    data: hubData,
    dataUpdatedAt: hubUpdatedAt,
    isPending: hubPending,
    error: hubError,
    refetch: refreshHub
  } = useQuery({
    queryKey: bootstrapKey('hub', scope),
    // SkillInfo has provenance, not a source identifier. Read the installed
    // lock map rather than guessing identity from a community skill's name.
    // The older getSkillHubSources helper cannot carry a connection pin.
    queryFn: () =>
      lifecycle.issue('hub', () =>
        window.hermesDesktop.api<SkillHubSourcesResponse>({
          ...capabilityScoped(profile),
          path: '/api/skills/hub/sources',
          timeoutMs: 45_000
        })
      ),
    enabled: hasHubSkills,
    staleTime: 60_000,
    retry: false
  })

  const published = lifecycle.publish(
    { data: officialData, dataUpdatedAt: officialUpdatedAt, enabled: true },
    { data: hubData, dataUpdatedAt: hubUpdatedAt, enabled: hasHubSkills }
  )

  const providerSources = stableProviderSources(...published.sources)
  const bootstrapPending = officialPending || (hasHubSkills && hubPending)
  const inventory = managedInventory(skills)
  const check = useProviderUpdates(
    profile,
    { hasHubSkills, hasManagedSkills, bootstrapPending },
    providerSources,
    inventory
  )
  const updatesData = check.data

  // A source retry goes back to the bootstrap that published its descriptor.
  const refreshSources = published.origin === 'hub' ? refreshHub : refreshOfficial
  const providers = useProviderCatalog(providerSources, profile, query ?? '')
  const providerAction = useProviderAction(profile)
  const catalog = installedSkillCatalog(
    skills,
    hubData,
    officialData,
    updatesData,
    providerSources,
    check.requestFailed
  )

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
          notifyHubActionFailed(err, h.actionFailed, entry.name)
        }
      })
      .finally(() => {
        pending.current.delete(identifier)

        if (mounted.current) {
          setInstalling(new Set(pending.current))
        }
      })
  }

  return (
    <>
      {providerAction.state && (
        <ProviderReviewDialog
          controller={providerAction}
          key={`${providerAction.state.identifier}:${providerAction.state.action}`}
        />
      )}
      <CatalogBrowser
        actions={actions}
        agentLayout={agentLayout}
        detailSuppressed={!!providerAction.state}
        drilldownActive={drilldownActive}
        headerActions={headerActions}
        installedEntries={supplementalEntries(catalog, ...providers.entries)}
        installedPending={installedPending || identityPending}
        isInstalled={catalog.isInstalled}
        isInstalling={entry => installing.has(installIdentifier(entry) ?? '')}
        isSuperseded={catalog.isSuperseded}
        kind="skills"
        matchInstalled={catalog.matchInstalled}
        notice={
          <>
            {notice}
            <ProviderNotices
              catalog={providers}
              check={check}
              onRefresh={() => void refreshSources()}
              sources={providerSources}
            />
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
            <HubIdentityLoading
              hasHubSkills={hasHubSkills}
              hubPending={hubPending}
              installedPending={installedPending}
              notice={notice}
            />
          </>
        }
        onDetailEscape={onDetailEscape}
        onDetailExit={onDetailExit}
        onDetailLeave={onDetailLeave}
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

          if (!skill?.provider) {
            if (entry.provider) {
              return (
                <ProviderActions
                  disabled={!!providerAction.state}
                  entry={entry}
                  onAction={(item, action) => void providerAction.begin(item, action)}
                />
              )
            }

            return skill && renderInstalledAction ? renderInstalledAction(skill, surface) : null
          }
          // A managed install keeps the agent's switch, also before its descriptor arrives;
          // generic local actions never apply to it.
          const toggle = renderManagedToggle?.(skill) ?? null

          return entry.provider ? (
            <span className="inline-flex flex-wrap items-center gap-2">
              {toggle}
              <ProviderActions
                disabled={!!providerAction.state}
                entry={entry}
                onAction={(item, action) => void providerAction.begin(item, action)}
              />
            </span>
          ) : (
            toggle
          )
        }}
        renderInstalledDetail={(entry, inDialog) => {
          if (entry.provider) {
            return <ProviderDetail entry={entry} key={entry.id} profile={profile} />
          }
          const skill = catalog.skillsById.get(entry.id)

          if (skill?.provider) {
            return <p role="status">{bootstrapPending ? t.skills.loading : t.catalog.provider.unavailable}</p>
          }

          return skill ? renderInstalledDetail(skill, inDialog, catalog.hubInstalls.get(entry.id)) : null
        }}
        searchHints={searchHints}
        sourceMore={providers.sourceMore}
        sources={providerSourceLabels(providerSources)}
      />
    </>
  )
}
