import { useStore } from '@nanostores/react'
import { hashKey, skipToken, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { getStatus } from '@/api/config'
import { saveMcpServerEnabled } from '@/api/mcp'
import {
  type CatalogAttempt,
  type CatalogPluginReport,
  checkCatalogPlugin,
  getCatalogSetup,
  updateCatalogProfile
} from '@/api/profiles'
import { hermesConfigKey } from '@/app/hooks/use-config-record'
import { $pluginRecords } from '@/contrib/plugins-store'
import { marketSkipKey } from '@/lib/market-skip-prefs'
import { storedStringRecord } from '@/lib/storage'
import { COMMIT_SHA_RE } from '@/store/agent-plugins'

import { agentOverviewQueries } from '../../agent-settings/overview-queries'
import { pluginServersQueryKey } from '../connectors/data/keys'

import {
  type AppPackActions,
  appPackConfigureHref,
  type AppPackDependency,
  type AppPackOwner,
  useAppPack
} from './app-pack'
import { useAppPackCopy } from './app-pack-copy'
import { withDesktopState } from './app-pack-dependencies'
import { isAppPackOwner } from './app-pack-install'
import type { AgentRecipe } from './catalog'
import { missingRoute, needsNewerHermes, newerHermesDetail, readableVersion, unanswered } from './gateway-support'
import { useMarketCopy } from './market-copy'
import { saveMarketSkip } from './market-setup-choices'
import {
  decisionKey,
  reportedPlugin,
  samePlugin,
  sameRequirement,
  setupItems,
  updatePreview,
  validateSetup
} from './market-setup-data'
import type { useMarketAgents } from './use-market-agents'

type Market = ReturnType<typeof useMarketAgents>
type Decision = 'skipped' | 'declined' | 'failed'
type Choices = Record<string, { state: string; decision: Decision }>

const VALID_PLUGIN_KEY_RE = /^[a-zA-Z0-9_][a-zA-Z0-9_.:-]*$/
const UNSUPPORTED_APPROVE_RE = /(?:^|\s)(?:404|405|422)(?::|\s|$)/

function useDecisions(owner: AppPackOwner | null, id: string, items: AppPackDependency[]) {
  const client = useQueryClient()
  const storage = owner && isAppPackOwner(owner) ? marketSkipKey(owner.connectionId, owner.profile) : null
  const queryKey = ['market-decisions', storage, id]
  // An installed plugin and its proposed replacement can be visible together.
  const identity = (item: AppPackDependency) => hashKey([id, item.kind, item.name, item.ref, item.required])
  const { data = {} } = useQuery<Choices>({
    queryKey,
    queryFn: skipToken,
    initialData: () => {
      const saved = storage ? storedStringRecord(storage) : {}
      return Object.fromEntries(
        Object.entries(saved).map(([key, state]) => [key, { state, decision: 'skipped' as const }])
      )
    },
    gcTime: 0
  })

  const stateOf = (item: AppPackDependency) => hashKey([item.status, item.scope, decisionKey(item)])

  // Only persist an explicit optional plugin skip, never an outcome or approval.
  function persist(item: AppPackDependency, state: string | null = null) {
    if (!storage || item.kind !== 'plugin' || item.required || !item.ref) {
      return
    }
    saveMarketSkip(storage, identity(item), state)
  }
  function remember(item: AppPackDependency, value?: Decision) {
    // The button receives the displayed row, possibly already labelled Skipped.
    // Compare only the underlying report, not that transient presentation.
    const key = identity(item)
    const raw = items.find(row => identity(row) === key) ?? item
    const state = stateOf(raw)
    persist(item, value === 'skipped' ? state : null)
    client.setQueryData<Choices>(queryKey, old => {
      const next = { ...old }
      if (value) {
        next[key] = { state, decision: value }
      } else {
        delete next[key]
      }
      return next
    })
  }
  useEffect(() => {
    for (const item of items) {
      if (item.status === 'ready' && data[identity(item)]) {
        remember(item)
      }
    }
  })
  function present(item: AppPackDependency): AppPackDependency {
    const choice = data[identity(item)]
    if (
      !choice ||
      (choice.decision === 'skipped' && item.required) ||
      !item.action ||
      item.status === 'ready' ||
      item.status === 'blocked' ||
      item.status === 'recalled' ||
      item.status === 'restart' ||
      choice.state !== stateOf(item)
    ) {
      return item
    }
    return { ...item, status: choice.decision }
  }
  // AppPack keys the live review by status. Retire the durable skip at retry,
  // but let verification replace the in-sheet label without closing the review.
  return { remember, present, retry: (item: AppPackDependency) => persist(item) }
}

/** Whether only a newer Hermes on that machine helps. Trying again cannot. */
function useOutdated(
  { id, bundled, requiresHermes, newerFormat }: AgentRecipe,
  market: Market,
  route: Market['setupRoute'],
  installed: boolean,
  noSetupRoute: boolean,
  active: boolean
) {
  // The gateway checks this too, but an older one answers with the same error as for a broken package.
  const hermes = useQuery({
    queryKey: ['market-hermes', route?.connectionId],
    queryFn: async () => (await getStatus(route)).version,
    enabled: Boolean(active && requiresHermes && route && !installed),
    networkMode: 'always',
    retry: false,
    gcTime: 0
  })
  /** With an unreadable version the machine refuses every agent that states a minimum. */
  const refusesMinimum = Boolean(requiresHermes) && !readableVersion(hermes.data)
  if (market.outdated || noSetupRoute) {
    return { outdated: true, refusesMinimum }
  }
  const unknownHere = bundled && market.entries?.some(row => row.name === id) === false
  const outdated = !installed && (Boolean(newerFormat) || unknownHere || needsNewerHermes(requiresHermes, hermes.data))
  return { outdated, refusesMinimum }
}

/** Only the open sheet reads setup. A new copy starts with no status, even
 * when a previous copy has a request in flight or a review open. */
export function useMarketSetup(
  recipe: AgentRecipe,
  profile: string | undefined,
  market: Market,
  busy: boolean,
  onBusyChange: (busy: boolean) => void,
  {
    active = true,
    onUpdated
  }: {
    /** Off for a preview that nobody looks at yet. */
    active?: boolean
    onUpdated?: () => void
  } = {}
) {
  const copy = useMarketCopy()
  const labels = useAppPackCopy()
  const navigate = useNavigate()
  const client = useQueryClient()
  const records = useStore($pluginRecords)
  const { id, version, sha } = recipe
  const { setupRoute: source } = market
  const owner = source && profile ? { ...source, profile } : null
  const route = owner ?? source
  const enabled = Boolean(
    active && route && (owner ? isAppPackOwner(owner) : !recipe.newerFormat) && !market.receiptsPending && !market.error
  )
  const key = [route?.connectionId, profile, source?.profile, id, version, sha]
  // The normal setup GET is stateless. Carry a pending restart or uncertain
  // outcome through the installer's automatic read, not across a later check.
  const pendingRead = useRef<{ route: string; row: CatalogPluginReport; attempt: CatalogAttempt } | null>(null)
  const [guide, setGuide] = useState<string>()
  const [unsupportedApprove, setUnsupportedApprove] = useState<string>()
  const [notice, setNotice] = useState<{ route: string; warnings: string[] }>()
  const options = {
    queryKey: ['market-setup', ...key],
    networkMode: 'always' as const,
    retry: false,
    gcTime: 0,
    staleTime: 0,
    queryFn: async () => {
      if (!enabled || !route) {
        throw new Error(copy.offline)
      }
      const data = validateSetup(await getCatalogSetup(id, route, Boolean(profile)), recipe, profile)
      const last = pendingRead.current
      if (!last || last.route !== hashKey(key)) {
        return data
      }
      pendingRead.current = null
      // The catalog may have moved since. An interrupted verify saved the row from before the install.
      const same = (row: CatalogPluginReport) =>
        sameRequirement(row, last.row) &&
        row.identifier === last.row.identifier &&
        row.profile === last.row.profile &&
        (!last.row.installed_ref || row.installed_ref === last.row.installed_ref)
      const mark = (row: CatalogPluginReport) => (same(row) ? { ...row, attempt: last.attempt } : row)
      return {
        ...data,
        plugins: data.plugins.map(mark),
        update: data.update ? { ...data.update, plugins: data.update.plugins.map(mark) } : null
      }
    }
  }
  const query = useQuery({ ...options, enabled, refetchOnReconnect: false, refetchOnWindowFocus: false })
  const data = enabled && !query.isError ? query.data : undefined
  const { legacy, declaresPlugins, waiting, failed } = setupAvailability()
  const current = setupItems(recipe, data, owner)
  const { update, candidates, additions, preview } = reviewUpdate()
  const items = [...current, ...additions]
  const { remember, present, retry } = useDecisions(owner, id, items)
  const approveUnsupported = unsupportedApprove === hashKey(key)
  const dependencies = items.map(item => {
    if (requiresCli(item)) {
      const approve = canApproveInApp(item)
      if (!approve && !grantCommand(item)) {
        return { ...item, action: undefined, status: 'blocked' as const }
      }
      return present({ ...item, canApproveCapabilities: approve })
    }
    return present(item)
  })
  const { outdated, refusesMinimum } = useOutdated(
    recipe,
    market,
    route,
    Boolean(profile),
    failed && missingRoute(query.error),
    active
  )
  const failure = unanswered(query.error) ? labels.noAnswer : labels.refreshError

  function reviewUpdate() {
    const update =
      owner &&
      !recipe.newerFormat &&
      data?.update &&
      data.update.installed_version === data.version &&
      data.update.token &&
      Array.isArray(data.update.plugins) &&
      data.update.plugins.every(row => row.profile === profile)
        ? data.update
        : undefined
    const candidates = update?.plugins.filter(row => !data?.plugins.some(installed => samePlugin(installed, row))) ?? []
    const additions = candidates.map(row => {
      const item = reportedPlugin(owner, row)
      return { ...item, title: `${item.title || item.name} · ${copy.forUpdate} ${update?.version}` }
    })
    const pending = additions.some(item => {
      const checked = withDesktopState(item, records)
      return (
        item.required && (checked.status !== 'ready' || (checked.desktopStatus && checked.desktopStatus !== 'ready'))
      )
    })
    const preview = update && updatePreview(update, !pending, recipe.routines)
    return { update, candidates, additions, preview }
  }

  function setupAvailability() {
    const declaresPlugins = recipe.plugins.length > 0
    // Older catalog POST models forbid extra fields. Never replay a failed Add
    // without pins; only use the old shape on a missing setup route for a plain agent.
    const legacy = !declaresPlugins && missingRoute(query.error)
    const waiting = enabled && query.isPending
    const failed =
      (!enabled && Boolean(declaresPlugins || (profile && source)) && !market.receiptsPending && !market.error) ||
      (query.isError && !legacy)
    return { legacy, declaresPlugins, waiting, failed }
  }

  function reviewedRelease() {
    return !legacy && (version || sha)
      ? { ...(version ? { expected_version: version } : {}), ...(sha ? { expected_sha: sha } : {}) }
      : undefined
  }

  function assertOwner(target: AppPackOwner) {
    if (
      !owner ||
      !isAppPackOwner(target) ||
      target.connectionId !== owner.connectionId ||
      target.profile !== profile ||
      !enabled
    ) {
      throw new Error(labels.ownerError)
    }
  }
  async function refresh(target: AppPackOwner) {
    assertOwner(target)
    await client.fetchQuery(options)
  }
  function review(target: AppPackOwner, item: AppPackDependency) {
    assertOwner(target)
    const candidate = candidates.find(row => samePlugin(row, item))
    const row = candidate ?? data?.plugins.find(row => samePlugin(row, item))
    if (!row || !row.ref || row.identifier !== item.identifier || row.profile !== target.profile) {
      throw new Error(labels.reviewError)
    }
    return {
      row,
      check: { id, plugin: row.name, ref: row.ref, ...(candidate ? { expected_token: update!.token } : {}) }
    }
  }
  const actions: AppPackActions = {
    refresh,
    configure(target, item) {
      assertOwner(target)
      remember(item)
      if (requiresCli(item)) {
        setGuide(hashKey([...key, decisionKey(item)]))
        return
      }
      void navigate(appPackConfigureHref(target, item))
    },
    skip(target, item) {
      assertOwner(target)
      setGuide(undefined)
      if (!item.required) {
        remember(item, 'skipped')
      }
    },
    async prepareInstall(target, item) {
      const { row, check } = review(target, item)
      retry(item)
      try {
        const result = await checkCatalogPlugin(target, { ...check, phase: 'prepare' })
        if (hashKey([result.plugin]) !== hashKey([row])) {
          throw new Error(labels.reviewError)
        }
      } catch (error) {
        remember(item)
        await refresh(target)
        throw error
      }
    },
    async verifyInstall(target, item, outcome) {
      const { row, check } = review(target, item)
      // Even an interrupted verification must not turn an install into Ready.
      const result = { route: hashKey(key), row, attempt: 'uncertain' as CatalogAttempt }
      pendingRead.current = result
      const { plugin } = await checkCatalogPlugin(target, { ...check, phase: 'verify', outcome })
      if (!sameRequirement(plugin, row) || plugin.profile !== target.profile || plugin.identifier !== row.identifier) {
        throw new Error(labels.reviewError)
      }
      const attempt = plugin.attempt ?? outcome
      if (pendingRead.current === result) {
        pendingRead.current =
          attempt === 'restart_required' || attempt === 'uncertain' ? { ...result, row: plugin, attempt } : null
      }
      remember(item, attempt === 'failed' || attempt === 'declined' ? attempt : undefined)
    },
    async applyUpdate(target, reviewed, choices) {
      assertOwner(target)
      if (!preview?.canApply || reviewed.reviewId !== preview.reviewId) {
        throw new Error(labels.updateError)
      }
      const result = await updateCatalogProfile(target, id, reviewed.reviewId, choices)
      if (result.name !== target.profile || result.version !== reviewed.to) {
        throw new Error(labels.updateError)
      }
      setNotice({ route: hashKey(key), warnings: result.warnings })
      void client.invalidateQueries({
        queryKey: agentOverviewQueries.routines({ connectionId: target.connectionId, profile: target.profile }).queryKey
      })
      market.refresh()
      onUpdated?.()
    },
    async enableMcp(target, item) {
      assertOwner(target)
      const row = data?.requirements.find(req => req.kind === 'mcp' && req.name === item.name && req.enabled === false)
      if (!row || item.kind !== 'mcp') {
        throw new Error(labels.reviewError)
      }
      const scope = { connectionId: target.connectionId, profile: target.profile }
      const result = await saveMcpServerEnabled(item.name, true, scope)
      if (!result?.ok || result.enabled !== true) {
        throw new Error(labels.failed)
      }
      remember(item)
      void client.invalidateQueries({ queryKey: hermesConfigKey(scope) })
      void client.invalidateQueries({ queryKey: pluginServersQueryKey(scope) })
    },
    async approvePlugin(target, item) {
      const { row, check } = review(target, item)
      if (!row.installed_ref || !COMMIT_SHA_RE.test(row.installed_ref) || !row.pending_capabilities?.length) {
        throw new Error(labels.reviewError)
      }
      retry(item)
      let plugin: CatalogPluginReport
      try {
        ;({ plugin } = await checkCatalogPlugin(target, {
          ...check,
          phase: 'approve',
          installed_ref: row.installed_ref,
          capabilities: [...row.pending_capabilities]
        }))
      } catch (error) {
        const message = error instanceof Error ? error.message : ''
        if (UNSUPPORTED_APPROVE_RE.test(message) && grantCommand(item)) {
          setUnsupportedApprove(hashKey(key))
          setGuide(hashKey([...key, decisionKey(item)]))
          return
        }
        remember(item)
        throw error
      }
      if (!sameRequirement(plugin, row) || plugin.profile !== target.profile || plugin.identifier !== row.identifier) {
        throw new Error(labels.reviewError)
      }
      if (plugin.attempt === 'restart_required') {
        pendingRead.current = { route: hashKey(key), row: plugin, attempt: 'restart_required' }
      }
      setGuide(undefined)
      remember(item)
    }
  }

  function isAmbiguousPlugin(item: AppPackDependency) {
    if (!data) {
      return true
    }
    const { pluginKey } = item
    // An unchanged pin appears in both reports but has just one Configure button.
    // Don't offer a key if the two reads disagree about the installed plugin.
    return [...data.plugins, ...(update?.plugins ?? [])].some(row => {
      if (row.name !== item.name) {
        return Boolean(pluginKey) && row.plugin_key === pluginKey
      }
      return (
        row.ref === item.ref &&
        (row.installed !== true ||
          !needsPermissions(row) ||
          row.catalog_ref !== item.catalogRef ||
          row.identifier !== item.identifier ||
          row.plugin_key !== pluginKey)
      )
    })
  }
  function canApproveInApp(item: AppPackDependency) {
    return Boolean(
      !approveUnsupported &&
      data &&
      item.action === 'configure' &&
      (!data.update || update) &&
      item.identifier &&
      item.installedRef &&
      COMMIT_SHA_RE.test(item.installedRef) &&
      item.pendingCapabilities?.length &&
      typeof item.pluginKey === 'string' &&
      VALID_PLUGIN_KEY_RE.test(item.pluginKey) &&
      !isAmbiguousPlugin(item)
    )
  }
  function grantCommand(item: AppPackDependency) {
    if (!data || item.action !== 'configure' || (data.update && !update)) {
      return
    }
    // Profile setup verifies the entire release, even when the plugin pin is unchanged.
    if (!update && (!version || version === data.version)) {
      return `hermes profile setup ${profile}`
    }
    const { pluginKey } = item
    if (!item.identifier || typeof pluginKey !== 'string' || !VALID_PLUGIN_KEY_RE.test(pluginKey)) {
      return
    }
    if (!isAmbiguousPlugin(item)) {
      return `hermes -p ${profile} plugins enable ${pluginKey}`
    }
  }
  function needsPermissions(row: CatalogPluginReport) {
    return (
      row.action === 'review_capabilities' ||
      (row.action === 'review_enable' && Boolean(row.pending_capabilities?.length))
    )
  }
  function requiresCli(item: AppPackDependency) {
    return (
      item.kind === 'plugin' &&
      [...(data?.plugins ?? []), ...candidates].some(row => samePlugin(row, item) && needsPermissions(row))
    )
  }
  const guidance = dependencies.filter(item => requiresCli(item) && hashKey([...key, decisionKey(item)]) === guide)
  // An older machine has no setup for an added copy: its rows then only say what the agent declares.
  const managed = Boolean(owner && !legacy)
  const pack = useAppPack({
    actions,
    busy,
    dependencies,
    failed,
    failure,
    loading: waiting,
    onBusyChange,
    owner: managed ? owner : null,
    update: preview
  })

  function describeCopy() {
    return {
      owner: owner && isAppPackOwner(owner) ? owner : null,
      /** The release this copy runs. */
      installedVersion: owner ? data?.version : undefined,
      /** Its servers that are switched off. */
      off: owner ? current.filter(item => item.server?.enabled === false) : [],
      /** Whether the agent cannot be added now. */
      blocked: !profile && (waiting || failed || outdated || Boolean(declaresPlugins && !data))
    }
  }

  /** Why this copy's update is held back for a newer Hermes. */
  function heldUpdate() {
    if (!owner || !data) {
      return undefined
    }
    if (typeof data.update_error === 'string' && data.update_error) {
      return data.update_error
    }
    return recipe.newerFormat && version !== data.version ? copy.outdated : undefined
  }

  return {
    ...describeCopy(),
    heldUpdate: heldUpdate(),
    /** The machine's own reason when only a newer Hermes there can add this agent. */
    newerHermes: !owner && query.isError ? newerHermesDetail(query.error) : undefined,
    managed,
    pack,
    /** Permissions this machine can only grant from its command line. */
    guides:
      managed &&
      guidance.map(item => (
        <section className="market-card market-guide" key={decisionKey(item)}>
          <h4>
            {labels.needsConsent} · {item.title || item.name}
          </h4>
          <p role="status">
            {copy.grants} <bdi>{market.machine}</bdi>
          </p>
          <code className="select-text wrap-anywhere" dir="ltr">
            {grantCommand(item)}
          </code>
        </section>
      )),
    /** What this copy needs, and apart from it what only its update needs. */
    items: pack.items.slice(0, current.length),
    updateItems: pack.items.slice(current.length),
    warnings: notice?.route === hashKey(key) ? notice.warnings : [],
    waiting,
    failed,
    failure,
    outdated,
    refusesMinimum,
    retrying: query.isFetching,
    retry: () => void query.refetch(),
    toolsets: data?.toolsets,
    release: reviewedRelease()
  }
}
