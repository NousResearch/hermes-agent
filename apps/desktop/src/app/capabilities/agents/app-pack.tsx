import './app-pack.css'

import { useStore } from '@nanostores/react'
import { useLayoutEffect, useRef, useState } from 'react'

import type { CatalogAttempt, CatalogRoutineChange, CatalogUpdateChoices } from '@/api/profiles'
import { Button } from '@/components/ui/button'
import { $pluginRecords } from '@/contrib/plugins-store'
import { useI18n } from '@/i18n'
import { ChevronDown, MessageSquareText } from '@/lib/icons'
import { COMMIT_SHA_RE } from '@/store/agent-plugins'
import { $notifications, dismissNotification, type NotificationInput, notify } from '@/store/notifications'

import { useRoutinesCopy } from '../../routines/routines-copy'
import { catalogLabel } from '../catalog/catalog-data'

import { useAppPackCopy } from './app-pack-copy'
import { AppPackCredentials } from './app-pack-credentials'
import { type AppPackDependency, withDesktopState } from './app-pack-dependencies'
import {
  AppPackCapabilityReview,
  type AppPackOwner,
  AppPackPluginReview,
  type AppPackReview,
  inspectAppPackPlugin,
  installAppPackPlugin,
  isAppPackOwner
} from './app-pack-install'
import { RoutineChanges, SourceChange } from './app-pack-routines'
import { useMarketCopy } from './market-copy'
import { McpDisclosure, mcpServerEnvNames } from './mcp-disclosure'

export type { AppPackDependency, AppPackPluginReport } from './app-pack-dependencies'
export { appPackConfigureHref, appPackPlugin } from './app-pack-dependencies'
export type { AppPackOwner } from './app-pack-install'

export interface AppPackUpdate {
  from: string
  to: string
  reviewId: string
  changes: readonly string[]
  preserved: readonly string[]
  conflicts: readonly string[]
  /** Conflicts can be accepted only when the preview explicitly keeps every affected item. */
  canApply: boolean
  retired?: readonly string[]
  removedDependencies?: readonly string[]
  activeRoutines?: readonly string[]
  routines?: readonly CatalogRoutineChange[]
  routineNames?: ReadonlyMap<string, string>
  /** Set when this release comes from another repository or folder than the installed copy. */
  sourceChange?: { old: string; new: string } | null
}

type Result = Promise<void> | void
export interface AppPackActions {
  /** Refetch authoritative status for this copy. Reject if it could not be read. */
  refresh: (owner: AppPackOwner) => Result
  configure: (owner: AppPackOwner, item: AppPackDependency) => Result
  skip: (owner: AppPackOwner, item: AppPackDependency) => Result
  /** Both hooks are required to offer installation. Missing hooks leave preview-only rows. */
  prepareInstall?: (owner: AppPackOwner, item: AppPackDependency) => Result
  verifyInstall?: (owner: AppPackOwner, item: AppPackDependency, outcome: CatalogAttempt) => Result
  applyUpdate?: (owner: AppPackOwner, review: AppPackUpdate, choices: CatalogUpdateChoices) => Result
  /** Enable a switched-off MCP server strictly on this copy, on explicit user click only. */
  enableMcp?: (owner: AppPackOwner, item: AppPackDependency) => Result
  /** Grant reviewed pending capabilities (and enable if disabled) strictly on this copy. */
  approvePlugin?: (owner: AppPackOwner, item: AppPackDependency) => Result
  /** Omit when AgentDetails already provides its sticky Start chat / Open draft button. */
  startChat?: (owner: AppPackOwner) => Result
}

export interface AppPackProps {
  skills: readonly { name: string; title?: string; description?: string }[]
  dependencies: readonly AppPackDependency[]
  /** null is review-only, before Add. */
  owner: AppPackOwner | null
  actions: AppPackActions
  update?: AppPackUpdate
  loading?: boolean
  failed?: boolean
  busy?: boolean
  onBusyChange?: (busy: boolean) => void
}

function UpdateItem({ path, names }: { path: string; names?: ReadonlyMap<string, string> }) {
  const c = useAppPackCopy()
  const market = useMarketCopy()
  const routines = useRoutinesCopy()
  const { t } = useI18n()
  const routine = /^routine:([^:]+)(?::(name|delivery|prompt|schedule|add-paused))?$/.exec(path)
  const skill = /^skills\/([^/]+)(?:\/(.+))?$/.exec(path)
  let label
  if (routine) {
    const fields = new Map([
      ['name', routines.name],
      ['delivery', c.delivery],
      ['prompt', market.instructions],
      ['schedule', c.schedule],
      ['add-paused', market.paused]
    ])
    const name = names?.get(routine[1]) || catalogLabel(routine[1])
    label = [c.routine, name, fields.get(routine[2])].filter(Boolean).join(' · ')
  } else if (skill) {
    label = [c.skill, catalogLabel(skill[1]), skill[2] !== 'SKILL.md' && skill[2]].filter(Boolean).join(' · ')
  } else if (path === 'distribution.yaml') {
    label = c.agentInfo
  } else if (path === 'config.yaml') {
    label = t.settings.pluginPages.agentSettings
  } else if (path === 'SOUL.md') {
    label = market.instructions
  }
  if (!label) {
    return <bdi>{path}</bdi>
  }
  return (
    <details className="app-pack-details">
      <summary>
        <bdi>{label}</bdi>
        <ChevronDown aria-hidden className="size-3" />
      </summary>
      <code dir="ltr">{path}</code>
    </details>
  )
}

interface UpdateReviewProps {
  update: AppPackUpdate
  disabled: boolean
  apply: (choices: CatalogUpdateChoices) => void
}

function UpdateReview({ update, disabled, apply }: UpdateReviewProps) {
  const c = useAppPackCopy()
  const [open, setOpen] = useState(false)
  // Nothing is kept running or accepted until the user says so in this review.
  const [choices, setChoices] = useState<CatalogUpdateChoices>({ keepRunning: [], acceptSource: false })
  const { sourceChange, routines = [] } = update
  const canApply =
    update.canApply && Boolean(update.reviewId) && update.conflicts.every(path => update.preserved.includes(path))
  const changes = {
    ...update,
    preserved: update.preserved.filter(path => !update.conflicts.includes(path)),
    // The blocks below already name the routines they describe.
    activeRoutines: update.activeRoutines?.filter(id => !routines.some(row => row.id === id)).map(id => `routine:${id}`)
  }
  const { t } = useI18n()
  return (
    <div className="app-pack-review">
      <div className="app-pack-actions">
        <strong dir="ltr">
          {update.from} → {update.to}
        </strong>
        <Button aria-expanded={open} disabled={disabled} onClick={() => setOpen(!open)} size="sm" variant="outline">
          {open ? t.common.cancel : c.reviewUpdate}
        </Button>
      </div>
      {open && (
        <>
          {sourceChange && (
            <SourceChange change={sourceChange} choices={choices} disabled={disabled} onChange={setChoices} />
          )}
          {(['changes', 'preserved', 'conflicts', 'retired', 'removedDependencies', 'activeRoutines'] as const).map(
            kind =>
              Boolean(changes[kind]?.length) && (
                <div key={kind}>
                  <strong>{kind === 'conflicts' && canApply ? c.retainedConflicts : c[kind]}</strong>
                  <ul>
                    {changes[kind]?.map(path => (
                      <li key={path}>
                        <UpdateItem names={update.routineNames} path={path} />
                      </li>
                    ))}
                  </ul>
                </div>
              )
          )}
          <RoutineChanges choices={choices} disabled={disabled} onChange={setChoices} routines={routines} />
          {canApply ? (
            <Button
              disabled={disabled || Boolean(sourceChange && !choices.acceptSource)}
              onClick={() => apply(choices)}
              size="sm"
            >
              {update.conflicts.length ? c.keepAndApply : c.apply}
            </Button>
          ) : (
            !update.conflicts.length && <p role="alert">{c.blocked}</p>
          )}
        </>
      )}
    </div>
  )
}

const keyOf = (item: AppPackDependency) =>
  JSON.stringify([
    item.kind,
    item.name,
    item.ref,
    item.identifier,
    item.status,
    item.action,
    item.missingEnv,
    item.pluginKey,
    item.installedRef,
    item.pendingCapabilities,
    item.desktopStatus,
    item.scope,
    item.required,
    item.removedReason
  ])

const reminderId = (owner: AppPackOwner, item: AppPackDependency) =>
  `market-key:${JSON.stringify([owner.connectionId, owner.profile, item.name, item.ref])}`

/** Kept inside the existing sheet. Remounting retires reviews, drafts and work from the previous copy. */
export function AppPack(props: AppPackProps) {
  const { owner } = props
  return <Contents key={JSON.stringify([owner?.connectionId, owner?.profile, owner?.remote])} {...props} />
}

function canReviewPlugin(actions: AppPackActions, item: AppPackDependency) {
  return Boolean(
    actions.prepareInstall &&
    actions.verifyInstall &&
    item.identifier &&
    item.action === 'install' &&
    item.kind === 'plugin' &&
    item.ref &&
    COMMIT_SHA_RE.test(item.ref) &&
    (item.status === 'missing' || item.status === 'declined' || item.status === 'failed' || item.status === 'skipped')
  )
}

const credentialKey = (item: AppPackDependency) =>
  JSON.stringify([item.kind, item.name, item.ref, item.identifier, item.required])

const validEnvNames = (names?: readonly string[]) => [
  ...new Set(names?.filter(name => /^[A-Za-z_][A-Za-z0-9_]*$/.test(name) && !(name in Object.prototype)))
]

const canTurnOnMcp = (actions: AppPackActions, item: AppPackDependency) =>
  Boolean(actions.enableMcp && item.kind === 'mcp' && item.server?.enabled === false)

const canApprovePlugin = (actions: AppPackActions, item: AppPackDependency) =>
  Boolean(
    actions.approvePlugin &&
    item.kind === 'plugin' &&
    item.action === 'configure' &&
    item.canApproveCapabilities &&
    item.pendingCapabilities?.length
  )

function unsetEnvNames(dependencies: readonly AppPackDependency[]): Set<string> {
  const missing = new Set<string>()
  for (const item of dependencies) {
    if (item.kind === 'env' && item.status !== 'ready') {
      for (const name of item.missingEnv ?? []) {
        missing.add(name)
      }
    }
  }
  return missing
}

function serverMissingEnv(item: AppPackDependency, unsetEnv: ReadonlySet<string>): string[] {
  if (item.kind !== 'mcp' || item.server?.enabled !== false) {
    return []
  }
  return validEnvNames(mcpServerEnvNames(item.server).filter(name => unsetEnv.has(name)))
}

type RowPanel =
  | { kind: 'review'; key: string; review: AppPackReview }
  | { kind: 'consent'; key: string }
  | { kind: 'credentials'; id: string; names: readonly string[] }

const credentialKeysFor = (item: AppPackDependency) =>
  validEnvNames(item.missingEnv?.length ? item.missingEnv : item.kind === 'env' ? [item.name] : [])

const canSkipItem = (item: AppPackDependency, actionable: boolean) =>
  actionable && item.required === false && item.status !== 'skipped' && item.status !== 'declined'

function panelForItem(panel: RowPanel | undefined, key: string, id: string, item: AppPackDependency) {
  if (!panel) {
    return null
  }
  if (panel.kind === 'review' && panel.key === key) {
    return panel
  }
  if (panel.kind === 'consent' && panel.key === key && item.pendingCapabilities?.length) {
    return panel
  }
  if (panel.kind === 'credentials' && panel.id === id) {
    return panel
  }
  return null
}

interface RowButtonsProps {
  disabled: boolean
  retry: boolean
  canReview: boolean
  turnOn: boolean
  hasServerKeys: boolean
  configure: boolean
  skip: boolean
  onReview: () => void
  onTurnOn: () => void
  onSetKeys: () => void
  onConfigure: () => void
  onSkip: () => void
}

function RowButtons({
  disabled,
  retry,
  canReview,
  turnOn,
  hasServerKeys,
  configure,
  skip,
  onReview,
  onTurnOn,
  onSetKeys,
  onConfigure,
  onSkip
}: RowButtonsProps) {
  const c = useAppPackCopy()
  const market = useMarketCopy()
  return (
    <div className="app-pack-actions">
      {canReview && (
        <Button disabled={disabled} onClick={onReview} size="sm" variant="outline">
          {retry ? market.retry : c.review}
        </Button>
      )}
      {hasServerKeys && (
        <Button disabled={disabled} onClick={onSetKeys} size="sm" variant="outline">
          {c.setKey}
        </Button>
      )}
      {turnOn && (
        <Button disabled={disabled} onClick={onTurnOn} size="sm" variant="outline">
          {retry ? market.retry : c.turnOn}
        </Button>
      )}
      {configure && (
        <Button disabled={disabled} onClick={onConfigure} size="sm" variant={turnOn ? 'ghost' : 'outline'}>
          {retry && !turnOn ? market.retry : c.configure}
        </Button>
      )}
      {skip && (
        <Button disabled={disabled} onClick={onSkip} size="sm" variant="ghost">
          {c.skip}
        </Button>
      )}
    </div>
  )
}

function panelActive(
  panel: RowPanel | undefined,
  dependencies: readonly AppPackDependency[],
  unsetEnv: ReadonlySet<string>
) {
  if (!panel) {
    return false
  }
  if (panel.kind !== 'credentials') {
    return dependencies.some(item => keyOf(item) === panel.key)
  }
  return dependencies.some(
    item =>
      credentialKey(item) === panel.id &&
      item.status !== 'ready' &&
      (item.kind !== 'mcp' || serverMissingEnv(item, unsetEnv).length > 0)
  )
}

function Contents({
  owner,
  skills,
  dependencies: rows,
  update,
  actions,
  loading,
  failed: loadFailed,
  busy,
  onBusyChange
}: AppPackProps) {
  const records = useStore($pluginRecords)
  const dependencies = owner ? rows.map(item => withDesktopState(item, records)) : rows
  const c = useAppPackCopy()
  const market = useMarketCopy()
  const { t } = useI18n()
  const [panel, setPanel] = useState<RowPanel>()
  const [working, setWorking] = useState<string>()
  const [error, setError] = useState<{ message: string; key: string }>()
  // A timed-out write may still land. Until the next successful status check, do not
  // offer another install or apply against the stale preview (chat remains available).
  const [needsRefresh, setNeedsRefresh] = useState(false)
  const failed = loadFailed || needsRefresh
  const current = useRef(false)
  const reminders = useRef(new Map<string, NotificationInput>())
  const lock = useRef(false)
  const refreshedAfterSave = useRef(false)
  const valid = owner && isAppPackOwner(owner) ? owner : null
  const disabled = Boolean(working || busy || loading)
  const hasPlugins = dependencies.some(item => item.kind === 'plugin')
  const isReady = (item: AppPackDependency) =>
    item.status === 'ready' && (!item.desktopStatus || item.desktopStatus === 'ready')
  const ready = dependencies.filter(isReady).length
  const optionalOnly = dependencies.every(item => isReady(item) || item.required === false)
  const unsetEnv = unsetEnvNames(dependencies)
  const active = panelActive(panel, dependencies, unsetEnv)
  useLayoutEffect(() => {
    current.current = true
    const pending = reminders.current
    return () => {
      current.current = false
      pending.forEach(notify)
      pending.clear()
    }
  }, [])
  // The sheet owns setup while open. A verified Ready row also retires the
  // exact reminder left by a previous visit to this copy and plugin revision.
  useLayoutEffect(() => {
    const pending = reminders.current
    if (failed) {
      pending.forEach(notify)
      pending.clear()
      return
    }
    if (!valid || loading) {
      return
    }
    for (const item of rows) {
      if (item.kind !== 'plugin') {
        continue
      }
      const id = reminderId(valid, item)
      const notice = pending.get(id)
      if (item.status === 'ready') {
        pending.delete(id)
        if ($notifications.get().some(note => note.id === id)) {
          dismissNotification(id)
        }
      } else if (notice && (error?.key === keyOf(item) || (item.action !== 'install' && !item.missingEnv?.length))) {
        pending.delete(id)
        notify(notice)
      }
    }
  }, [valid, rows, failed, error, loading])
  useLayoutEffect(() => {
    if (!active || failed) {
      setPanel(undefined)
    }
  }, [active, failed])

  async function run(key: string, task: () => Result, message = c.failed) {
    if ((loading && key !== 'chat') || working || busy || lock.current || !current.current) {
      return
    }
    lock.current = true
    setWorking(key)
    setError(undefined)
    onBusyChange?.(true)
    try {
      await task()
    } catch {
      if (current.current) {
        setError({ key, message })
      }
    } finally {
      lock.current = false
      if (current.current) {
        setWorking(undefined)
      }
      onBusyChange?.(false)
    }
  }

  async function refresh(target: AppPackOwner) {
    try {
      await actions.refresh(target)
      if (current.current) {
        setNeedsRefresh(false)
      }
      return true
    } catch {
      if (current.current) {
        setNeedsRefresh(true)
        setError({ key: 'refresh', message: c.refreshError })
      }
      return false
    }
  }

  function controls(target: AppPackOwner, item: AppPackDependency) {
    const key = keyOf(item)
    const id = credentialKey(item)
    const keys = credentialKeysFor(item)
    const currentPanel = panelForItem(panel, key, id, item)
    const retry = error?.key === key
    const canReview = canReviewPlugin(actions, item)
    const turnOn = canTurnOnMcp(actions, item)
    const serverKeys = serverMissingEnv(item, unsetEnv)
    const configure = item.action === 'configure'
    const skip = canSkipItem(item, canReview || configure || turnOn)
    const openCredentials = (names: readonly string[]) => {
      refreshedAfterSave.current = false
      setPanel({ kind: 'credentials', id, names })
    }
    const enableServer = () =>
      void run(key, async () => {
        await actions.enableMcp?.(target, item)
        if (current.current) {
          await refresh(target)
        }
      })
    const reviewPlugin = () =>
      run(
        key,
        async () => {
          setPanel(undefined)
          await actions.prepareInstall?.(target, item)
          if (!current.current) {
            return
          }
          const next = await inspectAppPackPlugin(
            target,
            item.name,
            item.ref!,
            item.identifier!,
            item.title,
            item.catalogRef
          )
          if (current.current) {
            setPanel({ kind: 'review', key, review: next })
          }
        },
        c.reviewError
      )
    const install = (checked: AppPackReview) =>
      run(key, async () => {
        const result = await installAppPackPlugin(checked, {
          copy: t.settings.plugins.installModal,
          isCurrent: () => current.current,
          onMissingEnv: notice => {
            const id = reminderId(target, item)
            if (current.current) {
              reminders.current.set(id, { ...notice, id })
            } else {
              notify({ ...notice, id })
            }
          },
          configure: () => {
            void Promise.resolve()
              .then(() => actions.configure(target, item))
              .catch(() => {
                if (current.current) {
                  setError({ key, message: c.failed })
                }
              })
          }
        }).catch(() => ({ status: 'uncertain' as const }))
        setPanel(undefined)
        const outcome = result.status === 'done' || result.status === 'uncertain' ? result.status : 'failed'
        const restart = result.status === 'done' && result.restartRequired
        try {
          await actions.verifyInstall?.(target, item, restart ? 'restart_required' : outcome)
        } finally {
          await refresh(target)
          if (outcome === 'uncertain') {
            setNeedsRefresh(true)
          }
        }
        if (result.status !== 'done') {
          setError({
            key: outcome === 'uncertain' ? 'refresh' : key,
            message: outcome === 'uncertain' ? c.uncertain : result.status === 'stale' ? c.reviewError : c.failed
          })
        }
      })
    const setup = () => {
      if (canApprovePlugin(actions, item)) {
        setPanel({ kind: 'consent', key })
        return
      }
      if (keys.length) {
        openCredentials(keys)
        return
      }
      void run(key, async () => {
        await actions.configure(target, item)
        if (current.current) {
          await refresh(target)
        }
      })
    }
    if (currentPanel?.kind === 'consent') {
      return (
        <AppPackCapabilityReview
          busy={disabled}
          capabilities={item.pendingCapabilities!}
          descriptions={item.pendingCapabilityDescriptions}
          onApprove={() => {
            setPanel(undefined)
            void run(key, async () => {
              await actions.approvePlugin?.(target, item)
              if (current.current) {
                await refresh(target)
              }
            })
          }}
          onCancel={() => setPanel(undefined)}
          profile={target.profile}
        />
      )
    }
    if (currentPanel?.kind === 'review') {
      return (
        <AppPackPluginReview
          busy={disabled}
          onCancel={() => {
            setPanel(undefined)
            if (actions.verifyInstall) {
              void run(key, async () => {
                await actions.verifyInstall?.(target, item, 'declined')
                await refresh(target)
              })
            }
          }}
          onInstall={() => void install(currentPanel.review)}
          review={currentPanel.review}
        />
      )
    }
    if (currentPanel?.kind === 'credentials') {
      return (
        <AppPackCredentials
          busy={disabled}
          names={currentPanel.names}
          onDone={() => {
            const skipRefresh = refreshedAfterSave.current
            refreshedAfterSave.current = false
            setPanel(undefined)
            if (!skipRefresh) {
              void run('refresh', async () => {
                await refresh(target)
              })
            }
          }}
          onSaved={async () => {
            refreshedAfterSave.current = true
            if (!(await refresh(target))) {
              refreshedAfterSave.current = false
            }
          }}
          owner={target}
        />
      )
    }
    return (
      <RowButtons
        canReview={canReview}
        configure={configure}
        disabled={disabled}
        hasServerKeys={serverKeys.length > 0}
        onConfigure={setup}
        onReview={reviewPlugin}
        onSetKeys={() => openCredentials(serverKeys)}
        onSkip={() =>
          void run(key, async () => {
            await actions.skip(target, item)
            await refresh(target)
          })
        }
        onTurnOn={enableServer}
        retry={retry}
        skip={skip}
        turnOn={turnOn}
      />
    )
  }

  function renderActions() {
    if (!valid) {
      return null
    }
    return (
      <div className="app-pack-actions">
        {failed || (error && !dependencies.some(item => keyOf(item) === error.key)) ? (
          <p role="alert">{error?.message ?? c.refreshError}</p>
        ) : null}
        {(loading || (working && !dependencies.some(item => keyOf(item) === working))) && (
          <span role="status">{t.common.loading}</span>
        )}
        <Button
          disabled={disabled}
          onClick={() =>
            void run('refresh', async () => {
              await refresh(valid)
            })
          }
          size="sm"
          variant="ghost"
        >
          {failed || error?.key === 'refresh' ? market.retry : t.common.refresh}
        </Button>
        {actions.startChat && (
          <Button
            disabled={Boolean(working || busy)}
            onClick={() => void run('chat', () => actions.startChat?.(valid), market.fail)}
            size="sm"
          >
            <MessageSquareText aria-hidden />
            {market.chat}
          </Button>
        )}
      </div>
    )
  }

  function renderNotes(item: AppPackDependency) {
    const serverKeys = valid && !failed ? serverMissingEnv(item, unsetEnv) : []
    return (
      <>
        {item.status === 'recalled' && item.removedReason && (
          <p className="text-destructive" role="alert">
            {item.removedReason}
          </p>
        )}
        {!owner && item.server?.enabled === false && <p>{market.offUntil}</p>}
        {serverKeys.length > 0 && <p>{c.setKeysFirst(serverKeys.join(', '))}</p>}
        {item.server && <McpDisclosure server={item.server} />}
        {item.knownIssues?.map(issue => (
          <p key={issue}>{issue}</p>
        ))}
        {item.description &&
          (item.kind === 'plugin' && item.description.length > 160 ? (
            <details className="app-pack-details">
              <summary>
                {c.pluginDetails}
                <span className="sr-only"> · {item.title || item.name}</span>
                <ChevronDown aria-hidden className="size-3" />
              </summary>
              <p>{item.description}</p>
            </details>
          ) : (
            <p>{item.description}</p>
          ))}
      </>
    )
  }

  function renderState(item: AppPackDependency) {
    const key = keyOf(item)
    if (!valid || failed) {
      return null
    }
    // "Not checked" says nothing about a server whose switch is known.
    const on = item.status === 'unknown' ? item.server?.enabled : undefined
    return (
      <div className="app-pack-state">
        <span className={item.status === 'recalled' ? 'font-medium text-destructive' : undefined}>
          {item.desktopStatus && `${t.settings.plugins.installModal.agentLabel} · `}
          {typeof on === 'boolean' ? (on ? t.common.on : t.common.off) : c[item.status ?? 'unknown']}
        </span>
        {item.desktopStatus && (
          <span>
            {c.desktop} · {c[item.desktopStatus]}
          </span>
        )}
        {working === key && <span role="status">{t.common.loading}</span>}
        {item.status !== 'ready' && controls(valid, item)}
      </div>
    )
  }

  function renderDependencies() {
    if (!dependencies.length) {
      return null
    }
    return (
      <div>
        <div className="app-pack-actions">
          <h3>{dependencies.every(item => item.kind === 'plugin') ? c.plugins : market.apps}</h3>
          {valid && !failed && !loading && <span role="status">{c.progress(ready, dependencies.length)}</span>}
        </div>
        {!owner && hasPlugins && <p>{c.preview}</p>}
        {valid && !failed && !loading && optionalOnly && ready < dependencies.length && <p>{c.fallback}</p>}
        <ul>
          {dependencies.map(item => {
            const key = keyOf(item)
            const names = item.requiresEnv?.length ? item.requiresEnv : item.missingEnv
            return (
              <li className="app-pack-row" key={credentialKey(item)}>
                <div className="app-pack-actions">
                  <strong>{item.title || item.name}</strong>
                  <span>
                    {market[item.kind]} · {item.required === false ? market.optional : market.required}
                  </span>
                  {item.scope && <span>{c[item.scope]}</span>}
                </div>
                {!owner && (item.status === 'blocked' || item.status === 'recalled') && (
                  <span className={item.status === 'recalled' ? 'font-medium text-destructive' : undefined}>
                    {c[item.status]}
                  </span>
                )}
                {names && names.length > 0 && (
                  <div>
                    {t.catalog.requires} <code dir="ltr">{names.join(', ')}</code>
                  </div>
                )}
                {item.cost ? (
                  <strong>{item.cost}</strong>
                ) : (
                  item.kind === 'plugin' && item.status !== 'recalled' && <span>{c.charges}</span>
                )}
                {item.pendingCapabilities && item.pendingCapabilities.length > 0 && (
                  <code>{item.pendingCapabilities.join(', ')}</code>
                )}
                {renderState(item)}
                {!failed && error?.key === key && <p role="alert">{error.message}</p>}
                {renderNotes(item)}
              </li>
            )
          })}
        </ul>
      </div>
    )
  }

  function renderOverview() {
    return (
      <>
        {skills.length > 0 && (
          <div>
            <h3>{c.skills}</h3>
            <ul className="market-tools">
              {skills.map(skill => (
                <li className="market-pill" key={skill.name} title={skill.description}>
                  {skill.title || skill.name}
                </li>
              ))}
            </ul>
          </div>
        )}
        {owner && !valid && <p role="alert">{c.ownerError}</p>}
        {!owner && loading && <p role="status">{t.common.loading}</p>}
        {!owner && failed && <p role="alert">{c.refreshError}</p>}
      </>
    )
  }

  if (!skills.length && !dependencies.length && !update && !loading && !failed) {
    return null
  }
  return (
    <section className="app-pack">
      {renderOverview()}
      {renderDependencies()}
      {valid && update && actions.applyUpdate && !failed && (
        <UpdateReview
          apply={choices =>
            void run(
              'update',
              async () => {
                try {
                  await actions.applyUpdate?.(valid, update, choices)
                } finally {
                  // Even a failed commit can invalidate a preview. Never replay the write.
                  await refresh(valid)
                }
              },
              c.updateError
            )
          }
          disabled={disabled}
          key={update.reviewId}
          update={update}
        />
      )}
      {renderActions()}
    </section>
  )
}
