import './app-pack.css'

import { useStore } from '@nanostores/react'
import { type ReactNode, useId, useLayoutEffect, useRef, useState } from 'react'

import type { CatalogAttempt, CatalogRoutineChange, CatalogUpdateChoices } from '@/api/profiles'
import { Button } from '@/components/ui/button'
import { $pluginRecords } from '@/contrib/plugins-store'
import { useI18n } from '@/i18n'
import { ChevronDown } from '@/lib/icons'
import { COMMIT_SHA_RE } from '@/store/agent-plugins'
import { $notifications, dismissNotification, type NotificationInput, notify } from '@/store/notifications'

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
import { useMarketCopy } from './market-copy'
import { McpDisclosure, mcpServerEnvNames } from './mcp-disclosure'
import { itemTitle, pluginLogo } from './plugin-identity'
import { SetupCard, StatusChip } from './setup-card'

export type { AppPackDependency, AppPackPluginReport } from './app-pack-dependencies'
export { appPackConfigureHref, appPackPlugin } from './app-pack-dependencies'
export type { AppPackOwner } from './app-pack-install'

export interface AppPackUpdate {
  from: string
  to: string
  reviewId: string
  changes: readonly string[]
  /** Keys this release newly requires. Older gateways name them only in `changes`. */
  requiredEnv?: readonly string[]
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
}

export interface AppPackProps {
  dependencies: readonly AppPackDependency[]
  /** null is review-only, before Add. */
  owner: AppPackOwner | null
  actions: AppPackActions
  update?: AppPackUpdate
  loading?: boolean
  failed?: boolean
  /** What to say when it failed. */
  failure?: string
  busy?: boolean
  onBusyChange?: (busy: boolean) => void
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

// Queued from the row before the install and retired by a later one, whose ref may have moved.
const reminderId = (owner: AppPackOwner, item: AppPackDependency) =>
  `market-key:${JSON.stringify([owner.connectionId, owner.profile, item.name])}`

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
  | { kind: 'credentials'; id: string; names: readonly string[]; replace?: boolean }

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

/** Setup the machine reports as missing. A state it cannot tell, or one only it can change, is not. */
const UNSET = new Set<AppPackDependency['status']>([
  'missing',
  'needsCredentials',
  'needsConsent',
  'disabled',
  'declined',
  'failed'
])
const isUnset = (item: AppPackDependency) => UNSET.has(item.status) || item.server?.enabled === false

interface RowButtonsProps {
  /** A required item that is not set up asks for the primary button. */
  primary: boolean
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
  primary,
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
  // A row can offer several. The first one leads.
  const first = [canReview, hasServerKeys, turnOn, configure].indexOf(true)
  const variant = (index: number) => (primary && index === first ? 'default' : 'secondary')
  return (
    <div className="app-pack-actions">
      {canReview && (
        <Button disabled={disabled} onClick={onReview} variant={variant(0)}>
          {retry ? market.retry : c.review}
        </Button>
      )}
      {hasServerKeys && (
        <Button disabled={disabled} onClick={onSetKeys} variant={variant(1)}>
          {c.setKey}
        </Button>
      )}
      {turnOn && (
        <Button disabled={disabled} onClick={onTurnOn} variant={variant(2)}>
          {retry ? market.retry : c.turnOn}
        </Button>
      )}
      {configure && (
        <Button disabled={disabled} onClick={onConfigure} variant={variant(3)}>
          {retry && !turnOn ? market.retry : c.configure}
        </Button>
      )}
      {skip && (
        <Button disabled={disabled} onClick={onSkip} variant="ghost">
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
      (panel.replace || item.status !== 'ready') &&
      (item.kind !== 'mcp' || serverMissingEnv(item, unsetEnv).length > 0)
  )
}

/** What a server does, and its form, behind one button. Kept mounted, so a half-typed key stays. */
function SetupDetails({ primary, children }: { primary: boolean; children: ReactNode }) {
  const c = useAppPackCopy()
  const [open, setOpen] = useState(false)
  const id = useId()
  return (
    <>
      <div className="app-pack-actions">
        <Button
          aria-controls={id}
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          variant={primary && !open ? 'default' : 'secondary'}
        >
          {open ? c.hideDetails : c.showDetails}
        </Button>
      </div>
      <div className="app-pack-fold" hidden={!open} id={id}>
        {children}
      </div>
    </>
  )
}

/** A key without a title of its own goes by its variable. */
function ItemName({ item }: { item: AppPackDependency }) {
  const title = itemTitle(item)
  return item.kind === 'env' && title === item.name ? <code dir="ltr">{title}</code> : title
}

/** What an item needs, costs and may do. */
function Facts({ item }: { item: AppPackDependency }) {
  const c = useAppPackCopy()
  const { t } = useI18n()
  const names = item.requiresEnv?.length ? item.requiresEnv : item.kind === 'env' ? [] : item.missingEnv
  return (
    <>
      {item.scope && <p>{c[item.scope]}</p>}
      {names && names.length > 0 && (
        <p>
          {t.catalog.requires} <code dir="ltr">{names.join(', ')}</code>
        </p>
      )}
      {item.cost ? <p>{item.cost}</p> : item.kind === 'plugin' && item.status !== 'recalled' && <p>{c.charges}</p>}
      {item.pendingCapabilities && item.pendingCapabilities.length > 0 && (
        <code>{item.pendingCapabilities.join(', ')}</code>
      )}
    </>
  )
}

function PluginDetails({ item }: { item: AppPackDependency }) {
  const c = useAppPackCopy()
  return (
    <details className="app-pack-details">
      <summary>
        {c.pluginDetails}
        <span className="sr-only"> · {itemTitle(item)}</span>
        <ChevronDown aria-hidden className="size-3" />
      </summary>
      <p>{item.description}</p>
    </details>
  )
}

interface PackState {
  /** The copy this belongs to. What another copy left open or failed is not shown on this one. */
  copy: string
  panel?: RowPanel
  working?: string
  /** The item being worked on. Its status, and so its key, can change meanwhile. */
  workingOn?: string
  error?: { message: string; key: string }
  /** A timed-out write may still land. Until the next successful status check, do not
   *  offer another install or apply against the stale preview (chat remains available). */
  needsRefresh?: boolean
}

/** The setup of one installed copy, as pieces the sheet places in its cards and footer. They share one
 *  open review, one running action and one status check. */
export function useAppPack({
  owner,
  dependencies: rows,
  update,
  actions,
  loading,
  failed: loadFailed,
  failure: loadFailure,
  busy,
  onBusyChange
}: AppPackProps) {
  const records = useStore($pluginRecords)
  const dependencies = owner ? rows.map(item => withDesktopState(item, records)) : rows
  const c = useAppPackCopy()
  const market = useMarketCopy()
  const { t } = useI18n()
  const copy = JSON.stringify([owner?.connectionId, owner?.profile, owner?.remote])
  const [saved, setSaved] = useState<PackState>({ copy })
  const { panel, working, workingOn, error, needsRefresh }: PackState = saved.copy === copy ? saved : { copy }
  const failed = Boolean(loadFailed || needsRefresh)
  const shown = useRef<string>(undefined)
  const reminders = useRef(new Map<string, NotificationInput>())
  const lock = useRef<string>(undefined)
  const refreshedAfterSave = useRef(false)
  const valid = owner && isAppPackOwner(owner) ? owner : null
  const disabled = Boolean(working || busy || loading)
  const isReady = (item: AppPackDependency) =>
    item.status === 'ready' && (!item.desktopStatus || item.desktopStatus === 'ready')
  /** A server that is on is all this app can see of it. */
  const isDone = ({ status = 'unknown', ...item }: AppPackDependency) =>
    isReady({ ...item, status }) || (status === 'unknown' && item.server?.enabled === true)
  /** An item the machine does not report has no status at all. */
  const isChecked = ({ status = 'unknown', server }: AppPackDependency) =>
    status !== 'unknown' || typeof server?.enabled === 'boolean'
  const optionalOnly = dependencies.every(item => isDone(item) || item.required === false)
  const unsetEnv = unsetEnvNames(dependencies)
  const active = panelActive(panel, dependencies, unsetEnv)
  /** False once the sheet closed or moved to another copy: late results then change nothing here. */
  const isCurrent = () => shown.current === copy
  function patch(next: Partial<PackState>) {
    if (isCurrent()) {
      setSaved(old => ({ ...(old.copy === copy ? old : {}), ...next, copy }))
    }
  }
  const setPanel = (next?: RowPanel) => patch({ panel: next })
  const setError = (next?: PackState['error']) => patch({ error: next })
  const setNeedsRefresh = (next: boolean) => patch({ needsRefresh: next })
  useLayoutEffect(() => {
    shown.current = copy
    const pending = reminders.current
    return () => {
      shown.current = undefined
      pending.forEach(notify)
      pending.clear()
    }
  }, [copy])
  // The sheet owns setup while open. A verified Ready row also retires the
  // exact reminder left by a previous visit to this copy and plugin.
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
  if (panel && (!active || failed)) {
    setSaved(old => ({ ...old, panel: undefined }))
  }

  async function run(on: string | AppPackDependency, task: () => Result, message = c.failed) {
    const key = typeof on === 'string' ? on : keyOf(on)
    if (loading || working || busy || lock.current === copy || !isCurrent()) {
      return
    }
    lock.current = copy
    patch({ working: key, workingOn: typeof on === 'string' ? undefined : credentialKey(on), error: undefined })
    onBusyChange?.(true)
    try {
      await task()
    } catch {
      setError({ key, message })
    } finally {
      if (lock.current === copy) {
        lock.current = undefined
      }
      patch({ working: undefined, workingOn: undefined })
      onBusyChange?.(false)
    }
  }

  async function refresh(target: AppPackOwner) {
    try {
      await actions.refresh(target)
      setNeedsRefresh(false)
      return true
    } catch {
      patch({ needsRefresh: true, error: { key: 'refresh', message: c.refreshError } })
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
      void run(item, async () => {
        await actions.enableMcp?.(target, item)
        if (isCurrent()) {
          await refresh(target)
        }
      })
    const reviewPlugin = () =>
      run(
        item,
        async () => {
          setPanel(undefined)
          await actions.prepareInstall?.(target, item)
          if (!isCurrent()) {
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
          setPanel({ kind: 'review', key, review: next })
        },
        c.reviewError
      )
    const install = (checked: AppPackReview) =>
      run(item, async () => {
        const result = await installAppPackPlugin(checked, {
          copy: t.settings.plugins.installModal,
          isCurrent,
          onMissingEnv: notice => {
            const id = reminderId(target, item)
            if (isCurrent()) {
              reminders.current.set(id, { ...notice, id })
            } else {
              notify({ ...notice, id })
            }
          },
          configure: () => {
            void Promise.resolve()
              .then(() => actions.configure(target, item))
              .catch(() => {
                setError({ key, message: c.failed })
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
      void run(item, async () => {
        await actions.configure(target, item)
        if (isCurrent()) {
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
            void run(item, async () => {
              await actions.approvePlugin?.(target, item)
              if (isCurrent()) {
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
              void run(item, async () => {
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
    if (currentPanel?.kind === 'credentials' && currentPanel.replace) {
      return (
        <AppPackCredentials
          busy={disabled}
          names={currentPanel.names}
          onDone={() => setPanel(undefined)}
          onSaved={async () => {
            setPanel(undefined)
            await refresh(target)
          }}
          owner={target}
          replace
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
          void run(item, async () => {
            await actions.skip(target, item)
            await refresh(target)
          })
        }
        onTurnOn={enableServer}
        primary={item.required && isUnset(item)}
        retry={retry}
        skip={skip}
        turnOn={turnOn}
      />
    )
  }

  /** What the whole check says, with its retry. Not tied to a row. */
  function renderStatus() {
    if (owner && !valid) {
      return <p role="alert">{c.ownerError}</p>
    }
    if (!valid) {
      return null
    }
    return (
      <div className="app-pack-actions">
        {failed || (error && !dependencies.some(item => keyOf(item) === error.key)) ? (
          <p role="alert">{(loadFailed && loadFailure) || (error?.message ?? c.refreshError)}</p>
        ) : null}
        {!failed && !loading && optionalOnly && !dependencies.every(isDone) && <p>{c.fallback}</p>}
        {(loading || (working && !workingOn)) && <span role="status">{t.common.loading}</span>}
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
        {serverKeys.length > 0 && <p>{c.setKeysFirst(serverKeys.join(', '))}</p>}
        {item.knownIssues?.map(issue => (
          <p key={issue}>{issue}</p>
        ))}
      </>
    )
  }

  function renderStateChip(item: AppPackDependency) {
    if (!valid || failed) {
      return null
    }
    const { status = 'unknown' } = item
    const word =
      status === 'ready' ? c.complete : status === 'needsCredentials' && item.kind === 'env' ? c.missing : c[status]
    // "Not checked" says nothing about a server whose switch is known.
    const on = item.status === 'unknown' ? item.server?.enabled : undefined
    // What an earlier try ended in says nothing about this one.
    if (workingOn === credentialKey(item)) {
      return (
        <span className="market-setup-status" role="status">
          {t.common.loading}
        </span>
      )
    }
    const label = typeof on === 'boolean' ? (on ? t.common.on : c.notConnected) : word
    return (
      <span className="market-setup-status">
        <StatusChip tone={item.status === 'ready' ? 'success' : item.status === 'recalled' ? 'destructive' : 'muted'}>
          {item.desktopStatus && `${t.settings.plugins.installModal.agentLabel} · `}
          {label}
        </StatusChip>
        {item.desktopStatus && (
          <StatusChip>
            {c.desktop} · {c[item.desktopStatus]}
          </StatusChip>
        )}
      </span>
    )
  }

  /** A key is replaced here. A plugin has settings of its own. */
  function edit(target: AppPackOwner, item: AppPackDependency) {
    if (item.kind === 'env') {
      setPanel({ kind: 'credentials', id: credentialKey(item), names: [item.name], replace: true })
      return
    }
    void run(item, () => actions.configure(target, item))
  }

  function renderEdit(item: AppPackDependency) {
    if (!valid || failed || item.status !== 'ready' || (item.kind !== 'env' && item.kind !== 'plugin')) {
      return null
    }
    return (
      <div className="app-pack-actions">
        <Button
          aria-label={`${t.skills.edit}: ${itemTitle(item)}`}
          disabled={disabled}
          onClick={() => edit(valid, item)}
          variant="secondary"
        >
          {t.skills.edit}
        </Button>
      </div>
    )
  }

  /** One item's setup on this copy. */
  function card(item: AppPackDependency) {
    const key = keyOf(item)
    // It can fill a screen, so it comes last and closed.
    const long = item.kind === 'plugin' && (item.description?.length ?? 0) > 160
    const replacing = panel?.kind === 'credentials' && panel.replace && panel.id === credentialKey(item)
    const actionable = valid && !failed && (item.status !== 'ready' || replacing) && controls(valid, item)
    return (
      <SetupCard
        end={renderStateChip(item)}
        key={credentialKey(item)}
        logo={item.kind === 'plugin' ? pluginLogo(item.name) : undefined}
        title={<ItemName item={item} />}
        type={item.kind}
      >
        {!long && item.description && <p>{item.description}</p>}
        <Facts item={item} />
        {renderNotes(item)}
        {!failed && error?.key === key && <p role="alert">{error.message}</p>}
        {item.server ? (
          <SetupDetails primary={item.required && isUnset(item)}>
            <McpDisclosure server={item.server} />
            {actionable}
          </SetupDetails>
        ) : (
          actionable
        )}
        {!replacing && renderEdit(item)}
        {long && <PluginDetails item={item} />}
      </SetupCard>
    )
  }

  /** What the last write to this copy, or the last check of it, ended in. */
  const failure = error && !dependencies.some(item => keyOf(item) === error.key) ? error.message : undefined

  return {
    items: dependencies,
    card,
    isUnset: (item: AppPackDependency) => Boolean(valid) && !failed && !loading && !isReady(item) && isUnset(item),
    failed,
    failure,
    status: renderStatus(),
    /** "1 of 2 set up", once the copy has answered. What nobody can check is not counted. */
    progress(items: readonly AppPackDependency[]) {
      const checked = items.filter(isChecked)
      return valid && !failed && !loading && checked.length
        ? c.progress(checked.filter(isDone).length, checked.length)
        : undefined
    },
    update:
      valid && update && actions.applyUpdate && !failed
        ? {
            update,
            disabled,
            apply: (choices: CatalogUpdateChoices) =>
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
        : undefined
  }
}
