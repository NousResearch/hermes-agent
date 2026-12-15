import { type FormEvent, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ConnectorLogo } from '@/components/ui/connector-logo'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  dropdownMenuRow,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Input } from '@/components/ui/input'
import { SheetCloseButton, SheetTitle } from '@/components/ui/sheet'
import { Switch } from '@/components/ui/switch'
import { Tip } from '@/components/ui/tooltip'
import type { McpToolAnnotations, ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { connectorIconUrl } from '@/lib/connector-tools'
import type { McpServerEntry } from '@/lib/mcp-servers'
import {
  isToolEnabled,
  type McpToolsFilter,
  readToolsFilter,
  setDisabledTools,
  type ToolsFilterMode
} from '@/lib/mcp-tool-filter'
import { formatDate } from '@/lib/time'
import { cn } from '@/lib/utils'
import { readableError } from '@/store/notifications'

import { StatusLabel } from '../../../redesign/status-label'
import { canReauthenticate, okProbe, type Probe } from '../../mcp/mcp-status'
import type { McpServersController } from '../../mcp/use-mcp-servers'
import { type AccountOperation, retryable, syncAccountOperation } from '../data/account-operations'
import { aliasProblem, type AliasProblem } from '../data/alias'
import {
  accountName,
  type ConnectorPolicyView,
  connectorToolRows,
  memberRevision
} from '../data/join'
import { useConnectorToolsSave, type WriteOutcome } from '../data/mutations'
import type { ConnectorToolsView } from '../data/queries'
import { localServerName, localWord } from '../derive'
import { facetSummary, toolDisplayName, toolRows } from '../derive-tools'
import type {
  AccountRow,
  ConnectorCardModel,
  ConnectorWayHosted,
  ConnectorWayLocal,
  ToolInput,
  ToolRowModel,
  ToolsEditorStatus
} from '../types'
import type { SaveResult } from '../use-tools-editor'

import type { DisconnectNotice } from './connection-sheet-removal'
import { useConnectionsCopy } from './connections-copy'
import { isKnownFacet, type ToolFacet } from './filter-logic'
import { cardCtaKind, taxonomyAppForCard } from './taxonomy'

const NO_DISABLED_TOOLS: readonly string[] = []

export const CARD = 'conn-card'

export const CARD_TITLE = 'conn-sheet-section-title text-[length:var(--portal-type-section-size)] font-medium text-(--portal-text-primary)'
export const CARD_BODY = 'mt-1 text-[length:var(--portal-type-ui-size)] text-(--portal-text-tertiary)'
export const PRIMARY_BUTTON =
  'conn-primary w-full bg-(--portal-surface-brand) text-(--portal-text-on-brand) hover:bg-(--portal-surface-brand-hover)'

export interface SheetBannerState {
  kind: 'error' | 'success'
  /**
   * Names one account: the text is drawn from the label that account's id shows when the banner renders,
   * so a number another account took meanwhile never points at the wrong account.
   */
  account?: { base: string; captured: string; id: string; text: (label: string) => string }
  retry?: () => void
  text: string
}

export interface LocalToolsModel {
  discovered: readonly string[]
  onSave: (disabled: string[]) => Promise<SaveResult>
  /** A tool or new-tools write is queued or in flight (both go through one serial writer). */
  pending: boolean
  /** The saved filter is an allowlist (`include`): a tool the server adds later stays off until turned on. */
  reviewNewTools: boolean
  rows: readonly ToolRowModel[]
  savedDisabled: readonly string[]
  /** Rewrites the same on/off set as an allowlist (`true`) or a denylist (`false`). */
  setReviewNewTools: (review: boolean, disabled: string[]) => Promise<SaveResult>
  status: ToolsEditorStatus | null
}

export function facetFromMcpAnnotations(annotations?: McpToolAnnotations): ToolFacet | 'unclassified' {
  if (annotations?.destructiveHint === true) {
    return 'destructive'
  }

  if (annotations?.readOnlyHint === true) {
    return 'read'
  }

  if (annotations?.readOnlyHint === false) {
    return 'write'
  }

  return 'unclassified'
}

export function canReauthenticateLocal(
  server: McpServerEntry | undefined,
  local: ConnectorWayLocal | null
): boolean {
  if (canReauthenticate(server)) {
    return true
  }

  return local?.canAuthenticate === true || local?.authType === 'oauth'
}

function localToolsStatus(card: ConnectorCardModel, probe: Probe | undefined): ToolsEditorStatus | null {
  const local = card.ways.local

  if (local?.serverEnabled === false) {
    return 'off'
  }

  if (local?.reason?.key === 'serverNeedsAuth') {
    return 'needsAuth'
  }

  if (probe === undefined || probe === 'probing') {
    return 'loading'
  }

  return probe.ok ? null : 'unavailable'
}

/** Reads a local MCP server's discovered tools and edits its per-tool disable list. */
export function useLocalTools(
  controller: McpServersController,
  card: ConnectorCardModel,
  enabled: boolean
): LocalToolsModel {
  const name = localServerName(card)
  const probe = controller.probes[name]
  const entry = controller.servers[name]
  const pluginToolsFilter = card.ways.local?.toolsFilter
  const effectiveEntry = useMemo(
    () => entry ?? (pluginToolsFilter ? { tools: pluginToolsFilter } : undefined),
    [entry, pluginToolsFilter]
  )

  useEffect(() => {
    if (enabled && probe === undefined) {
      void controller.runProbe(name)
    }
  }, [controller, enabled, name, probe])

  const discovered = useMemo(() => okProbe(probe)?.tools.map(tool => tool.name) ?? [], [probe])
  const inputs = useMemo<ToolInput[]>(
    () =>
      (okProbe(probe)?.tools ?? []).map(tool => ({
        categories: [],
        deprecated: false,
        description: tool.description ?? '',
        facet: facetFromMcpAnnotations(tool.annotations),
        hints: [],
        name: toolDisplayName(tool.name),
        slug: tool.name
      })),
    [probe]
  )
  const managedExclude = card.ways.local?.managedExclude
  const savedDisabled = useMemo(
    () => discovered.filter(tool => effectiveEntry !== undefined && !isToolEnabled(effectiveEntry, tool)),
    [discovered, effectiveEntry]
  )
  const rows = useMemo(
    () => toolRows(inputs, new Set(savedDisabled), new Set(managedExclude)),
    [inputs, managedExclude, savedDisabled]
  )
  // Tool saves and the new-tools switch each replace the whole filter, so they share ONE serial writer:
  // every write waits for the previous one and starts from the filter that write left (not the render
  // it was clicked in, whose props lag a save that just landed). Otherwise the later landing write
  // drops the other's change (#170336 review).
  const savedFilter = useMemo(() => compactFilter(readToolsFilter(effectiveEntry)), [effectiveEntry])
  const savedKey = `${name}\u0000${JSON.stringify(savedFilter ?? null)}`
  // The filter the last write left, until the saved filter read from props moves past it.
  const [written, setWritten] = useState<{ filter: McpToolsFilter | undefined; sinceKey: string } | null>(null)
  const current = written?.sinceKey === savedKey ? written.filter : savedFilter
  // Each queued write resolves with the filter it left, so the next one starts from it.
  const queue = useRef<Promise<{ filter: McpToolsFilter | undefined } | null>>(Promise.resolve(null))
  const inflight = useRef(0)
  const [pending, setPending] = useState(false)

  const write = useCallback(
    (disabled: string[], mode?: ToolsFilterMode): Promise<SaveResult> => {
      const sinceKey = savedKey
      let result: SaveResult = 'failed'

      const run = async (previous: { filter: McpToolsFilter | undefined } | null) => {
        const from = previous ? previous.filter : current

        if (!(await controller.setServerTools(name, disabled, discovered, from, mode))) {
          return previous
        }

        const filter = compactFilter(
          readToolsFilter(setDisabledTools(from ? { tools: from } : {}, disabled, discovered, mode))
        )

        result = 'saved'
        setWritten({ filter, sinceKey })

        return { filter }
      }

      inflight.current += 1
      setPending(true)

      const job = queue.current.then(run).catch(() => null)

      queue.current = job

      return job.then(() => {
        inflight.current -= 1

        if (inflight.current === 0) {
          queue.current = Promise.resolve(null)
          setPending(false)
        }

        return result
      })
    },
    [controller, current, discovered, name, savedKey]
  )

  const reviewNewTools = current?.include !== undefined
  const onSave = useCallback((disabled: string[]) => write(disabled), [write])
  const setReviewNewTools = useCallback(
    (review: boolean, disabled: string[]) => write(disabled, review ? 'include' : 'exclude'),
    [write]
  )

  return {
    discovered,
    onSave,
    pending,
    reviewNewTools,
    rows,
    savedDisabled,
    setReviewNewTools,
    status: localToolsStatus(card, probe)
  }
}

const compactFilter = (filter: McpToolsFilter): McpToolsFilter | undefined =>
  filter.include === undefined && filter.exclude === undefined
    ? undefined
    : {
        ...(filter.exclude !== undefined ? { exclude: filter.exclude } : {}),
        ...(filter.include !== undefined ? { include: filter.include } : {})
      }

export function SheetBanner({
  banner,
  busy = false,
  onDismiss
}: {
  banner: SheetBannerState
  busy?: boolean
  onDismiss?: () => void
}) {
  const copy = useConnectionsCopy()
  const error = banner.kind === 'error'

  return (
    <div
      className={cn(
        'conn-banner flex items-start gap-2 rounded-[var(--portal-radius-card)] px-3 py-2.5 text-[length:var(--portal-type-ui-size)]',
        error ? 'conn-banner-error' : 'conn-banner-success',
        error
          ? 'bg-(--portal-surface-danger) text-(--portal-text-danger)'
          : 'bg-[color-mix(in_srgb,var(--portal-status-online)_12%,transparent)] text-(--portal-status-online)'
      )}
      role={error ? 'alert' : 'status'}
    >
      <Codicon
        className={cn('mt-0.5 shrink-0', error ? 'text-(--portal-text-danger)' : 'text-(--portal-status-online)')}
        name={error ? 'warning' : 'check'}
        size="0.875rem"
      />
      <p className="min-w-0 flex-1">
        {banner.text}
        {error && banner.retry ? (
          <button className="conn-retry ms-1" disabled={busy} onClick={banner.retry} type="button">
            {copy.errors.tryAgain}
          </button>
        ) : null}
      </p>
      {onDismiss ? (
        <Button
          aria-label={copy.sheet.close}
          className="size-6 shrink-0 text-current"
          onClick={onDismiss}
          size="icon-xs"
          variant="ghost"
        >
          <Codicon name="close" size="0.875rem" />
        </Button>
      ) : null}
    </div>
  )
}

export interface SheetHeaderProps {
  card: ConnectorCardModel
  connected: boolean
  menu?: ReactNode
  onClose: () => void
}

export function SheetHeader({ card, connected, menu, onClose }: SheetHeaderProps) {
  const copy = useConnectionsCopy()

  return (
    <header className="conn-sheet-header shrink-0 px-6 pt-4 pb-5">
      <div className="flex items-center justify-between">
        <SheetCloseButton
          aria-label={copy.sheet.close}
          className="conn-sheet-close size-[1.875rem]"
          onClick={onClose}
        />
        {menu}
      </div>

      <div className="mt-2 flex items-center gap-4" data-sheet-reveal="line">
        <span className="conn-sheet-logo">
          <ConnectorLogo
            className="conn-logo-mark"
            connector={{
              iconUrl: card.residency === 'local' ? undefined : connectorIconUrl(card.slug),
              name: card.slug,
              title: card.name
            }}
          />
        </span>
        <div className="conn-sheet-heading">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <SheetTitle asChild>
              <h2
                className="conn-sheet-title [font-family:var(--portal-font-display)] leading-none [font-weight:var(--portal-weight-display)] tracking-[var(--portal-tracking-display)] text-(--portal-text-primary)"
                title={card.name}
              >
                {card.name}
              </h2>
            </SheetTitle>
            {connected ? <StatusLabel tone="ok">{copy.sheet.connected}</StatusLabel> : null}
          </div>
          {card.description ? <p className="conn-sheet-subtitle">{card.description}</p> : null}
        </div>
      </div>
    </header>
  )
}

export interface HeaderMenuProps {
  canReconnect?: boolean
  disabled: boolean
  kind: 'hosted' | 'local'
  onDisconnect: () => void
  onOpenPlugins?: () => void
  onReconnect: () => void
  /** Absent for an app with no tools (a model provider). */
  onRefreshTools?: () => void
  onRemoveLocal?: () => void
}

export function HeaderMenu({
  canReconnect,
  disabled,
  kind,
  onDisconnect,
  onOpenPlugins,
  onReconnect,
  onRefreshTools,
  onRemoveLocal
}: HeaderMenuProps) {
  const copy = useConnectionsCopy()
  const { t } = useI18n()
  const hosted = kind === 'hosted'
  const showReconnect = hosted || canReconnect === true

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button aria-label={copy.card.menu} className="conn-sheet-menu" size="icon-xs" variant="ghost">
          <Codicon name="ellipsis" size="0.875rem" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="z-(--z-modal-popover)">
        {showReconnect ? (
          <DropdownMenuItem className={dropdownMenuRow} disabled={disabled} onSelect={onReconnect}>
            {copy.card.reconnect}
          </DropdownMenuItem>
        ) : null}
        {onRefreshTools ? (
          <DropdownMenuItem className={dropdownMenuRow} onSelect={onRefreshTools}>
            {copy.card.refreshTools}
          </DropdownMenuItem>
        ) : null}
        {onOpenPlugins ? (
          <DropdownMenuItem className={dropdownMenuRow} onSelect={onOpenPlugins}>
            {t.connectorsPage.dialog.openPlugins}
          </DropdownMenuItem>
        ) : null}
        {hosted || onRemoveLocal ? (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuItem
              className={cn(dropdownMenuRow, 'text-(--portal-text-danger) focus:text-(--portal-text-danger)')}
              disabled={disabled}
              onSelect={() => (hosted ? onDisconnect() : onRemoveLocal?.())}
            >
              {hosted ? copy.card.disconnect : copy.card.remove}
            </DropdownMenuItem>
          </>
        ) : null}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

// A hosted switch is a policy on the signed-in account; a local switch writes only this profile's
// `mcp_servers.<name>.enabled`, so its copy must not claim every agent or a sign-in.
type AvailabilityScope = 'account' | 'agent'

const AVAILABILITY_COPY = {
  account: { subtitle: 'availableSubtitle', title: 'availableToAgents' },
  agent: { subtitle: 'availableLocalSubtitle', title: 'availableLocalTitle' }
} as const satisfies Record<AvailabilityScope, { subtitle: string; title: string }>

export function AvailabilityCard({
  checked,
  disabled,
  onChange,
  scope
}: {
  checked: boolean
  disabled: boolean
  onChange: (next: boolean) => void
  scope: AvailabilityScope
}) {
  const copy = useConnectionsCopy()
  const keys = AVAILABILITY_COPY[scope]
  const title = copy.sheet[keys.title]

  return (
    <section className={cn(CARD, 'conn-card-availability flex items-center gap-4')}>
      <div className="min-w-0 flex-1">
        <h3 className={CARD_TITLE}>{title}</h3>
        <p className={CARD_BODY}>{copy.sheet[keys.subtitle]}</p>
      </div>
      <Switch aria-label={title} checked={checked} disabled={disabled} onCheckedChange={onChange} />
    </section>
  )
}

export interface AliasEditorProps {
  accounts: readonly AccountRow[]
  busy: boolean
  error?: null | string
  initial: string
  label: string
  onCancel: () => void
  onSubmit: (alias: string) => void
  self?: string
  submitLabel: string
}

export function AliasEditor({
  accounts,
  busy,
  error = null,
  initial,
  label,
  onCancel,
  onSubmit,
  self,
  submitLabel
}: AliasEditorProps) {
  const copy = useConnectionsCopy()
  const { t } = useI18n()
  const [draft, setDraft] = useState(initial)
  const [problem, setProblem] = useState<AliasProblem | null>(null)

  const submit = (event: FormEvent) => {
    event.preventDefault()
    const alias = draft.trim()

    if (alias.length === 0) {
      if (self) {
        setProblem('invalid')

        return
      }

      onSubmit('')

      return
    }

    const next = aliasProblem(alias, accounts, self)

    if (next) {
      setProblem(next)

      return
    }

    setProblem(null)
    onSubmit(alias)
  }

  const message =
    problem === null
      ? error
      : problem === 'taken'
        ? t.connectorsPage.accounts.aliasTaken
        : t.connectorsPage.accounts.aliasInvalid

  return (
    <form className="grid gap-2 py-2" onSubmit={submit}>
      <label className="grid gap-1">
        <span className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-secondary)">{label}</span>
        <Input
          autoFocus
          className="h-8 text-xs"
          disabled={busy}
          onChange={event => {
            setDraft(event.currentTarget.value)
            setProblem(null)
          }}
          placeholder={copy.sheet.renamePlaceholder}
          value={draft}
        />
      </label>
      {message ? (
        <p className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-danger)" role="alert">
          {message}
        </p>
      ) : null}
      <div className="conn-sheet-actions">
        <Button disabled={busy} loading={busy} size="xs" type="submit">
          {submitLabel}
        </Button>
        <Button disabled={busy} onClick={onCancel} size="xs" type="button" variant="text">
          {t.common.cancel}
        </Button>
      </div>
    </form>
  )
}

export interface AvailabilitySectionProps {
  agentControls: boolean
  hostedWay: ConnectorWayHosted | null
  local: ConnectorWayLocal | null
  onServerEnabledChange: (next: boolean) => void
  onToggleForMe?: (next: boolean) => void
  plugin?: string
  togglePending: boolean
}

export function AvailabilitySection({
  agentControls,
  hostedWay,
  local,
  onServerEnabledChange,
  onToggleForMe,
  plugin,
  togglePending
}: AvailabilitySectionProps) {
  if (hostedWay?.connected === true) {
    return (
      <AvailabilityCard
        checked={hostedWay.state !== 'off'}
        disabled={hostedWay.offBy === 'org' || !agentControls || togglePending || !onToggleForMe}
        onChange={next => onToggleForMe?.(next)}
        scope="account"
      />
    )
  }

  if (local !== null) {
    return (
      <AvailabilityCard
        checked={local.serverEnabled === true}
        disabled={!agentControls || togglePending}
        onChange={onServerEnabledChange}
        scope="agent"
      />
    )
  }

  return null
}

function AccountRowView({
  account,
  locale,
  name,
  onRemove,
  onRename
}: {
  account: AccountRow
  locale: string
  /** Its shown name, numbered when another account shares it. */
  name: string
  onRemove: () => void
  onRename: () => void
}) {
  const copy = useConnectionsCopy()
  const { t } = useI18n()

  return (
    <li className="conn-account-row flex items-center gap-3 border-t border-(--portal-stroke-divider) py-2 first:border-t-0">
      <div className="min-w-0 flex-1">
        <p className="truncate text-[length:var(--portal-type-body-size)] text-(--portal-text-primary)">{name}</p>
        <p className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">
          {copy.sheet.connectedOn(formatDate(new Date(account.created_at), locale))}
        </p>
      </div>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button aria-label={copy.card.menu} size="icon-xs" variant="ghost">
            <Codicon name="ellipsis" size="0.875rem" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="z-(--z-modal-popover)">
          <DropdownMenuItem className={dropdownMenuRow} onSelect={onRename}>
            {t.connectorsPage.accounts.rename}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem
            className={cn(dropdownMenuRow, 'text-(--portal-text-danger) focus:text-(--portal-text-danger)')}
            onSelect={onRemove}
          >
            {t.connectorsPage.accounts.remove}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </li>
  )
}

/** An inline account editor hands focus back to the sheet, never to `document.body`. */
function restoreSheetFocus(): void {
  requestAnimationFrame(() => {
    document.querySelector<HTMLElement>('[data-slot="connection-sheet"]')?.focus()
  })
}

function RemoveAccountCard({
  alias,
  appName,
  busy,
  onCancel,
  onConfirm
}: {
  alias: string
  appName: string
  busy: boolean
  onCancel: () => void
  onConfirm: () => void
}) {
  const copy = useConnectionsCopy()
  const { t } = useI18n()

  return (
    <section
      aria-label={copy.sheet.removeAccountTitle(alias)}
      className="conn-inline-danger"
      role="alertdialog"
    >
      <h3 className={CARD_TITLE}>{copy.sheet.removeAccountTitle(alias)}</h3>
      <p className={CARD_BODY}>{copy.sheet.removeAccountBody(appName)}</p>
      <p className={CARD_BODY} data-slot="disconnect-keeps">
        {copy.disconnect.keeps(appName)}
      </p>
      <div className="conn-sheet-actions mt-3">
        <Button
          className="bg-(--portal-surface-danger-solid) text-(--portal-text-on-danger) hover:opacity-90"
          disabled={busy}
          loading={busy}
          onClick={onConfirm}
          size="xs"
        >
          {t.connectorsPage.accounts.remove}
        </Button>
        <Button autoFocus disabled={busy} onClick={onCancel} size="xs" variant="outline">
          {t.common.cancel}
        </Button>
      </div>
    </section>
  )
}

export interface HostedAccountsCardProps {
  accounts: readonly AccountRow[]
  appName: string
  busy: boolean
  /** Each account's shown name by id; absent names fall back to the account's own. */
  names?: ReadonlyMap<string, string>
  onAdd: (alias?: string) => Promise<WriteOutcome | void>
  onPickRemove?: () => void
  /** The account picked, with the name it was shown under (numbered when another account shares it). */
  onRemove: (account: AccountRow, shownName: string) => void
  onRename: (connectionId: string, alias: string) => Promise<WriteOutcome>
  onRenamed: (alias: string) => void
  renameAccountId: null | string
}

export function HostedAccountsCard({
  accounts,
  appName,
  busy,
  names,
  onAdd,
  onPickRemove,
  onRemove,
  onRename,
  onRenamed,
  renameAccountId
}: HostedAccountsCardProps) {
  const copy = useConnectionsCopy()
  const { locale, t } = useI18n()
  // The picked account keeps the name it was picked under, whatever the list does meanwhile.
  const [removing, setRemoving] = useState<{ account: AccountRow; name: string } | null>(null)
  const [edit, setEdit] = useState<{ connectionId: string; draft: string; error: null | string } | null>(null)
  const [adding, setAdding] = useState(false)
  const [addError, setAddError] = useState<null | string>(null)
  const [saving, setSaving] = useState(false)
  const [handledRename, setHandledRename] = useState<null | string>(null)

  useEffect(() => {
    if (!renameAccountId || handledRename === renameAccountId) {
      return
    }

    const account = accounts.find(row => row.connection_id === renameAccountId)

    if (!account) {
      return
    }

    setHandledRename(renameAccountId)
    setEdit({ connectionId: account.connection_id, draft: account.alias ?? '', error: null })
  }, [accounts, handledRename, renameAccountId])

  const rename = async (connectionId: string, alias: string) => {
    setSaving(true)

    try {
      const outcome = await onRename(connectionId, alias)

      if (outcome.ok) {
        onRenamed(alias)
        setEdit(null)

        return
      }

      setEdit(current =>
        current?.connectionId === connectionId
          ? {
              ...current,
              error: readableError(outcome.error, t.connectorsPage.page.writeFailed).message
            }
          : current
      )
    } finally {
      setSaving(false)
    }
  }

  const add = async (alias: string) => {
    const trimmed = alias.trim()
    setAddError(null)
    setSaving(true)

    try {
      const outcome = await onAdd(trimmed.length === 0 ? undefined : trimmed)

      if (outcome && !outcome.ok) {
        setAddError(readableError(outcome.error, t.connectorsPage.page.writeFailed).message)

        return
      }

      setAdding(false)
    } finally {
      setSaving(false)
    }
  }

  if (removing) {
    return (
      <RemoveAccountCard
        alias={names?.get(removing.account.connection_id) ?? removing.name}
        appName={appName}
        busy={busy}
        onCancel={() => {
          setRemoving(null)
          restoreSheetFocus()
        }}
        onConfirm={() => {
          setRemoving(null)
          onRemove(removing.account, removing.name)
        }}
      />
    )
  }

  const title = accounts.length === 1 ? copy.sheet.account : copy.sheet.accounts
  const shownNames = accounts.map(account => names?.get(account.connection_id) ?? accountName(account))

  return (
    <section className={cn(CARD, 'conn-card-accounts')}>
      <h3 className={CARD_TITLE}>{title}</h3>
      <ul className="mt-1">
        {accounts.map((account, index) =>
          edit?.connectionId === account.connection_id ? (
            <li className="border-t border-(--portal-stroke-divider) first:border-t-0" key={account.connection_id}>
              <AliasEditor
                accounts={accounts}
                busy={busy || saving}
                error={edit.error}
                initial={edit.draft}
                label={t.connectorsPage.accounts.aliasLabel}
                onCancel={() => {
                  setEdit(null)
                  restoreSheetFocus()
                }}
                onSubmit={alias => void rename(account.connection_id, alias)}
                self={account.connection_id}
                submitLabel={t.common.save}
              />
            </li>
          ) : (
            <AccountRowView
              account={account}
              key={account.connection_id}
              locale={locale}
              name={shownNames[index]}
              onRemove={() => {
                setEdit(null)
                onPickRemove?.()
                setRemoving({ account, name: shownNames[index] })
              }}
              onRename={() => setEdit({ connectionId: account.connection_id, draft: account.alias ?? '', error: null })}
            />
          )
        )}
      </ul>

      {adding ? (
        <AliasEditor
          accounts={accounts}
          busy={busy || saving}
          error={addError}
          initial=""
          label={t.connectorsPage.accounts.aliasLabel}
          onCancel={() => {
            setAdding(false)
            setAddError(null)
            restoreSheetFocus()
          }}
          onSubmit={alias => void add(alias)}
          submitLabel={copy.card.connect}
        />
      ) : (
        <Button
          className="conn-section-link mt-2"
          disabled={busy}
          onClick={() => {
            setAddError(null)
            setAdding(true)
          }}
          size="inline"
          variant="textStrong"
        >
          {accounts.length > 0 ? copy.sheet.addAnotherAccount : copy.sheet.addAnAccount}
        </Button>
      )}
    </section>
  )
}

export function SignInCard({
  appName,
  busy,
  cta,
  noSignIn,
  onConnect
}: {
  appName: string
  busy: boolean
  cta: string
  noSignIn: boolean
  onConnect: () => void
}) {
  const copy = useConnectionsCopy()

  return (
    <section className={cn(CARD, 'conn-card-signin grid gap-3')}>
      <div>
        <h3 className={CARD_TITLE}>{noSignIn ? `${copy.card.add} ${appName}` : copy.sheet.signInWith(appName)}</h3>
        {noSignIn ? null : <p className={CARD_BODY}>{copy.sheet.signInBody(appName)}</p>}
      </div>
      <Button className={PRIMARY_BUTTON} disabled={busy} loading={busy} onClick={onConnect}>
        {cta}
      </Button>
    </section>
  )
}

export function WaitingCard({
  appName,
  card,
  operation,
  onGiveUp,
  onReopen,
  onStopWaiting
}: {
  appName: string
  card: ConnectorCardModel
  operation: AccountOperation | null
  onGiveUp: (opId: string) => void
  onReopen: () => void
  onStopWaiting?: (card: ConnectorCardModel) => void
}) {
  const copy = useConnectionsCopy()
  const link = operation?.targets.find(target => target.connectUrl)?.connectUrl ?? null

  useEffect(() => {
    if (operation && link === null && !operation.settled) {
      void syncAccountOperation(operation.opId)
    }
  }, [link, operation?.opId, operation?.settled])

  const reopen = () => {
    if (link) {
      void window.hermesDesktop?.openExternal?.(link)

      return
    }

    onReopen()
  }

  const cancel = () => {
    if (operation) {
      onGiveUp(operation.opId)

      return
    }

    onStopWaiting?.(card)
  }

  return (
    <section className={cn(CARD, 'conn-card-waiting grid gap-3')}>
      <div>
        <h3 className={CARD_TITLE}>{copy.sheet.finishSignIn}</h3>
        <p className={CARD_BODY}>{copy.sheet.finishSignInBody(appName)}</p>
        {/* A tracked sign-in reopens only its own link; with none yet there is nothing to reopen. */}
        {operation === null || link !== null ? (
          <Button className="mt-1 h-auto px-0" onClick={reopen} size="inline" variant="textStrong">
            {copy.sheet.reopenSignIn}
          </Button>
        ) : null}
      </div>
      <div className="conn-sheet-actions">
        <Button className={cn(PRIMARY_BUTTON, 'w-auto')} disabled>
          {copy.sheet.waitingFor(appName)}
        </Button>
        {operation !== null || onStopWaiting !== undefined ? (
          <Button onClick={cancel} size="inline" variant="text">
            {copy.sheet.cancelConnection}
          </Button>
        ) : null}
      </div>
    </section>
  )
}

/** The vendor's own reason a sign-in could not start or ran out, from the first failed or expired app that gave one. */
export function signInFailure(operation: AccountOperation): null | string {
  return (
    operation.targets
      .find(target => (target.state === 'failed' || target.state === 'expired') && target.detail.trim())
      ?.detail.trim() ?? null
  )
}

/** A sign-in that could not start (or whose link expired): no browser is waiting, so the card says why. */
export function SignInFailedCard({
  appName,
  busy,
  onCancel,
  onRetry,
  operation
}: {
  appName: string
  busy: boolean
  onCancel: () => void
  onRetry?: () => void
  operation: AccountOperation
}) {
  const copy = useConnectionsCopy()
  const { t } = useI18n()

  return (
    <section className={cn(CARD, 'conn-card-failed grid gap-3')} role="alert">
      <div>
        <h3 className={CARD_TITLE}>{copy.errors.connectTitle(appName)}</h3>
        <p className={CARD_BODY}>{signInFailure(operation) ?? t.connectorsPage.dialog.connectEnded}</p>
      </div>
      <div className="conn-sheet-actions">
        {onRetry ? (
          <Button className={cn(PRIMARY_BUTTON, 'w-auto')} disabled={busy} loading={busy} onClick={onRetry}>
            {copy.errors.tryAgain}
          </Button>
        ) : null}
        <Button onClick={onCancel} size="inline" variant="text">
          {copy.sheet.cancelConnection}
        </Button>
      </div>
    </section>
  )
}

export function LocalServerCard({
  card,
  local,
  onAuthenticate,
  onOpenPlugins
}: {
  card: ConnectorCardModel
  local: ConnectorWayLocal
  onAuthenticate: () => void
  onOpenPlugins?: (plugin: string) => void
}) {
  const copy = useConnectionsCopy()
  const { t } = useI18n()
  const plugin = card.plugin

  return (
    <section className={cn(CARD, 'conn-card-local grid min-w-0 grid-cols-[minmax(0,1fr)] gap-3')}>
      <div className="min-w-0">
        <h3 className={CARD_TITLE}>
          {plugin ? t.connectorsPage.dialog.providedByPlugin(plugin) : t.connectorsPage.residencyLocal}
        </h3>
        <p className="mt-1 truncate font-mono text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">
          {local.target ?? card.slug}
        </p>
        <p className="mt-1 text-[length:var(--portal-type-ui-size)] text-(--portal-text-secondary)">
          {t.connectorsPage.card.state[localWord(local)]}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {local.verb === 'authenticate' ? (
          <Button className={PRIMARY_BUTTON} onClick={onAuthenticate}>
            {t.connectorsPage.card.verb.authenticate}
          </Button>
        ) : null}
        {plugin && onOpenPlugins ? (
          <Button onClick={() => onOpenPlugins(plugin)} size="sm" variant="outline">
            {t.connectorsPage.dialog.openPlugins}
          </Button>
        ) : null}
      </div>
    </section>
  )
}

export interface AccountSectionProps {
  accounts: readonly AccountRow[]
  appName: string
  busy: boolean
  card: ConnectorCardModel
  hostedConnected: boolean
  local: ConnectorWayLocal | null
  localInstalled: boolean
  onAdd: (alias?: string) => Promise<WriteOutcome | void>
  onAuthenticate: () => void
  /** Each account's shown name by id, numbered when another account shares it. */
  names: ReadonlyMap<string, string>
  onGiveUp: (opId: string) => void
  onOpenPlugins?: (plugin: string) => void
  /** An account's Remove was picked: a new single-account intent replaces any older one. */
  onPickRemove?: () => void
  /** The account picked, with the name it was shown under (numbered when another account shares it). */
  onRemove: (account: AccountRow, shownName: string) => void
  onRename: (connectionId: string, alias: string) => Promise<WriteOutcome>
  onRenamed: (alias: string) => void
  /** Sends a failed sign-in's own request again; absent hides Try again. */
  onRetry?: (operation: AccountOperation) => void
  onStopWaiting?: (card: ConnectorCardModel) => void
  operation: AccountOperation | null
  renameAccountId: null | string
  /** A sign-in request for this app is in flight, so Try again must not send a second one. */
  retrying?: boolean
  waiting: boolean
}

export function AccountSection({
  accounts,
  appName,
  busy,
  card,
  hostedConnected,
  local,
  localInstalled,
  onAdd,
  names,
  onAuthenticate,
  onGiveUp,
  onOpenPlugins,
  onPickRemove,
  onRemove,
  onRename,
  onRenamed,
  onRetry,
  onStopWaiting,
  operation,
  renameAccountId,
  retrying = false,
  waiting
}: AccountSectionProps) {
  const copy = useConnectionsCopy()
  const ctaKind = cardCtaKind(card)
  const noSignIn = taxonomyAppForCard(card)?.noSignIn === true || ctaKind === 'add'
  const localCard =
    local && (localInstalled || card.ways.hosted === null) ? (
      <LocalServerCard
        card={card}
        local={local}
        onAuthenticate={onAuthenticate}
        onOpenPlugins={onOpenPlugins}
      />
    ) : null

  const failedCard = retryable(operation) ? (
    <SignInFailedCard
      appName={appName}
      busy={busy || retrying}
      onCancel={() => onGiveUp(operation.opId)}
      onRetry={onRetry ? () => onRetry(operation) : undefined}
      operation={operation}
    />
  ) : null

  if (hostedConnected) {
    // A started sign-in lists its pending account at once, so a failed or expired first sign-in still marks the
    // app connected. When that provisional row is all the app has, the failure replaces the account list; a failed
    // reconnect repairs an account the user already has, so the failure sits above the list and its controls.
    const hasActiveAccount =
      accounts.length > 0
        ? accounts.some(account => account.status === 'active')
        : card.ways.hosted?.state === 'connected' || card.ways.hosted?.state === 'off'

    const firstSignIn = !hasActiveAccount && accounts.length <= 1 && operation?.request.reconnect !== true

    if (failedCard && firstSignIn) {
      return (
        <>
          {localCard}
          {failedCard}
        </>
      )
    }

    return (
      <>
        {failedCard}
        <HostedAccountsCard
          accounts={accounts}
          appName={appName}
          busy={busy}
          names={names}
          onAdd={onAdd}
          onPickRemove={onPickRemove}
          onRemove={onRemove}
          onRename={onRename}
          onRenamed={onRenamed}
          renameAccountId={renameAccountId}
        />
      </>
    )
  }

  if (card.ways.hosted === null) {
    return localCard
  }

  if (failedCard) {
    return (
      <>
        {localCard}
        {failedCard}
      </>
    )
  }

  return (
    <>
      {localCard}
      {waiting ? (
        <WaitingCard
          appName={appName}
          card={card}
          onGiveUp={onGiveUp}
          onReopen={() => void onAdd()}
          onStopWaiting={onStopWaiting}
          operation={operation}
        />
      ) : (
        <SignInCard
          appName={appName}
          busy={busy}
          cta={ctaKind === 'add' ? copy.card.add : copy.card.connect}
          noSignIn={noSignIn}
          onConnect={() => void onAdd()}
        />
      )}
    </>
  )
}

export interface ToolPermissionsCardProps {
  card: ConnectorCardModel
  connected: boolean
  disabledTools?: readonly string[]
  editable: boolean
  localTools?: LocalToolsModel
  onError: (message: string) => void
  onOpen: () => void
  policy: ConnectorPolicyView
  profile: ProfileScope
  tools: ConnectorToolsView
}


export function ToolPermissionsCard({
  card,
  connected,
  disabledTools = NO_DISABLED_TOOLS,
  editable,
  localTools,
  onError,
  onOpen,
  policy,
  profile,
  tools
}: ToolPermissionsCardProps) {
  const copy = useConnectionsCopy()
  const { t } = useI18n()
  const saver = useConnectorToolsSave(profile, card.slug, memberRevision(policy))
  const [saving, setSaving] = useState<null | string>(null)

  const rows = useMemo(() => {
    if (localTools) {
      return localTools.rows
    }

    return editable
      ? connectorToolRows(policy, card.slug, tools.tools)
      : toolRows(tools.tools, new Set(disabledTools))
  }, [card.slug, disabledTools, editable, localTools, policy, tools.tools])

  const onBySlug = useMemo(() => new Map(rows.map(row => [row.slug, row.on])), [rows])

  const summary = useMemo(
    () => facetSummary(rows, slug => onBySlug.get(slug) === true),
    [onBySlug, rows]
  )

  const loadingLocal = localTools?.status === 'loading'
  const knownLocalCount = card.ways.local?.fact?.count ?? 0
  const total = rows.filter(row => !row.deprecated).length
  // Local probes carry real facets when annotated, and fall back to one bucket when unclassified.
  const facets = localTools ? summary : summary.filter(row => isKnownFacet(row.facet))
  const reviewCount = loadingLocal ? knownLocalCount : total

  const toggle = async (facet: string, next: boolean) => {
    const targets = new Set(
      rows.filter(row => row.facet === facet && row.lockedBy === null && !row.deprecated).map(row => row.slug)
    )
    const disabled = new Set(
      rows.filter(row => row.lockedBy === null && !row.deprecated && !row.on).map(row => row.slug)
    )

    for (const slug of targets) {
      if (next) {
        disabled.delete(slug)
      } else {
        disabled.add(slug)
      }
    }

    setSaving(facet)
    const result = localTools ? await localTools.onSave([...disabled]) : await saver.onSave([...disabled])
    setSaving(null)

    if (result === 'conflict') {
      saver.reload()
      onError(t.connectorsPage.tools.conflictTitle)
    } else if (result === 'failed') {
      onError(t.connectorsPage.tools.saveFailed)
    }
  }

  return (
    <section className={cn(CARD, 'conn-card-tools')}>
      <div className="flex items-center gap-2">
        <h3 className={CARD_TITLE}>{copy.sheet.toolPermissions}</h3>
        <Tip label={copy.sheet.permissionsTooltip(card.name)}>
          <span
            aria-label={copy.sheet.permissionsTooltip(card.name)}
            className="inline-flex text-(--portal-text-tertiary)"
            role="img"
            tabIndex={0}
          >
            <Codicon name="question" size="0.875rem" />
          </span>
        </Tip>
        {!loadingLocal || reviewCount > 0 ? (
          <Button className="conn-section-link ms-auto" onClick={onOpen} size="inline" variant="textStrong">
            {connected ? copy.sheet.reviewAll(reviewCount) : copy.sheet.previewAll(reviewCount)}
          </Button>
        ) : null}
      </div>

      {loadingLocal ? (
        <div
          className="mt-2 flex items-center gap-2 py-2 text-[length:var(--portal-type-ui-size)] text-(--portal-text-tertiary)"
          role="status"
        >
          <Codicon className="animate-spin" name="loading" size="0.875rem" />
          <span>{t.connectorsPage.tools.loading}</span>
        </div>
      ) : (
        <ul className="mt-1">
          {facets.map(row => {
            const facet = row.facet
            const danger = facet === 'destructive'
            const known = isKnownFacet(facet)
            const label = known ? copy.badges[facet] : copy.tools.title
            const description = known ? copy.sheet.facetDescriptions[facet] : null

            return (
              <li
                className="flex items-center gap-3 border-t border-(--portal-stroke-divider) py-2 first:border-t-0"
                key={facet}
              >
                <div className="min-w-0 flex-1">
                  <p
                    className={cn(
                      'text-[length:var(--portal-type-body-size)] font-medium',
                      danger ? 'text-(--portal-text-danger)' : 'text-(--portal-text-primary)'
                    )}
                  >
                    {label}
                  </p>
                  <p className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">
                    {copy.sheet.toolsCount(row.total)}
                    {description === null ? null : ` · ${description}`}
                  </p>
                </div>
                {connected ? (
                  <Switch
                    aria-label={label}
                    checked={row.switchState !== 'off'}
                    disabled={!editable || row.locked || saving !== null}
                    onCheckedChange={next => void toggle(facet, next)}
                    size="xs"
                  />
                ) : (
                  <span className="shrink-0 text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">
                    {danger ? copy.sheet.startsOff : copy.sheet.startsOn}
                  </span>
                )}
              </li>
            )
          })}
        </ul>
      )}

      {connected ? null : (
        <p className="mt-2 text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">
          {copy.sheet.changeAfterConnect}
        </p>
      )}
    </section>
  )
}

export function DisconnectModal({
  accountNames = [],
  appName,
  blocked = false,
  body,
  busy,
  notice,
  onCancel,
  onChooseOne,
  onConfirm,
  showKeeps = false
}: {
  /** The accounts this disconnect signs out, named so none of them leaves by surprise. */
  accountNames?: readonly string[]
  appName: string
  /** Nothing can be confirmed yet (the accounts are loading or unreadable): Disconnect stays disabled. */
  blocked?: boolean
  /** What disconnecting takes away, when it is not the app's tools. */
  body?: string
  busy: boolean
  /** A state line above the actions (loading, unreadable, or changed since opening). */
  notice?: DisconnectNotice | null
  onCancel: () => void
  /** Offered when several accounts are connected: go remove just one of them instead. */
  onChooseOne?: () => void
  onConfirm: () => void
  /** Say what disconnecting leaves behind (Hermes deletes nothing; the app keeps its own grant list). */
  showKeeps?: boolean
}) {
  const copy = useConnectionsCopy()
  const { locale } = useI18n()
  const names = new Intl.ListFormat(locale, { style: 'long', type: 'conjunction' }).format(
    accountNames.map(name => `“${name}”`)
  )

  return (
    <div className="conn-sheet-modal-layer absolute inset-0 z-10 flex justify-end">
      <button
        aria-label={copy.sheet.close}
        className="conn-sheet-modal-scrim absolute inset-0"
        onClick={onCancel}
        type="button"
      />
      <div
        aria-label={copy.disconnect.title(appName)}
        aria-modal="true"
        className="conn-disconnect-modal relative flex h-full w-[25rem] max-w-full flex-col bg-(--portal-surface-elevated) p-6 shadow-2xl"
        role="alertdialog"
      >
        <h2 className="[font-family:var(--portal-font-display)] text-[length:var(--portal-type-display-lg-size)] leading-tight [font-weight:var(--portal-weight-display)] tracking-[var(--portal-tracking-display)] text-(--portal-text-primary)">
          {copy.disconnect.title(appName)}
        </h2>
        <p className="mt-2 text-[length:var(--portal-type-ui-size)] text-(--portal-text-tertiary)">
          {body ?? copy.disconnect.body(appName)}
        </p>
        {accountNames.length > 0 ? (
          <p
            className="mt-2 text-[length:var(--portal-type-ui-size)] text-(--portal-text-secondary)"
            data-slot="disconnect-accounts"
          >
            {copy.disconnect.accounts(names)}
          </p>
        ) : null}
        {showKeeps ? (
          <p
            className="mt-2 text-[length:var(--portal-type-ui-size)] text-(--portal-text-tertiary)"
            data-slot="disconnect-keeps"
          >
            {copy.disconnect.keeps(appName)}
          </p>
        ) : null}
        {notice ? (
          <p
            className="mt-3 text-[length:var(--portal-type-ui-size)] text-(--portal-text-secondary)"
            data-slot="disconnect-notice"
            role={notice.kind === 'error' ? 'alert' : 'status'}
          >
            {notice.text}
            {notice.retry ? (
              <button className="conn-retry ms-1" disabled={busy} onClick={notice.retry} type="button">
                {copy.errors.tryAgain}
              </button>
            ) : null}
          </p>
        ) : null}
        {onChooseOne && accountNames.length > 1 ? (
          <Button className="conn-section-link mt-3 self-start" disabled={busy} onClick={onChooseOne} size="inline">
            {copy.disconnect.chooseOne}
          </Button>
        ) : null}
        <div className="conn-sheet-actions mt-auto pt-6">
          <Button
            className="bg-(--portal-surface-danger-solid) text-(--portal-text-on-danger) hover:opacity-90"
            disabled={busy || blocked}
            loading={busy}
            onClick={onConfirm}
          >
            {copy.disconnect.confirm}
          </Button>
          <Button autoFocus disabled={busy} onClick={onCancel} variant="outline">
            {copy.disconnect.cancel}
          </Button>
        </div>
      </div>
    </div>
  )
}
