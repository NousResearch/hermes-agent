import { type ReactNode, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { EmptyState } from '@/components/ui/empty-state'
import { Loader } from '@/components/ui/loader'
import type { DesktopRegistryConnection } from '@/global'
import { runCloudNousSignIn } from '@/lib/cloud-signin'
import { Check, Cloud, Loader2, MoreHorizontal, RefreshCw } from '@/lib/icons'
import { refreshConnectionsRegistry } from '@/store/connections'
import { needsAccount } from '@/store/error-origin'
import { refreshFleetRoster } from '@/store/fleet-roster'
import { notifyError } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'

import type {
  CloudAccount,
  CloudAccountSnapshot,
  CloudMachine,
  CloudMachinesBridge,
  CloudMachinesSnapshot
} from '../../../electron/cloud-machines-types'

import { type CloudMachinesCopy, useCloudMachinesCopy } from './cloud-machines-copy'
import {
  accountTeamName,
  actionErrorCode,
  actionErrorMessage,
  cloudConnectionOrigins,
  cloudMachinesBridge,
  type CloudMachinesLoad,
  isSelfMachine,
  machineHealthLabel,
  machineStatusKind,
  machineStatusLabel,
  STATUS_TONE,
  useCloudMachines
} from './cloud-machines-state'
import { ListRow, Pill, SectionHeading } from './primitives'
import { SettingsCard, SettingsGroup } from './settings-card'

/** The gateway's account `errorCode` for a sign-in without the Hermes Cloud scope. */
const SCOPE_REQUIRED = 'cloud_scope_required'

/** Refusals only the person's account can clear. */
const ACCOUNT_CODES = new Set(['insufficient_balance', 'portal_signin_required'])

/** A saved Cloud machine row queued for per-machine Disconnect confirmation. */
export interface CloudDisconnectTarget {
  connectionId: string
  handSaved: boolean
  label: string
}

/** Switching to a saved Cloud row: which one is live in this window, which is mid-switch, and how.
 *  A sleeping machine needs nothing first: the dial itself wakes it. */
export interface CloudUseMachine {
  activeConnectionId: null | string
  connectingId: null | string
  disconnectingId?: null | string
  onDisconnect?: (target: CloudDisconnectTarget) => void
  onUse: (connectionId: string, url?: string) => void
}

interface CloudMachinesSectionProps {
  bridge: CloudMachinesBridge
  load: CloudMachinesLoad
  publish: (snapshot: CloudMachinesSnapshot) => void
  retry: () => void
  /** Present on the Machines page, so a saved machine offers Use machine. */
  use?: CloudUseMachine
}

/** "Active in this window" for the live row, else Use machine. */
export function UseMachineAction({
  connectionId,
  url,
  use
}: {
  connectionId: string
  url?: string
  use: CloudUseMachine
}) {
  const copy = useCloudMachinesCopy()

  if (use.activeConnectionId === connectionId) {
    return (
      <Pill tone="primary">
        <Check className="size-3" />
        {copy.page.active}
      </Pill>
    )
  }

  return (
    <Button
      disabled={use.connectingId !== null || Boolean(use.disconnectingId)}
      onClick={() => use.onUse(connectionId, url)}
      size="sm"
      variant="outline"
    >
      {use.connectingId === connectionId ? <Loader2 className="animate-spin" /> : null}
      {copy.page.useMachine}
    </Button>
  )
}

/**
 * The Machines page's Hermes Cloud section: how to sign in with no account, else this Hermes's own
 * Nous account (a person in a team) with its machines. The gateway saves the machines as connections.
 */
export function CloudMachinesSection({ bridge, load, publish, retry, use }: CloudMachinesSectionProps) {
  const copy = useCloudMachinesCopy()
  const redesign = usePortalShell()

  const body: ReactNode =
    load.state === 'loading' ? (
      <SettingsCard classicClassName="">
        <div className="flex justify-center py-4">
          <Loader className="size-6 text-(--ui-text-tertiary)" label={copy.loading} type="rose-curve" />
        </div>
      </SettingsCard>
    ) : load.state === 'tooOld' ? (
      <SettingsCard classicClassName="">
        <EmptyState title={copy.tooOld} />
      </SettingsCard>
    ) : load.state === 'error' || load.state === 'unreachable' ? (
      <SettingsCard classicClassName="">
        <EmptyState
          action={
            <Button onClick={retry} size="sm" variant="outline">
              {copy.retry}
            </Button>
          }
          title={load.state === 'unreachable' ? copy.noGateway : copy.loadFailed}
        />
      </SettingsCard>
    ) : load.snapshot.accounts.length === 0 ? (
      <SettingsCard classicClassName="">
        <ListRow description={copy.page.signInDesc} title={copy.title} />
      </SettingsCard>
    ) : (
      load.snapshot.accounts.map(entry => (
        <CloudAccountCard
          bridge={bridge}
          entry={entry}
          key={entry.account.id}
          publish={publish}
          snapshot={load.snapshot}
          use={use}
        />
      ))
    )

  if (!redesign) {
    return (
      <div className="mt-8 border-t border-border/60 pt-6" data-slot="cloud-machines">
        <SectionHeading icon={Cloud} title={copy.title} />
        <p className="mb-3 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
          {copy.desc}
        </p>
        {body}
      </div>
    )
  }

  return (
    <SettingsGroup description={copy.desc} title={copy.title}>
      <div className="grid gap-3" data-slot="cloud-machines">
        {body}
      </div>
    </SettingsGroup>
  )
}

interface CloudAccountCardProps {
  bridge: CloudMachinesBridge
  entry: CloudAccountSnapshot
  publish: (snapshot: CloudMachinesSnapshot) => void
  snapshot: CloudMachinesSnapshot
  use?: CloudUseMachine
}

function CloudAccountCard({ bridge, entry, publish, snapshot, use }: CloudAccountCardProps) {
  const copy = useCloudMachinesCopy()
  const { account } = entry
  const team = accountTeamName(account)
  const [refreshing, setRefreshing] = useState(false)

  const refresh = async () => {
    setRefreshing(true)

    try {
      publish(await bridge.refresh(account.id))
    } catch (err) {
      notifyError(err, copy.refreshFailed)
    } finally {
      setRefreshing(false)
    }
  }

  const scopeRequired = entry.errorCode === SCOPE_REQUIRED

  return (
    <SettingsCard classicClassName="mt-3 rounded-lg border border-border/60 px-3 pb-3" data-account={account.id}>
      <ListRow
        action={<AccountMenu copy={copy} onRefresh={() => void refresh()} refreshing={refreshing} team={team} />}
        description={[account.label, copy.accountProvider].filter(Boolean).join(' · ')}
        title={
          <span className="flex items-center gap-2">
            <Cloud aria-hidden className="size-4 shrink-0 text-muted-foreground" />
            <span className="truncate">{team}</span>
          </span>
        }
      />
      <AccountMachines bridge={bridge} copy={copy} entry={entry} publish={publish} snapshot={snapshot} use={use} />
      {scopeRequired && (
        <ListRow
          action={
            <Button onClick={runCloudNousSignIn} size="sm" variant="outline">
              {copy.signInNous}
            </Button>
          }
          description={copy.scopeRequiredHint}
          title={copy.signInAgain}
        />
      )}
    </SettingsCard>
  )
}

function AccountMenu({
  copy,
  onRefresh,
  refreshing,
  team
}: {
  copy: CloudMachinesCopy
  onRefresh: () => void
  refreshing: boolean
  team: string
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button aria-label={copy.accountMenu(team)} size="icon-sm" variant="ghost">
          {refreshing ? <Loader2 className="animate-spin" /> : <MoreHorizontal />}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuItem disabled={refreshing} onSelect={onRefresh}>
          <RefreshCw />
          {copy.refresh}
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuLabel className="max-w-64 font-normal whitespace-normal">
          {copy.providerSignOutHint}
        </DropdownMenuLabel>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

interface AccountMachinesProps {
  bridge: CloudMachinesBridge
  copy: CloudMachinesCopy
  entry: CloudAccountSnapshot
  publish: (snapshot: CloudMachinesSnapshot) => void
  snapshot: CloudMachinesSnapshot
  use?: CloudUseMachine
}

function AccountMachines({ bridge, copy, entry, publish, snapshot, use }: AccountMachinesProps) {
  const { account, error, machines, state } = entry
  // The account card's sign-in-again row already says why this listing failed.
  const stale = state === 'error' && entry.errorCode !== SCOPE_REQUIRED

  if (machines.length === 0) {
    if (state === 'idle' || state === 'loading') {
      return (
        <div className="flex justify-center py-3">
          <Loader className="size-5 text-(--ui-text-tertiary)" label={copy.loading} type="rose-curve" />
        </div>
      )
    }

    if (entry.errorCode === SCOPE_REQUIRED) {
      return null
    }

    return <EmptyState title={stale ? copy.listStale(error ?? '') : copy.noMachines} />
  }

  return (
    <>
      {stale && (
        <p className="pt-2 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)" role="status">
          {copy.listStale(error ?? '')}
        </p>
      )}
      {machines.map(machine => (
        <CloudMachineRow
          account={account}
          bridge={bridge}
          copy={copy}
          key={machine.id}
          machine={machine}
          publish={publish}
          self={isSelfMachine(machine, snapshot)}
          use={use}
        />
      ))}
    </>
  )
}

interface CloudMachineRowProps {
  account: CloudAccount
  bridge: CloudMachinesBridge
  copy: CloudMachinesCopy
  machine: CloudMachine
  publish: (snapshot: CloudMachinesSnapshot) => void
  self: boolean
  use?: CloudUseMachine
}

type MachineAction = 'disconnected' | 'none' | 'start' | 'thisDevice' | 'use'

/** A machine that is not running: an unsaved one offers Start. */
const ASLEEP: ReadonlySet<string> = new Set(['sleeping', 'stopped'])

/** Primary action for a machine row, first match wins. Disconnect is computed independently from
 *  saved connection identity so a saved machine without a dashboard URL still offers Disconnect. */
function machineAction(
  machine: CloudMachine,
  account: CloudAccount,
  self: boolean,
  use: CloudUseMachine | undefined
): MachineAction {
  const usable = Boolean(use && machine.connectionId && machine.dashboardUrl)
  const rules: [boolean, MachineAction][] = [
    [self, 'thisDevice'],
    [machine.missing, 'none'],
    [usable, 'use'],
    [Boolean(machine.disconnected), 'disconnected'],
    [ASLEEP.has(machineStatusKind(machine)) && account.canCreate, 'start']
  ]

  return rules.find(([when]) => when)?.[1] ?? 'none'
}

function DisconnectMachineButton({
  copy,
  machine,
  self,
  use
}: {
  copy: CloudMachinesCopy
  machine: CloudMachine
  self: boolean
  use?: CloudUseMachine
}) {
  if (self || !use?.onDisconnect || !machine.connectionId) {
    return null
  }

  return (
    <Button
      disabled={use.connectingId !== null || Boolean(use.disconnectingId)}
      onClick={() =>
        use.onDisconnect?.({
          connectionId: machine.connectionId!,
          handSaved: Boolean(machine.missing),
          label: machine.name
        })
      }
      size="sm"
      variant="outline"
    >
      {use.disconnectingId === machine.connectionId ? <Loader2 className="animate-spin" /> : null}
      {copy.disconnect}
    </Button>
  )
}

/** The translated message drops the refusal's status: a payment or sign-in one is named here, from the original. */
function notifyMachineError(err: unknown, copy: CloudMachinesCopy, title: string): void {
  const refused = needsAccount(err) || ACCOUNT_CODES.has(actionErrorCode(err) ?? '')

  notifyError(new Error(actionErrorMessage(err, copy)), title, refused ? { askHermes: false } : {})
}

function CloudMachineRow({ account, bridge, copy, machine, publish, self, use }: CloudMachineRowProps) {
  const [starting, setStarting] = useState(false)
  const [reconnecting, setReconnecting] = useState(false)
  const kind = machineStatusKind(machine)
  const health = machineHealthLabel(machine, copy)

  // Start, for a machine not saved as a connection yet; a saved one is simply used (Use machine).
  const start = async (): Promise<void> => {
    setStarting(true)

    try {
      await bridge.startMachine(account.id, machine.id)
      publish(await bridge.refresh(account.id))
    } catch (err) {
      notifyMachineError(err, copy, copy.startFailed)
    } finally {
      setStarting(false)
    }
  }

  const reconnect = async (): Promise<void> => {
    setReconnecting(true)

    try {
      await bridge.connectMachine(account.id, machine.id)
      await refreshConnectionsRegistry().catch(() => undefined)
      void refreshFleetRoster({ force: true }).catch(() => undefined)
    } catch (err) {
      notifyMachineError(err, copy, copy.reconnectFailed)
    } finally {
      setReconnecting(false)
    }
  }

  const actions: Record<MachineAction, () => ReactNode> = {
    disconnected: () => (
      <Button disabled={reconnecting} onClick={() => void reconnect()} size="sm" variant="outline">
        {reconnecting ? <Loader2 className="animate-spin" /> : null}
        {copy.reconnect}
      </Button>
    ),
    none: () => undefined,
    start: () => (
      <Button disabled={starting} onClick={() => void start()} size="sm" variant="outline">
        {starting ? <Loader2 className="animate-spin" /> : null}
        {copy.start}
      </Button>
    ),
    thisDevice: () => <Pill tone="primary">{copy.page.thisDevice}</Pill>,
    use: () =>
      use && machine.connectionId ? (
        <UseMachineAction connectionId={machine.connectionId} url={machine.dashboardUrl ?? undefined} use={use} />
      ) : undefined
  }

  const primaryAction = actions[machineAction(machine, account, self, use)]()
  const showDisconnect = !self && Boolean(use?.onDisconnect && machine.connectionId)
  const rowAction = showDisconnect ? (
    <div className="flex flex-wrap items-center justify-end gap-2">
      {primaryAction}
      <DisconnectMachineButton copy={copy} machine={machine} self={self} use={use} />
    </div>
  ) : (
    primaryAction
  )

  const description = self
    ? copy.page.thisDeviceDesc
    : machine.missing
      ? copy.missing
      : machine.dashboardUrl
        ? hostOf(machine.dashboardUrl)
        : undefined

  return (
    <div data-machine={machine.id} data-self={self || undefined}>
      <ListRow
        action={rowAction}
        description={description}
        title={
          <span className="flex min-w-0 flex-wrap items-center gap-2">
            <span className="truncate">{machine.name}</span>
            {!machine.missing && <Pill tone={STATUS_TONE[kind]}>{machineStatusLabel(machine, copy)}</Pill>}
            {machine.disconnected && !machine.missing && !self && <Pill tone="muted">{copy.disconnected}</Pill>}
            {health && <Pill tone="warn">{health}</Pill>}
            {machine.connectionId && !machine.missing && !self && !use && <Pill tone="primary">{copy.saved}</Pill>}
          </span>
        }
      />
    </div>
  )
}

function hostOf(url: string): string {
  try {
    return new URL(url).host
  } catch {
    return url
  }
}

/**
 * Everything the Saved connections section needs from Hermes Cloud, in one place: which saved
 * rows are machines Desktop saved itself, the editor's Cloud tab wiring, the Remove copy for an
 * auto-saved machine (it comes back with its account's next listing). The accounts themselves
 * are listed under the Hermes Cloud connection mode (CloudModePanel).
 */
export function useCloudRegistryWiring(
  editor: { id?: null | string; kind: string } | null,
  removeConfirmDesc: (label: string) => string,
  saved: readonly DesktopRegistryConnection[] = []
) {
  const copy = useCloudMachinesCopy()
  const bridge = cloudMachinesBridge()
  const machines = useCloudMachines(bridge)
  const snapshot = machines.load.state === 'ready' ? machines.load.snapshot : null
  const origins = useMemo(() => cloudConnectionOrigins(snapshot), [snapshot])

  const editorCloud = bridge
    ? {
        // Only a row the gateway saved itself hides the address and sign-in fields: a hand-saved row
        // the sync adopted (same URL) carries the machine's ids but stays the user's connection.
        autoSaved: Boolean(
          editor?.id && origins.has(editor.id) && saved.some(row => row.id === editor.id && row.autoDiscovered === true)
        ),
        load: machines.load
      }
    : undefined

  const removeDescription = (target: DesktopRegistryConnection): string => {
    const origin = origins.get(target.id)

    if (!origin) {
      return removeConfirmDesc(target.label)
    }

    const team = accountTeamName(origin.account)

    return snapshot?.canDisconnect
      ? copy.removeAutoDesc(target.label, team)
      : copy.removeAutoLegacyDesc(target.label, team)
  }

  const refreshSnapshot = async (): Promise<void> => {
    if (!bridge) {
      return
    }

    try {
      await bridge.snapshot()
    } catch {
      // Best-effort refresh; polling picks up the new snapshot if the local gateway is busy.
    }
  }

  return { editorCloud, origins, refreshSnapshot, removeDescription }
}
